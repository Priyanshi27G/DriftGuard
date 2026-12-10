"""Concurrency and stress tests for SQLite WAL, inference hot-swap, and registry."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from driftguard.container import ServiceContainer


def test_concurrent_inference_drift_and_overview(client: TestClient) -> None:
    payload = {
        "amount": 4200.0,
        "hour": 15,
        "distance_km": 12.0,
        "txn_velocity_1h": 2,
        "device_trust_score": 0.85,
        "merchant_risk_score": 0.20,
    }

    def worker(idx: int) -> int:
        if idx % 5 == 0:
            return client.get("/api/v1/drift").status_code
        if idx % 7 == 0:
            return client.get("/api/v1/overview").status_code
        return client.post("/api/v1/predict", json=payload).status_code

    with ThreadPoolExecutor(max_workers=12) as pool:
        statuses = list(pool.map(worker, range(48)))

    assert all(code == 200 for code in statuses)
    overview = client.get("/api/v1/overview").json()
    expected_preds = sum(1 for i in range(48) if i % 5 != 0 and i % 7 != 0)
    assert overview["telemetry"]["total_predictions"] == expected_preds


def test_concurrent_retrain_and_live_predictions(
    container: ServiceContainer,
) -> None:
    txns = container.generator.generate_traffic_batch(regime="baseline", count=30, seed=17)

    def predict_burst() -> list[str]:
        versions = []
        for txn in txns:
            res = container.inference_service.predict(txn)
            versions.append(res.model_version)
        return versions

    def retrain_job() -> str | None:
        run = container.pipeline_service.run_pipeline(
            regime="drifted", trigger="concurrent_test", seed=88
        )
        return run.new_version

    with ThreadPoolExecutor(max_workers=4) as pool:
        fut_pred1 = pool.submit(predict_burst)
        fut_retrain = pool.submit(retrain_job)
        fut_pred2 = pool.submit(predict_burst)

        v_list1 = fut_pred1.result()
        new_ver = fut_retrain.result()
        v_list2 = fut_pred2.result()

    assert new_ver == "v2"
    assert len(v_list1) == 30 and all(v in {"v1", "v2"} for v in v_list1)
    assert len(v_list2) == 30 and all(v in {"v1", "v2"} for v in v_list2)


def test_concurrent_rollback_and_serving(container: ServiceContainer) -> None:
    container.pipeline_service.run_pipeline(regime="drifted", trigger="manual", seed=77)
    txns = container.generator.generate_traffic_batch(regime="baseline", count=20, seed=19)

    def toggle_promote(idx: int) -> str:
        target = "v1" if idx % 2 == 0 else "v2"
        rec = container.registry.promote_model(target)
        container.inference_service.reload_champion()
        return rec.version

    def score_txns() -> int:
        for txn in txns:
            container.inference_service.predict(txn)
        return len(txns)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(toggle_promote, i) for i in range(6)]
        score_fut = pool.submit(score_txns)
        promoted_versions = [f.result() for f in futs]
        scored = score_fut.result()

    assert scored == 20
    assert all(v in {"v1", "v2"} for v in promoted_versions)
    champions = [m for m in container.registry.list_models() if m.stage.value == "CHAMPION"]
    assert len(champions) == 1
