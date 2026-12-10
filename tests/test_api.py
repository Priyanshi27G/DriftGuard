"""End-to-end API lifecycle tests via FastAPI TestClient."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_overview_and_dashboard_html(client: TestClient) -> None:
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["active_champion"] == "v1"

    overview = client.get("/api/v1/overview")
    assert overview.status_code == 200
    assert overview.json()["champion"]["version"] == "v1"

    home = client.get("/")
    assert home.status_code == 200
    assert "DriftGuard" in home.text


def test_predict_and_explainability(client: TestClient) -> None:
    payload = {
        "amount": 72000.0,
        "hour": 2,
        "distance_km": 850.0,
        "txn_velocity_1h": 6,
        "device_trust_score": 0.12,
        "merchant_risk_score": 0.84,
    }
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_version"] == "v1"
    assert 0.0 <= data["fraud_probability"] <= 1.0
    assert data["verdict"] in {"SAFE", "REVIEW", "FRAUD"}
    assert len(data["contributions"]) > 0


def test_simulate_drift_auto_heal_and_rollback(client: TestClient) -> None:
    # Enable auto-heal
    toggle = client.post("/api/v1/auto-heal", json={"enabled": True})
    assert toggle.status_code == 200
    assert toggle.json()["auto_heal_enabled"] is True

    # Inject drifted traffic -> triggers auto-heal retraining & promotion to v2
    sim = client.post("/api/v1/simulate", json={"regime": "drifted", "count": 40})
    assert sim.status_code == 200
    body = sim.json()
    assert body["injected"] == 40
    assert body["drift"]["status"] == "DRIFT_DETECTED"
    assert body["auto_heal_run"] is not None
    assert body["auto_heal_run"]["promoted"] is True
    assert body["auto_heal_run"]["new_version"] == "v2"

    # Verify models list and rollback to v1
    models = client.get("/api/v1/models").json()
    assert len(models) == 2

    rollback = client.post("/api/v1/models/v1/promote")
    assert rollback.status_code == 200
    assert rollback.json()["version"] == "v1"
    assert rollback.json()["stage"] == "CHAMPION"

    # Prometheus metrics endpoint
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "driftguard_predictions_total" in metrics.text
    assert "driftguard_drift_psi" in metrics.text
