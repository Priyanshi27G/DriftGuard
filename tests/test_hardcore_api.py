"""Hardcore adversarial API validation, security hygiene, and offline UI checks."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"amount": -10, "hour": 12, "distance_km": 5, "txn_velocity_1h": 1, "device_trust_score": 0.9, "merchant_risk_score": 0.1},
        {"amount": 9999999, "hour": 12, "distance_km": 5, "txn_velocity_1h": 1, "device_trust_score": 0.9, "merchant_risk_score": 0.1},
        {"amount": 500, "hour": 25, "distance_km": 5, "txn_velocity_1h": 1, "device_trust_score": 0.9, "merchant_risk_score": 0.1},
        {"amount": 500, "hour": 12, "distance_km": -1, "txn_velocity_1h": 1, "device_trust_score": 0.9, "merchant_risk_score": 0.1},
        {"amount": 500, "hour": 12, "distance_km": 5, "txn_velocity_1h": 1, "device_trust_score": 1.5, "merchant_risk_score": 0.1},
        {"amount": 500, "hour": 12, "distance_km": 5, "txn_velocity_1h": 1, "device_trust_score": 0.9, "merchant_risk_score": -0.2},
    ],
)
def test_predict_rejects_out_of_bounds_inputs(
    client: TestClient, bad_payload: dict
) -> None:
    resp = client.post("/api/v1/predict", json=bad_payload)
    assert resp.status_code == 422


def test_predict_rejects_nan_and_infinity_raw_json(client: TestClient) -> None:
    raw = '{"amount": NaN, "hour": 12, "distance_km": 5, "txn_velocity_1h": 1, "device_trust_score": 0.9, "merchant_risk_score": 0.1}'
    resp = client.post(
        "/api/v1/predict",
        content=raw,
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 422


def test_batch_simulate_and_retrain_validation(client: TestClient) -> None:
    assert client.post("/api/v1/predict/batch", json={"transactions": []}).status_code == 422
    valid_txn = {
        "amount": 500.0,
        "hour": 12,
        "distance_km": 5.0,
        "txn_velocity_1h": 1,
        "device_trust_score": 0.9,
        "merchant_risk_score": 0.1,
    }
    assert (
        client.post("/api/v1/predict/batch", json={"transactions": [valid_txn] * 101}).status_code
        == 422
    )
    assert client.post("/api/v1/simulate", json={"regime": "invalid", "count": 10}).status_code == 422
    assert client.post("/api/v1/simulate", json={"regime": "baseline", "count": 0}).status_code == 422
    assert client.post("/api/v1/simulate", json={"regime": "baseline", "count": 500}).status_code == 422
    assert client.post("/api/v1/pipeline/retrain", json={"regime": "drifted", "trigger": "   "}).status_code == 422


def test_promote_security_idempotency_and_missing_artifact(client: TestClient) -> None:
    # SQL injection style path param must safely return 404 without harming DB
    sqli = client.post("/api/v1/models/v1'; DROP TABLE models;--/promote")
    assert sqli.status_code == 404
    assert len(client.get("/api/v1/models").json()) == 1

    # Idempotent promotion of current champion
    idem = client.post("/api/v1/models/v1/promote")
    assert idem.status_code == 200
    assert idem.json()["stage"] == "CHAMPION"

    # Retrain v2, delete v1's artifact on disk, verify promote returns 409 and v2 remains CHAMPION
    retrain = client.post("/api/v1/pipeline/retrain", json={"regime": "drifted", "trigger": "manual"})
    assert retrain.status_code == 200
    assert retrain.json()["new_version"] == "v2"

    registry = client.app.state.container.registry
    v1_record = next(m for m in registry.list_models() if m.version == "v1")
    Path(v1_record.artifact_path).unlink()

    missing = client.post("/api/v1/models/v1/promote")
    assert missing.status_code == 409
    models_after = client.get("/api/v1/models").json()
    champions = [m for m in models_after if m["stage"] == "CHAMPION"]
    assert len(champions) == 1
    assert champions[0]["version"] == "v2"


def test_public_payload_hygiene_and_non_polluting_preview(client: TestClient) -> None:
    overview = client.get("/api/v1/overview").json()
    assert "reference_stats" not in overview["champion"]
    assert "artifact_path" not in overview["champion"]

    models = client.get("/api/v1/models").json()
    for m in models:
        assert "reference_stats" not in m
        assert "artifact_path" not in m

    # Non-polluting preview must NOT increment telemetry
    txn = {
        "amount": 900.0,
        "hour": 14,
        "distance_km": 3.0,
        "txn_velocity_1h": 1,
        "device_trust_score": 0.9,
        "merchant_risk_score": 0.1,
    }
    preview = client.post("/api/v1/predict?record_telemetry=false", json=txn)
    assert preview.status_code == 200
    assert client.get("/api/v1/overview").json()["telemetry"]["total_predictions"] == 0

    # Normal prediction increments telemetry, then traffic reset clears it
    assert client.post("/api/v1/predict", json=txn).status_code == 200
    assert client.get("/api/v1/overview").json()["telemetry"]["total_predictions"] == 1

    reset = client.post("/api/v1/traffic/reset")
    assert reset.status_code == 200
    assert reset.json()["cleared"] == 1
    assert reset.json()["drift"]["sample_count"] == 0
    assert reset.json()["drift"]["status"] == "HEALTHY"


def test_metrics_format_and_offline_ui_assets(client: TestClient) -> None:
    metrics_text = client.get("/metrics").text
    for line in metrics_text.strip().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        val_str = line.rsplit(" ", 1)[-1]
        val = float(val_str)
        assert math.isfinite(val)

    web_root = Path(__file__).resolve().parents[1] / "web"
    for filename in ("index.html", "styles.css", "app.js"):
        content = (web_root / filename).read_text(encoding="utf-8")
        assert "http://" not in content and "https://" not in content, (
            f"External URL found in offline UI asset {filename}"
        )
