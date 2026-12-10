"""SQLite inference telemetry and pipeline audit store."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from driftguard.domain.interfaces import IInferenceStore
from driftguard.domain.models import PipelineRunReport, RiskVerdict
from driftguard.storage.database import SQLiteDatabase


class SQLiteInferenceStore(IInferenceStore):
    """Persists prediction logs, live feature windows, and pipeline runs."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self._db = db

    def log_prediction(
        self,
        prediction_id: str,
        timestamp: str,
        model_version: str,
        algorithm: str,
        fraud_probability: float,
        verdict: RiskVerdict,
        latency_ms: float,
        features: dict[str, Any],
    ) -> None:
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO predictions (
                    id, timestamp, model_version, algorithm,
                    fraud_probability, verdict, latency_ms, features_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prediction_id,
                    timestamp,
                    model_version,
                    algorithm,
                    fraud_probability,
                    verdict.value,
                    latency_ms,
                    json.dumps(features),
                ),
            )

    def get_recent_predictions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            results.append(
                {
                    "prediction_id": row["id"],
                    "timestamp": row["timestamp"],
                    "model_version": row["model_version"],
                    "algorithm": row["algorithm"],
                    "fraud_probability": row["fraud_probability"],
                    "verdict": row["verdict"],
                    "latency_ms": row["latency_ms"],
                    "features": json.loads(row["features_json"]),
                }
            )
        return results

    def get_recent_features(self, limit: int = 80) -> list[dict[str, Any]]:
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT features_json FROM predictions ORDER BY rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [json.loads(r["features_json"]) for r in rows]

    def clear_predictions(self) -> int:
        with self._db.connection() as conn:
            cursor = conn.execute("DELETE FROM predictions")
            return int(cursor.rowcount)

    def log_pipeline_run(self, report: PipelineRunReport) -> None:
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO pipeline_runs (
                    run_id, created_at, trigger, regime, promoted,
                    new_version, previous_champion, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.run_id,
                    report.created_at,
                    report.trigger,
                    report.regime,
                    1 if report.promoted else 0,
                    report.new_version,
                    report.previous_champion,
                    report.model_dump_json(),
                ),
            )

    def list_pipeline_runs(self, limit: int = 20) -> list[PipelineRunReport]:
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT report_json FROM pipeline_runs ORDER BY rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [PipelineRunReport(**json.loads(r["report_json"])) for r in rows]

    def get_telemetry_summary(self) -> dict[str, Any]:
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT verdict, latency_ms FROM predictions"
            ).fetchall()

        total = len(rows)
        if total == 0:
            return {
                "total_predictions": 0,
                "safe_count": 0,
                "review_count": 0,
                "fraud_count": 0,
                "avg_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
            }

        verdicts = [r["verdict"] for r in rows]
        latencies = np.asarray([float(r["latency_ms"]) for r in rows], dtype=np.float64)
        return {
            "total_predictions": total,
            "safe_count": sum(1 for v in verdicts if v == RiskVerdict.SAFE.value),
            "review_count": sum(1 for v in verdicts if v == RiskVerdict.REVIEW.value),
            "fraud_count": sum(1 for v in verdicts if v == RiskVerdict.FRAUD.value),
            "avg_latency_ms": round(float(np.mean(latencies)), 3),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3),
        }
