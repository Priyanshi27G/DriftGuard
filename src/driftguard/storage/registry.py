"""Versioned SQLite + Joblib Model Registry supporting instant promotion & rollback."""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from driftguard.domain.interfaces import IModelRegistry
from driftguard.domain.models import ModelMetrics, ModelRecord, ModelStage
from driftguard.storage.database import SQLiteDatabase


class SQLiteModelRegistry(IModelRegistry):
    """Persists trained model binaries and Champion/Archived metadata in SQLite."""

    def __init__(self, db: SQLiteDatabase, artifacts_dir: Path) -> None:
        self._db = db
        self._artifacts_dir = artifacts_dir
        self._artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    @staticmethod
    def _row_to_record(row: Any) -> ModelRecord:
        return ModelRecord(
            version=row["version"],
            algorithm=row["algorithm"],
            stage=ModelStage(row["stage"]),
            metrics=ModelMetrics(**json.loads(row["metrics_json"])),
            dataset_hash=row["dataset_hash"],
            regime=row["regime"],
            artifact_path=row["artifact_path"],
            reference_stats=json.loads(row["reference_stats_json"]),
            created_at=row["created_at"],
        )

    def _next_version(self) -> str:
        with self._db.connection() as conn:
            rows = conn.execute("SELECT version FROM models").fetchall()
        max_num = 0
        for row in rows:
            ver = str(row["version"])
            if ver.startswith("v") and ver[1:].isdigit():
                max_num = max(max_num, int(ver[1:]))
        return f"v{max_num + 1}"

    def register_model(
        self,
        algorithm: str,
        model_obj: Any,
        metrics: ModelMetrics,
        dataset_hash: str,
        regime: str,
        reference_stats: dict[str, Any],
        promote: bool = True,
    ) -> ModelRecord:
        with self._lock:
            version = self._next_version()
            artifact_path = (
                self._artifacts_dir / f"{version}_{algorithm}.joblib"
            ).resolve()
            tmp_path = (
                self._artifacts_dir / f".{version}_{uuid.uuid4().hex[:6]}.tmp"
            ).resolve()
            joblib.dump(model_obj, tmp_path)
            os.replace(tmp_path, artifact_path)

            stage = ModelStage.CHAMPION if promote else ModelStage.ARCHIVED
            created_at = datetime.now(timezone.utc).isoformat()

            with self._db.connection() as conn:
                if promote:
                    conn.execute(
                        "UPDATE models SET stage = ? WHERE stage = ?",
                        (ModelStage.ARCHIVED.value, ModelStage.CHAMPION.value),
                    )
                conn.execute(
                    """
                    INSERT INTO models (
                        version, algorithm, stage, metrics_json, dataset_hash,
                        regime, artifact_path, reference_stats_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        version,
                        algorithm,
                        stage.value,
                        metrics.model_dump_json(),
                        dataset_hash,
                        regime,
                        str(artifact_path),
                        json.dumps(reference_stats),
                        created_at,
                    ),
                )

            return ModelRecord(
                version=version,
                algorithm=algorithm,
                stage=stage,
                metrics=metrics,
                dataset_hash=dataset_hash,
                regime=regime,
                artifact_path=str(artifact_path),
                reference_stats=reference_stats,
                created_at=created_at,
            )

    def get_champion(self) -> ModelRecord | None:
        with self._db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM models WHERE stage = ? ORDER BY created_at DESC LIMIT 1",
                (ModelStage.CHAMPION.value,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_models(self) -> list[ModelRecord]:
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM models ORDER BY CAST(SUBSTR(version, 2) AS INTEGER) DESC"
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def promote_model(self, version: str) -> ModelRecord:
        with self._lock:
            with self._db.connection() as conn:
                target = conn.execute(
                    "SELECT * FROM models WHERE version = ?", (version,)
                ).fetchone()
                if target is None:
                    raise KeyError(f"Model version '{version}' not found")
                artifact_file = Path(target["artifact_path"])
                if not artifact_file.exists():
                    raise FileNotFoundError(
                        f"Artifact missing on disk for model '{version}': {artifact_file.name}"
                    )
                conn.execute(
                    "UPDATE models SET stage = ? WHERE stage = ?",
                    (ModelStage.ARCHIVED.value, ModelStage.CHAMPION.value),
                )
                conn.execute(
                    "UPDATE models SET stage = ? WHERE version = ?",
                    (ModelStage.CHAMPION.value, version),
                )
                updated = conn.execute(
                    "SELECT * FROM models WHERE version = ?", (version,)
                ).fetchone()
            return self._row_to_record(updated)

    def load_artifact(self, record: ModelRecord) -> Any:
        artifact_file = Path(record.artifact_path)
        if not artifact_file.exists():
            raise FileNotFoundError(
                f"Model artifact missing for '{record.version}': {artifact_file.name}"
            )
        return joblib.load(artifact_file)
