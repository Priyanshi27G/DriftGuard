"""Shared SQLite connection manager and schema initialization."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS models (
    version TEXT PRIMARY KEY,
    algorithm TEXT NOT NULL,
    stage TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    dataset_hash TEXT NOT NULL,
    regime TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    reference_stats_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    model_version TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    fraud_probability REAL NOT NULL,
    verdict TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    features_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_ts ON predictions(timestamp DESC);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    trigger TEXT NOT NULL,
    regime TEXT NOT NULL,
    promoted INTEGER NOT NULL,
    new_version TEXT,
    previous_champion TEXT,
    report_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pipeline_runs_ts ON pipeline_runs(created_at DESC);
"""


class SQLiteDatabase:
    """Thread-safe SQLite database helper with automatic schema migration."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.executescript(SCHEMA_SQL)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self._db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=15000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
