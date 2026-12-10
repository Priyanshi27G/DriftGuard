"""Centralized configuration for DriftGuard (single source of truth)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

RAW_FEATURES: tuple[str, ...] = (
    "amount",
    "hour",
    "distance_km",
    "txn_velocity_1h",
    "device_trust_score",
    "merchant_risk_score",
)

DEFAULT_FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "amount": (1.0, 500000.0),
    "hour": (0.0, 23.0),
    "distance_km": (0.0, 5000.0),
    "txn_velocity_1h": (0.0, 50.0),
    "device_trust_score": (0.0, 1.0),
    "merchant_risk_score": (0.0, 1.0),
}


@dataclass
class Settings:
    """Application settings loaded from defaults or environment variables."""

    storage_dir: Path = field(default_factory=lambda: Path("runtime"))
    raw_features: tuple[str, ...] = RAW_FEATURES
    feature_bounds: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_FEATURE_BOUNDS)
    )
    psi_warning_threshold: float = 0.10
    psi_alert_threshold: float = 0.25
    ks_alert_threshold: float = 0.24
    min_f1_score: float = 0.72
    min_roc_auc: float = 0.80
    min_improvement_margin: float = 0.005
    auto_heal_enabled: bool = False
    drift_window_size: int = 80
    min_drift_samples: int = 15
    baseline_samples: int = 1200
    drifted_samples: int = 900

    @property
    def db_path(self) -> Path:
        return self.storage_dir / "driftguard.db"

    @property
    def artifacts_dir(self) -> Path:
        return self.storage_dir / "models"

    def ensure_dirs(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "Settings":
        storage_dir = Path(os.getenv("DRIFTGUARD_STORAGE_DIR", "runtime"))
        auto_heal = os.getenv("DRIFTGUARD_AUTO_HEAL", "false").lower() in {
            "1",
            "true",
            "yes",
        }
        return cls(storage_dir=storage_dir, auto_heal_enabled=auto_heal)
