"""DRY feature engineering pipeline shared identically across training and serving."""

from __future__ import annotations

from typing import Any

import numpy as np

from driftguard.config import RAW_FEATURES
from driftguard.domain.interfaces import IFeatureEngineer
from driftguard.domain.models import TransactionInput

ENGINEERED_FEATURES: tuple[str, ...] = (
    *RAW_FEATURES,
    "log_amount",
    "is_night_txn",
    "risk_interaction",
)


class FeatureEngineer(IFeatureEngineer):
    """Deterministic feature transformer preventing training-serving skew."""

    @property
    def feature_names(self) -> list[str]:
        return list(ENGINEERED_FEATURES)

    @staticmethod
    def _extract_row(rec: dict[str, Any]) -> list[float]:
        amount = float(rec["amount"])
        hour = float(rec["hour"])
        distance_km = float(rec["distance_km"])
        velocity = float(rec["txn_velocity_1h"])
        device_trust = float(rec["device_trust_score"])
        merchant_risk = float(rec["merchant_risk_score"])

        log_amount = float(np.log1p(amount))
        is_night = 1.0 if (hour <= 5.0 or hour >= 22.0) else 0.0
        risk_interaction = log_amount * (velocity + 1.0) * (1.1 - device_trust)

        return [
            amount,
            hour,
            distance_km,
            velocity,
            device_trust,
            merchant_risk,
            log_amount,
            is_night,
            risk_interaction,
        ]

    def transform_records(self, records: list[dict[str, Any]]) -> np.ndarray:
        if not records:
            return np.empty((0, len(ENGINEERED_FEATURES)), dtype=np.float64)
        matrix = [self._extract_row(rec) for rec in records]
        return np.asarray(matrix, dtype=np.float64)

    def transform_single(self, txn: TransactionInput) -> np.ndarray:
        return self.transform_records([txn.model_dump()])
