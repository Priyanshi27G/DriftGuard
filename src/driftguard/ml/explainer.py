"""Lightweight feature-attribution explainer for live predictions."""

from __future__ import annotations

from typing import Any

import numpy as np

from driftguard.domain.interfaces import IModelTrainer
from driftguard.domain.models import FeatureContribution

# Directional risk priors: +1 means higher values increase fraud risk, -1 means higher values reduce risk
RISK_DIRECTIONS: dict[str, float] = {
    "amount": 1.0,
    "hour": 0.3,
    "distance_km": 1.0,
    "txn_velocity_1h": 1.0,
    "device_trust_score": -1.0,
    "merchant_risk_score": 1.0,
    "log_amount": 1.0,
    "is_night_txn": 1.0,
    "risk_interaction": 1.0,
}


class PredictionExplainer:
    """Computes top human-readable feature contributions for a single prediction."""

    def explain(
        self,
        trainer: IModelTrainer,
        model: Any,
        feature_names: list[str],
        feature_vector: np.ndarray,
        reference_stats: dict[str, Any],
        top_k: int = 6,
    ) -> list[FeatureContribution]:
        importances = trainer.feature_importances(model)
        vec = np.asarray(feature_vector, dtype=np.float64).ravel()
        engineered_stats = reference_stats.get("engineered", {})

        contributions: list[FeatureContribution] = []
        for idx, name in enumerate(feature_names):
            val = float(vec[idx])
            stats = engineered_stats.get(name, {})
            mean = float(stats.get("mean", val))
            std = max(float(stats.get("std", 1.0)), 1e-6)
            z_score = float(np.clip((val - mean) / std, -3.5, 3.5))
            direction_sign = RISK_DIRECTIONS.get(name, 1.0)
            signed_impact = float(importances[idx]) * z_score * direction_sign
            direction = "increases_risk" if signed_impact >= 0 else "reduces_risk"
            contributions.append(
                FeatureContribution(
                    feature=name,
                    value=round(val, 3),
                    impact=round(signed_impact, 4),
                    direction=direction,
                )
            )

        contributions.sort(key=lambda item: abs(item.impact), reverse=True)
        return contributions[:top_k]
