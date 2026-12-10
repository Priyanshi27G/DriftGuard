"""Lightweight feature-attribution explainer for live predictions."""

from __future__ import annotations

from typing import Any

import numpy as np

from driftguard.domain.interfaces import IModelTrainer
from driftguard.domain.models import FeatureContribution

# Directional risk priors for non-linear models: +1 increases risk, -1 reduces risk
RISK_DIRECTIONS: dict[str, float] = {
    "amount": 1.0,
    "hour": 0.0,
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

    @staticmethod
    def _extract_linear_signs(model: Any) -> np.ndarray | None:
        named_steps = getattr(model, "named_steps", None)
        if named_steps and "clf" in named_steps and hasattr(named_steps["clf"], "coef_"):
            coef = np.asarray(named_steps["clf"].coef_[0], dtype=np.float64)
            return np.where(coef >= 0.0, 1.0, -1.0)
        if hasattr(model, "coef_"):
            coef = np.asarray(model.coef_[0], dtype=np.float64)
            return np.where(coef >= 0.0, 1.0, -1.0)
        return None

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
        linear_signs = self._extract_linear_signs(model)
        vec = np.asarray(feature_vector, dtype=np.float64).ravel()
        engineered_stats = reference_stats.get("engineered", {})

        contributions: list[FeatureContribution] = []
        for idx, name in enumerate(feature_names):
            val = float(vec[idx])
            stats = engineered_stats.get(name, {})
            mean = float(stats.get("mean", val))
            std = max(float(stats.get("std", 1.0)), 1e-6)
            z_score = float(np.clip((val - mean) / std, -3.5, 3.5))
            direction_sign = (
                float(linear_signs[idx])
                if linear_signs is not None
                else RISK_DIRECTIONS.get(name, 1.0)
            )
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
