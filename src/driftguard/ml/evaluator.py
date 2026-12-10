"""Model evaluation metrics and Champion-Challenger promotion gate."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from driftguard.config import Settings
from driftguard.domain.interfaces import IModelTrainer
from driftguard.domain.models import ModelMetrics


class ModelEvaluator:
    """Computes classification metrics and single-sample serving latency."""

    def evaluate(
        self,
        trainer: IModelTrainer,
        model: Any,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> ModelMetrics:
        probs = trainer.predict_proba(model, X_val)
        preds = (probs >= 0.5).astype(np.int64)

        sample_count = min(20, len(X_val))
        start = time.perf_counter()
        for i in range(sample_count):
            trainer.predict_proba(model, X_val[i : i + 1])
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        avg_latency = elapsed_ms / max(1, sample_count)

        try:
            auc = float(roc_auc_score(y_val, probs))
        except ValueError:
            auc = 0.5

        return ModelMetrics(
            f1=round(float(f1_score(y_val, preds, zero_division=0)), 4),
            precision=round(float(precision_score(y_val, preds, zero_division=0)), 4),
            recall=round(float(recall_score(y_val, preds, zero_division=0)), 4),
            roc_auc=round(auc, 4),
            accuracy=round(float(accuracy_score(y_val, preds)), 4),
            avg_latency_ms=round(avg_latency, 3),
        )


class PromotionGate:
    """Enforces quality thresholds and Champion-Challenger promotion rules."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def decide(
        self,
        challenger_metrics: ModelMetrics,
        champion_metrics: ModelMetrics | None,
        drift_triggered: bool = False,
    ) -> tuple[bool, str]:
        if challenger_metrics.f1 < self._settings.min_f1_score:
            return (
                False,
                f"Rejected: Challenger F1 ({challenger_metrics.f1:.3f}) below minimum {self._settings.min_f1_score:.2f}",
            )
        if challenger_metrics.roc_auc < self._settings.min_roc_auc:
            return (
                False,
                f"Rejected: Challenger ROC-AUC ({challenger_metrics.roc_auc:.3f}) below minimum {self._settings.min_roc_auc:.2f}",
            )

        if champion_metrics is None:
            return (True, "Initial baseline champion promoted")

        margin = self._settings.min_improvement_margin
        if challenger_metrics.f1 >= champion_metrics.f1 + margin:
            return (
                True,
                f"Promoted: Challenger F1 ({challenger_metrics.f1:.3f}) outperformed Champion ({champion_metrics.f1:.3f}) on validation holdout",
            )

        if (
            drift_triggered
            and challenger_metrics.f1 >= champion_metrics.f1 - 0.01
            and challenger_metrics.roc_auc >= champion_metrics.roc_auc
        ):
            return (
                True,
                f"Promoted under drift recovery: Challenger F1 ({challenger_metrics.f1:.3f}), AUC ({challenger_metrics.roc_auc:.3f}) vs Champion ({champion_metrics.f1:.3f}, {champion_metrics.roc_auc:.3f})",
            )

        return (
            False,
            f"Retained Champion: Challenger F1 ({challenger_metrics.f1:.3f}) did not beat Champion ({champion_metrics.f1:.3f}) by margin {margin:.3f}",
        )
