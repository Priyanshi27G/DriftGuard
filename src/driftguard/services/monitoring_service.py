"""Drift monitoring, live traffic simulation, and self-healing orchestration."""

from __future__ import annotations

from typing import Any

from driftguard.config import Settings
from driftguard.data.generator import SyntheticPaymentGenerator
from driftguard.domain.interfaces import (
    IDriftDetector,
    IInferenceStore,
    IModelRegistry,
)
from driftguard.domain.models import DriftReport, DriftStatus, PipelineRunReport
from driftguard.services.inference_service import InferenceService
from driftguard.services.pipeline_service import PipelineService


class MonitoringService:
    """Evaluates live drift and optionally triggers automated self-healing retraining."""

    def __init__(
        self,
        settings: Settings,
        generator: SyntheticPaymentGenerator,
        drift_detector: IDriftDetector,
        registry: IModelRegistry,
        store: IInferenceStore,
        inference_service: InferenceService,
        pipeline_service: PipelineService,
    ) -> None:
        self._settings = settings
        self._generator = generator
        self._drift_detector = drift_detector
        self._registry = registry
        self._store = store
        self._inference_service = inference_service
        self._pipeline_service = pipeline_service
        self._auto_heal_enabled = settings.auto_heal_enabled

    @property
    def auto_heal_enabled(self) -> bool:
        return self._auto_heal_enabled

    def set_auto_heal(self, enabled: bool) -> bool:
        self._auto_heal_enabled = bool(enabled)
        return self._auto_heal_enabled

    def evaluate_drift(self) -> DriftReport:
        champion = self._inference_service.get_active_champion()
        if champion is None:
            raise RuntimeError("No active CHAMPION model found for drift evaluation")
        recent_features = self._store.get_recent_features(
            limit=self._settings.drift_window_size
        )
        return self._drift_detector.evaluate(
            reference=champion.reference_stats,
            current_records=recent_features,
            model_version=champion.version,
        )

    def simulate_traffic(
        self, regime: str = "baseline", count: int = 30
    ) -> dict[str, Any]:
        batch = self._generator.generate_traffic_batch(regime=regime, count=count)
        predictions = self._inference_service.predict_batch(batch)
        drift_report = self.evaluate_drift()

        auto_heal_run: PipelineRunReport | None = None
        if (
            self._auto_heal_enabled
            and drift_report.status == DriftStatus.DRIFT_DETECTED
        ):
            auto_heal_run = self._pipeline_service.run_pipeline(
                regime="drifted",
                trigger="auto_heal",
                seed=101,
            )

        return {
            "injected": len(predictions),
            "regime": regime,
            "drift": drift_report,
            "auto_heal_run": auto_heal_run,
        }

    def reset_traffic(self) -> int:
        return self._store.clear_predictions()
