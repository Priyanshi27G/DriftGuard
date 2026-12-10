"""Dependency Injection container wiring all SOLID components together."""

from __future__ import annotations

from driftguard.config import Settings
from driftguard.data.features import FeatureEngineer
from driftguard.data.generator import SyntheticPaymentGenerator
from driftguard.data.validator import DataValidator
from driftguard.ml.drift import StatisticalDriftDetector
from driftguard.ml.evaluator import ModelEvaluator, PromotionGate
from driftguard.ml.explainer import PredictionExplainer
from driftguard.ml.trainers import TrainerFactory
from driftguard.services.inference_service import InferenceService
from driftguard.services.monitoring_service import MonitoringService
from driftguard.services.pipeline_service import PipelineService
from driftguard.storage.database import SQLiteDatabase
from driftguard.storage.registry import SQLiteModelRegistry
from driftguard.storage.telemetry import SQLiteInferenceStore


class ServiceContainer:
    """Composition root assembling repositories, ML strategies, and application services."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.settings.ensure_dirs()

        self.db = SQLiteDatabase(self.settings.db_path)
        self.registry = SQLiteModelRegistry(self.db, self.settings.artifacts_dir)
        self.store = SQLiteInferenceStore(self.db)

        self.generator = SyntheticPaymentGenerator()
        self.validator = DataValidator(self.settings)
        self.feature_engineer = FeatureEngineer()
        self.trainer_factory = TrainerFactory()
        self.evaluator = ModelEvaluator()
        self.promotion_gate = PromotionGate(self.settings)
        self.explainer = PredictionExplainer()
        self.drift_detector = StatisticalDriftDetector(self.settings)

        self.inference_service = InferenceService(
            registry=self.registry,
            store=self.store,
            feature_engineer=self.feature_engineer,
            trainer_factory=self.trainer_factory,
            explainer=self.explainer,
        )
        self.pipeline_service = PipelineService(
            settings=self.settings,
            generator=self.generator,
            validator=self.validator,
            feature_engineer=self.feature_engineer,
            trainer_factory=self.trainer_factory,
            evaluator=self.evaluator,
            promotion_gate=self.promotion_gate,
            drift_detector=self.drift_detector,
            registry=self.registry,
            store=self.store,
            inference_service=self.inference_service,
        )
        self.monitoring_service = MonitoringService(
            settings=self.settings,
            generator=self.generator,
            drift_detector=self.drift_detector,
            registry=self.registry,
            store=self.store,
            inference_service=self.inference_service,
            pipeline_service=self.pipeline_service,
        )

    def bootstrap(self) -> None:
        """Ensure an initial baseline CHAMPION model is trained and loaded into memory."""
        if self.registry.get_champion() is None:
            self.pipeline_service.run_pipeline(
                regime="baseline", trigger="bootstrap", seed=42
            )
        else:
            self.inference_service.reload_champion()
