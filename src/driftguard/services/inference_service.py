"""Thread-safe real-time inference service with zero-downtime model hot-swap."""

from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from driftguard.domain.interfaces import (
    IFeatureEngineer,
    IInferenceStore,
    IModelRegistry,
)
from driftguard.domain.models import (
    ModelRecord,
    PredictionResult,
    RiskVerdict,
    TransactionInput,
)
from driftguard.ml.explainer import PredictionExplainer
from driftguard.ml.trainers import TrainerFactory


class InferenceService:
    """Serves fraud predictions using the active CHAMPION model cached in memory."""

    def __init__(
        self,
        registry: IModelRegistry,
        store: IInferenceStore,
        feature_engineer: IFeatureEngineer,
        trainer_factory: TrainerFactory,
        explainer: PredictionExplainer,
    ) -> None:
        self._registry = registry
        self._store = store
        self._feature_engineer = feature_engineer
        self._trainer_factory = trainer_factory
        self._explainer = explainer
        self._lock = threading.RLock()
        self._champion_record: ModelRecord | None = None
        self._champion_model: Any = None

    def reload_champion(self) -> ModelRecord | None:
        """Hot-swap the in-memory model with the latest CHAMPION in the registry."""
        with self._lock:
            record = self._registry.get_champion()
            if record is None:
                self._champion_record = None
                self._champion_model = None
                return None
            self._champion_model = self._registry.load_artifact(record)
            self._champion_record = record
            return record

    def get_active_champion(self) -> ModelRecord | None:
        with self._lock:
            if self._champion_record is None:
                return self.reload_champion()
            return self._champion_record

    @staticmethod
    def _classify_verdict(prob: float) -> RiskVerdict:
        if prob >= 0.70:
            return RiskVerdict.FRAUD
        if prob >= 0.35:
            return RiskVerdict.REVIEW
        return RiskVerdict.SAFE

    def _score_single(
        self, txn: TransactionInput, log_event: bool = True
    ) -> PredictionResult:
        start = time.perf_counter()
        with self._lock:
            record = self._champion_record or self.reload_champion()
            model = self._champion_model
            if record is None or model is None:
                raise RuntimeError("No active CHAMPION model is available in registry")

            trainer = self._trainer_factory.get(record.algorithm)
            features_matrix = self._feature_engineer.transform_single(txn)
            prob = float(trainer.predict_proba(model, features_matrix)[0])
            contributions = self._explainer.explain(
                trainer=trainer,
                model=model,
                feature_names=self._feature_engineer.feature_names,
                feature_vector=features_matrix[0],
                reference_stats=record.reference_stats,
            )

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        prob = round(float(min(max(prob, 0.0), 1.0)), 4)
        verdict = self._classify_verdict(prob)
        prediction_id = f"pred_{uuid.uuid4().hex[:10]}"
        timestamp = datetime.now(timezone.utc).isoformat()

        if log_event:
            self._store.log_prediction(
                prediction_id=prediction_id,
                timestamp=timestamp,
                model_version=record.version,
                algorithm=record.algorithm,
                fraud_probability=prob,
                verdict=verdict,
                latency_ms=latency_ms,
                features=txn.model_dump(),
            )

        return PredictionResult(
            prediction_id=prediction_id,
            fraud_probability=prob,
            verdict=verdict,
            model_version=record.version,
            algorithm=record.algorithm,
            latency_ms=latency_ms,
            contributions=contributions,
            timestamp=timestamp,
        )

    def predict(
        self, txn: TransactionInput, record_telemetry: bool = True
    ) -> PredictionResult:
        return self._score_single(txn, log_event=record_telemetry)

    def predict_batch(self, txns: list[TransactionInput]) -> list[PredictionResult]:
        return [self._score_single(txn, log_event=True) for txn in txns]
