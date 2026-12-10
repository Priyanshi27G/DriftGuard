"""Abstract interfaces enforcing Dependency Inversion & Interface Segregation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from driftguard.domain.models import (
    DriftReport,
    ModelMetrics,
    ModelRecord,
    PipelineRunReport,
    RiskVerdict,
    TransactionInput,
    ValidationReport,
)


class IDataValidator(ABC):
    """Validates raw transaction datasets before training or drift evaluation."""

    @abstractmethod
    def validate(
        self, records: list[dict[str, Any]], labels: np.ndarray | None = None
    ) -> ValidationReport:
        """Run schema, null, bounds, and class-balance checks."""


class IFeatureEngineer(ABC):
    """Single source of truth transforming raw payloads into model feature matrices."""

    @property
    @abstractmethod
    def feature_names(self) -> list[str]:
        """Ordered list of engineered feature names."""

    @abstractmethod
    def transform_records(self, records: list[dict[str, Any]]) -> np.ndarray:
        """Transform a list of raw feature dicts into a 2D float64 array."""

    @abstractmethod
    def transform_single(self, txn: TransactionInput) -> np.ndarray:
        """Transform a single validated TransactionInput into a (1, n_features) array."""


class IModelTrainer(ABC):
    """Strategy interface for pluggable classification algorithms."""

    @property
    @abstractmethod
    def algorithm_name(self) -> str:
        """Unique identifier for this trainer algorithm."""

    @abstractmethod
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> Any:
        """Fit and return a serializable model object."""

    @abstractmethod
    def predict_proba(self, model: Any, X: np.ndarray) -> np.ndarray:
        """Return positive-class probabilities of shape (n_samples,)."""

    @abstractmethod
    def feature_importances(self, model: Any) -> np.ndarray:
        """Return normalized feature importance vector aligned with feature_names."""


class IDriftDetector(ABC):
    """Computes baseline statistical profiles and evaluates live distribution drift."""

    @abstractmethod
    def compute_reference(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        """Compute baseline histogram bins, summary stats, and reference samples."""

    @abstractmethod
    def evaluate(
        self,
        reference: dict[str, Any],
        current_records: list[dict[str, Any]],
        model_version: str,
    ) -> DriftReport:
        """Compute PSI and KS-test drift metrics against the reference profile."""


class IModelRegistry(ABC):
    """Persistent versioned store for model artifacts and Champion/Archived stages."""

    @abstractmethod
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
        """Persist model artifact and metadata, optionally promoting to CHAMPION."""

    @abstractmethod
    def get_champion(self) -> ModelRecord | None:
        """Return the current CHAMPION model record, or None if empty."""

    @abstractmethod
    def list_models(self) -> list[ModelRecord]:
        """Return all registered models ordered newest first."""

    @abstractmethod
    def promote_model(self, version: str) -> ModelRecord:
        """Atomically promote a registered version to CHAMPION and archive prior champion."""

    @abstractmethod
    def load_artifact(self, record: ModelRecord) -> Any:
        """Deserialize and return the trained model object for a ModelRecord."""


class IInferenceStore(ABC):
    """Stores inference telemetry, recent feature windows, and pipeline execution logs."""

    @abstractmethod
    def log_prediction(
        self,
        prediction_id: str,
        timestamp: str,
        model_version: str,
        algorithm: str,
        fraud_probability: float,
        verdict: RiskVerdict,
        latency_ms: float,
        features: dict[str, Any],
    ) -> None:
        """Persist a single inference event."""

    @abstractmethod
    def get_recent_predictions(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return most recent prediction records."""

    @abstractmethod
    def get_recent_features(self, limit: int = 80) -> list[dict[str, Any]]:
        """Return raw feature dicts from the latest inference window."""

    @abstractmethod
    def clear_predictions(self) -> int:
        """Clear logged predictions for demo reset; return number of deleted rows."""

    @abstractmethod
    def log_pipeline_run(self, report: PipelineRunReport) -> None:
        """Persist a completed pipeline run report."""

    @abstractmethod
    def list_pipeline_runs(self, limit: int = 20) -> list[PipelineRunReport]:
        """Return recent pipeline run reports ordered newest first."""

    @abstractmethod
    def get_telemetry_summary(self) -> dict[str, Any]:
        """Return aggregate counts and latency percentiles across logged predictions."""
