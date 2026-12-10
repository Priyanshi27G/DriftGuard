"""Pydantic domain schemas shared across pipeline, monitoring, and API layers."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ModelStage(str, Enum):
    CHAMPION = "CHAMPION"
    STAGING = "STAGING"
    ARCHIVED = "ARCHIVED"


class DriftStatus(str, Enum):
    HEALTHY = "HEALTHY"
    WARNING = "WARNING"
    DRIFT_DETECTED = "DRIFT_DETECTED"


class RiskVerdict(str, Enum):
    SAFE = "SAFE"
    REVIEW = "REVIEW"
    FRAUD = "FRAUD"


class TransactionInput(BaseModel):
    """Validated payment transaction feature payload."""

    amount: float = Field(
        ..., ge=1.0, le=500000.0, allow_inf_nan=False, description="Transaction amount in INR"
    )
    hour: int = Field(..., ge=0, le=23, description="Hour of day (0-23)")
    distance_km: float = Field(
        ..., ge=0.0, le=5000.0, allow_inf_nan=False, description="Distance from home city (km)"
    )
    txn_velocity_1h: int = Field(..., ge=0, le=50, description="Transactions in last 1 hour")
    device_trust_score: float = Field(
        ..., ge=0.0, le=1.0, allow_inf_nan=False, description="Device trust score (0-1)"
    )
    merchant_risk_score: float = Field(
        ..., ge=0.0, le=1.0, allow_inf_nan=False, description="Merchant risk score (0-1)"
    )


class FeatureContribution(BaseModel):
    feature: str
    value: float
    impact: float
    direction: str


class PredictionResult(BaseModel):
    prediction_id: str
    fraud_probability: float
    verdict: RiskVerdict
    model_version: str
    algorithm: str
    latency_ms: float
    contributions: list[FeatureContribution]
    timestamp: str


class ValidationCheck(BaseModel):
    name: str
    passed: bool
    detail: str


class ValidationReport(BaseModel):
    passed: bool
    row_count: int
    fraud_rate: float
    checks: list[ValidationCheck]


class FeatureDriftMetric(BaseModel):
    feature: str
    psi: float
    ks_statistic: float
    baseline_mean: float
    current_mean: float
    status: DriftStatus


class DriftReport(BaseModel):
    overall_psi: float
    max_ks: float
    status: DriftStatus
    sample_count: int
    model_version: str
    features: list[FeatureDriftMetric]
    recommendation: str
    evaluated_at: str


class ModelMetrics(BaseModel):
    f1: float
    precision: float
    recall: float
    roc_auc: float
    accuracy: float
    avg_latency_ms: float


class ModelRecord(BaseModel):
    version: str
    algorithm: str
    stage: ModelStage
    metrics: ModelMetrics
    dataset_hash: str
    regime: str
    artifact_path: str
    reference_stats: dict[str, Any]
    created_at: str


class ModelPublicRecord(BaseModel):
    """Slim public model view omitting internal artifact paths and reference arrays."""

    version: str
    algorithm: str
    stage: ModelStage
    metrics: ModelMetrics
    dataset_hash: str
    regime: str
    created_at: str

    @classmethod
    def from_record(cls, record: ModelRecord) -> "ModelPublicRecord":
        return cls(
            version=record.version,
            algorithm=record.algorithm,
            stage=record.stage,
            metrics=record.metrics,
            dataset_hash=record.dataset_hash,
            regime=record.regime,
            created_at=record.created_at,
        )


class CandidateResult(BaseModel):
    algorithm: str
    metrics: ModelMetrics
    selected: bool


class PipelineStageResult(BaseModel):
    name: str
    status: str
    duration_ms: float
    summary: str


class PipelineRunReport(BaseModel):
    run_id: str
    trigger: str
    regime: str
    promoted: bool
    new_version: str | None
    previous_champion: str | None
    gate_reason: str
    validation: ValidationReport
    candidates: list[CandidateResult]
    stages: list[PipelineStageResult]
    created_at: str
