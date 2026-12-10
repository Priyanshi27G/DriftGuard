"""REST API routes and Prometheus metrics endpoint."""

from __future__ import annotations

import time
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field, field_validator

from driftguard.container import ServiceContainer
from driftguard.domain.models import (
    DriftReport,
    ModelPublicRecord,
    PipelineRunReport,
    PredictionResult,
    TransactionInput,
)


class BatchPredictRequest(BaseModel):
    transactions: list[TransactionInput] = Field(..., min_length=1, max_length=100)


class SimulateRequest(BaseModel):
    regime: Literal["baseline", "drifted"] = "baseline"
    count: int = Field(default=30, ge=1, le=200)


class AutoHealRequest(BaseModel):
    enabled: bool


class RetrainRequest(BaseModel):
    regime: Literal["baseline", "drifted"] = "drifted"
    trigger: str = Field(default="manual", min_length=1, max_length=40)

    @field_validator("trigger")
    @classmethod
    def validate_trigger(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("trigger must not be blank")
        return cleaned


def _container(request: Request) -> ServiceContainer:
    return request.app.state.container


def _uptime_seconds(request: Request) -> float:
    return round(time.monotonic() - request.app.state.started_at, 2)


def build_router() -> APIRouter:
    router = APIRouter()

    @router.get("/api/v1/health")
    def health(request: Request) -> dict[str, Any]:
        c = _container(request)
        champion = c.inference_service.get_active_champion()
        return {
            "status": "ok",
            "active_champion": champion.version if champion else None,
            "algorithm": champion.algorithm if champion else None,
            "auto_heal_enabled": c.monitoring_service.auto_heal_enabled,
            "uptime_seconds": _uptime_seconds(request),
        }

    @router.get("/api/v1/overview")
    def overview(request: Request) -> dict[str, Any]:
        c = _container(request)
        champion = c.inference_service.get_active_champion()
        telemetry = c.store.get_telemetry_summary()
        drift = c.monitoring_service.evaluate_drift()
        models = c.registry.list_models()
        runs = c.store.list_pipeline_runs(limit=10)
        return {
            "champion": ModelPublicRecord.from_record(champion) if champion else None,
            "telemetry": telemetry,
            "drift": drift,
            "model_count": len(models),
            "pipeline_count": len(runs),
            "auto_heal_enabled": c.monitoring_service.auto_heal_enabled,
            "uptime_seconds": _uptime_seconds(request),
        }

    @router.post("/api/v1/predict", response_model=PredictionResult)
    def predict(
        txn: TransactionInput,
        request: Request,
        record_telemetry: bool = Query(default=True),
    ) -> PredictionResult:
        c = _container(request)
        return c.inference_service.predict(txn, record_telemetry=record_telemetry)

    @router.post("/api/v1/predict/batch", response_model=list[PredictionResult])
    def predict_batch(
        payload: BatchPredictRequest, request: Request
    ) -> list[PredictionResult]:
        c = _container(request)
        return c.inference_service.predict_batch(payload.transactions)

    @router.get("/api/v1/predictions")
    def recent_predictions(
        request: Request, limit: int = Query(default=25, ge=1, le=200)
    ) -> list[dict[str, Any]]:
        c = _container(request)
        return c.store.get_recent_predictions(limit=limit)

    @router.get("/api/v1/drift", response_model=DriftReport)
    def get_drift(request: Request) -> DriftReport:
        c = _container(request)
        return c.monitoring_service.evaluate_drift()

    @router.post("/api/v1/simulate")
    def simulate(payload: SimulateRequest, request: Request) -> dict[str, Any]:
        c = _container(request)
        return c.monitoring_service.simulate_traffic(
            regime=payload.regime, count=payload.count
        )

    @router.post("/api/v1/traffic/reset")
    def reset_traffic(request: Request) -> dict[str, Any]:
        c = _container(request)
        cleared = c.monitoring_service.reset_traffic()
        drift = c.monitoring_service.evaluate_drift()
        return {"cleared": cleared, "drift": drift}

    @router.post("/api/v1/auto-heal")
    def toggle_auto_heal(payload: AutoHealRequest, request: Request) -> dict[str, bool]:
        c = _container(request)
        enabled = c.monitoring_service.set_auto_heal(payload.enabled)
        return {"auto_heal_enabled": enabled}

    @router.post("/api/v1/pipeline/retrain", response_model=PipelineRunReport)
    def retrain_pipeline(
        payload: RetrainRequest, request: Request
    ) -> PipelineRunReport:
        c = _container(request)
        seed = int(time.time() * 1000) % 100000
        return c.pipeline_service.run_pipeline(
            regime=payload.regime, trigger=payload.trigger, seed=seed
        )

    @router.get("/api/v1/pipeline/runs", response_model=list[PipelineRunReport])
    def list_pipeline_runs(
        request: Request, limit: int = Query(default=15, ge=1, le=50)
    ) -> list[PipelineRunReport]:
        c = _container(request)
        return c.store.list_pipeline_runs(limit=limit)

    @router.get("/api/v1/models", response_model=list[ModelPublicRecord])
    def list_models(request: Request) -> list[ModelPublicRecord]:
        c = _container(request)
        return [ModelPublicRecord.from_record(m) for m in c.registry.list_models()]

    @router.post("/api/v1/models/{version}/promote", response_model=ModelPublicRecord)
    def promote_model(version: str, request: Request) -> ModelPublicRecord:
        c = _container(request)
        try:
            promoted = c.registry.promote_model(version)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        c.inference_service.reload_champion()
        return ModelPublicRecord.from_record(promoted)

    @router.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics(request: Request) -> str:
        c = _container(request)
        telemetry = c.store.get_telemetry_summary()
        drift = c.monitoring_service.evaluate_drift()
        champion = c.inference_service.get_active_champion()
        models = c.registry.list_models()

        champ_f1 = champion.metrics.f1 if champion else 0.0
        champ_ver = champion.version if champion else "none"
        champ_algo = champion.algorithm if champion else "none"

        lines = [
            "# HELP driftguard_predictions_total Total real-time fraud predictions served",
            "# TYPE driftguard_predictions_total counter",
            f"driftguard_predictions_total {telemetry['total_predictions']}",
            "# HELP driftguard_fraud_predictions_total Total predictions flagged as FRAUD",
            "# TYPE driftguard_fraud_predictions_total counter",
            f"driftguard_fraud_predictions_total {telemetry['fraud_count']}",
            "# HELP driftguard_avg_latency_ms Average inference latency in milliseconds",
            "# TYPE driftguard_avg_latency_ms gauge",
            f"driftguard_avg_latency_ms {telemetry['avg_latency_ms']}",
            "# HELP driftguard_drift_psi Overall Population Stability Index across live window",
            "# TYPE driftguard_drift_psi gauge",
            f"driftguard_drift_psi {drift.overall_psi}",
            "# HELP driftguard_champion_f1 Active champion validation F1 score",
            "# TYPE driftguard_champion_f1 gauge",
            f'driftguard_champion_f1{{version="{champ_ver}",algorithm="{champ_algo}"}} {champ_f1}',
            "# HELP driftguard_models_registered_total Total registered model versions",
            "# TYPE driftguard_models_registered_total gauge",
            f"driftguard_models_registered_total {len(models)}",
        ]
        return "\n".join(lines) + "\n"

    return router
