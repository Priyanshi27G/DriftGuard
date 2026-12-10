"""5-stage Continuous Training (CT) pipeline with Champion-Challenger gating."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from driftguard.config import Settings
from driftguard.data.generator import SyntheticPaymentGenerator
from driftguard.domain.interfaces import (
    IDataValidator,
    IDriftDetector,
    IFeatureEngineer,
    IInferenceStore,
    IModelRegistry,
)
from driftguard.domain.models import (
    CandidateResult,
    ModelMetrics,
    PipelineRunReport,
    PipelineStageResult,
)
from driftguard.ml.evaluator import ModelEvaluator, PromotionGate
from driftguard.ml.trainers import TrainerFactory
from driftguard.services.inference_service import InferenceService


class PipelineService:
    """Orchestrates validation, feature engineering, multi-model tournament, gating & promotion."""

    def __init__(
        self,
        settings: Settings,
        generator: SyntheticPaymentGenerator,
        validator: IDataValidator,
        feature_engineer: IFeatureEngineer,
        trainer_factory: TrainerFactory,
        evaluator: ModelEvaluator,
        promotion_gate: PromotionGate,
        drift_detector: IDriftDetector,
        registry: IModelRegistry,
        store: IInferenceStore,
        inference_service: InferenceService,
    ) -> None:
        self._settings = settings
        self._generator = generator
        self._validator = validator
        self._feature_engineer = feature_engineer
        self._trainer_factory = trainer_factory
        self._evaluator = evaluator
        self._promotion_gate = promotion_gate
        self._drift_detector = drift_detector
        self._registry = registry
        self._store = store
        self._inference_service = inference_service
        self._lock = threading.Lock()

    def _build_training_dataset(
        self, regime: str, seed: int
    ) -> tuple[list[dict[str, Any]], np.ndarray, list[dict[str, Any]]]:
        if regime == "baseline":
            recs, y = self._generator.generate_dataset(
                regime="baseline",
                n_samples=self._settings.baseline_samples,
                seed=seed,
            )
            return recs, y, recs

        # Replay blend (42% baseline + 58% drifted) prevents catastrophic forgetting
        base_n = int(self._settings.drifted_samples * 0.42)
        drift_n = self._settings.drifted_samples - base_n
        base_recs, base_y = self._generator.generate_dataset(
            regime="baseline", n_samples=base_n, seed=seed
        )
        drift_recs, drift_y = self._generator.generate_dataset(
            regime="drifted", n_samples=drift_n, seed=seed + 17
        )
        combined_recs = base_recs + drift_recs
        combined_y = np.concatenate([base_y, drift_y])
        return combined_recs, combined_y, drift_recs

    @staticmethod
    def _hash_dataset(records: list[dict[str, Any]], labels: np.ndarray) -> str:
        payload = json.dumps(
            {"n": len(records), "pos": int(np.sum(labels)), "head": records[:5]},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def _compute_engineered_stats(self, X: np.ndarray) -> dict[str, dict[str, float]]:
        stats: dict[str, dict[str, float]] = {}
        for idx, name in enumerate(self._feature_engineer.feature_names):
            col = X[:, idx]
            stats[name] = {
                "mean": round(float(np.mean(col)), 4),
                "std": round(max(float(np.std(col)), 1e-6), 4),
            }
        return stats

    def run_pipeline(
        self,
        regime: str = "baseline",
        trigger: str = "manual",
        seed: int = 42,
    ) -> PipelineRunReport:
        """Execute all 5 MLOps pipeline stages end-to-end."""
        with self._lock:
            run_id = f"run_{uuid.uuid4().hex[:8]}"
            created_at = datetime.now(timezone.utc).isoformat()
            stages: list[PipelineStageResult] = []
            previous_champion_record = self._registry.get_champion()
            previous_version = (
                previous_champion_record.version if previous_champion_record else None
            )

            # Stage 1: Data Generation & Validation
            t0 = time.perf_counter()
            records, labels, prod_regime_recs = self._build_training_dataset(
                regime=regime, seed=seed
            )
            validation = self._validator.validate(records, labels)
            stages.append(
                PipelineStageResult(
                    name="Data Validation",
                    status="PASSED" if validation.passed else "FAILED",
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    summary=f"Validated {validation.row_count} rows (fraud_rate={validation.fraud_rate:.1%})",
                )
            )
            if not validation.passed:
                report = PipelineRunReport(
                    run_id=run_id,
                    trigger=trigger,
                    regime=regime,
                    promoted=False,
                    new_version=None,
                    previous_champion=previous_version,
                    gate_reason="Aborted: Data validation checks failed",
                    validation=validation,
                    candidates=[],
                    stages=stages,
                    created_at=created_at,
                )
                self._store.log_pipeline_run(report)
                return report

            # Stage 2: DRY Feature Engineering & Stratified Split
            t1 = time.perf_counter()
            X_all = self._feature_engineer.transform_records(records)
            indices = np.arange(len(records))
            train_idx, val_idx = train_test_split(
                indices, test_size=0.25, stratify=labels, random_state=seed
            )
            X_train, y_train = X_all[train_idx], labels[train_idx]
            X_val, y_val = X_all[val_idx], labels[val_idx]
            train_records = [records[i] for i in train_idx]

            if regime == "drifted":
                # Evaluate Champion vs Challenger on the target drifted production distribution
                eval_recs, eval_y = self._generator.generate_dataset(
                    regime="drifted",
                    n_samples=max(240, int(self._settings.drifted_samples * 0.35)),
                    seed=seed + 97,
                )
                X_eval = self._feature_engineer.transform_records(eval_recs)
                y_eval = eval_y
                ref_source_records = prod_regime_recs
            else:
                X_eval, y_eval = X_val, y_val
                ref_source_records = train_records

            reference_stats = self._drift_detector.compute_reference(ref_source_records)
            reference_stats["engineered"] = self._compute_engineered_stats(X_train)
            dataset_hash = self._hash_dataset(records, labels)
            stages.append(
                PipelineStageResult(
                    name="Feature Engineering",
                    status="PASSED",
                    duration_ms=round((time.perf_counter() - t1) * 1000.0, 2),
                    summary=f"Engineered {X_all.shape[1]} features ({len(train_idx)} train / {len(y_eval)} eval)",
                )
            )

            # Stage 3: Multi-Model Tournament Training
            t2 = time.perf_counter()
            trained_candidates: list[tuple[str, Any, ModelMetrics]] = []
            for trainer in self._trainer_factory.all_trainers():
                model_obj = trainer.train(X_train, y_train)
                metrics = self._evaluator.evaluate(trainer, model_obj, X_eval, y_eval)
                trained_candidates.append((trainer.algorithm_name, model_obj, metrics))

            best_idx = max(
                range(len(trained_candidates)),
                key=lambda i: (trained_candidates[i][2].f1, trained_candidates[i][2].roc_auc),
            )
            best_algo, best_model, best_metrics = trained_candidates[best_idx]
            candidate_results = [
                CandidateResult(
                    algorithm=algo,
                    metrics=metrics,
                    selected=(idx == best_idx),
                )
                for idx, (algo, _, metrics) in enumerate(trained_candidates)
            ]
            stages.append(
                PipelineStageResult(
                    name="Multi-Model Training",
                    status="PASSED",
                    duration_ms=round((time.perf_counter() - t2) * 1000.0, 2),
                    summary=f"Trained {len(trained_candidates)} models; best={best_algo} (F1={best_metrics.f1:.3f})",
                )
            )

            # Stage 4: Champion-Challenger Evaluation Gate
            t3 = time.perf_counter()
            champion_val_metrics: ModelMetrics | None = None
            if previous_champion_record is not None:
                champ_model = self._registry.load_artifact(previous_champion_record)
                champ_trainer = self._trainer_factory.get(
                    previous_champion_record.algorithm
                )
                champion_val_metrics = self._evaluator.evaluate(
                    champ_trainer, champ_model, X_eval, y_eval
                )

            approved, gate_reason = self._promotion_gate.decide(
                challenger_metrics=best_metrics,
                champion_metrics=champion_val_metrics,
                drift_triggered=(regime == "drifted" or trigger == "auto_heal"),
            )
            stages.append(
                PipelineStageResult(
                    name="Champion-Challenger Gate",
                    status="PASSED" if approved else "BLOCKED",
                    duration_ms=round((time.perf_counter() - t3) * 1000.0, 2),
                    summary=gate_reason,
                )
            )

            # Stage 5: Registry Versioning & Zero-Downtime Hot-Swap
            t4 = time.perf_counter()
            new_version: str | None = None
            if approved:
                saved = self._registry.register_model(
                    algorithm=best_algo,
                    model_obj=best_model,
                    metrics=best_metrics,
                    dataset_hash=dataset_hash,
                    regime=regime,
                    reference_stats=reference_stats,
                    promote=True,
                )
                self._inference_service.reload_champion()
                new_version = saved.version
                reg_summary = f"Promoted {saved.version} ({best_algo}) to live CHAMPION"
                reg_status = "PASSED"
            else:
                reg_summary = f"Kept existing CHAMPION {previous_version}; challenger not promoted"
                reg_status = "SKIPPED"

            stages.append(
                PipelineStageResult(
                    name="Registry & Hot-Swap",
                    status=reg_status,
                    duration_ms=round((time.perf_counter() - t4) * 1000.0, 2),
                    summary=reg_summary,
                )
            )

            report = PipelineRunReport(
                run_id=run_id,
                trigger=trigger,
                regime=regime,
                promoted=approved,
                new_version=new_version,
                previous_champion=previous_version,
                gate_reason=gate_reason,
                validation=validation,
                candidates=candidate_results,
                stages=stages,
                created_at=created_at,
            )
            self._store.log_pipeline_run(report)
            return report
