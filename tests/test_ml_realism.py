"""Tests verifying realistic class overlap, concept drift degradation, and post-heal recovery."""

from __future__ import annotations

from driftguard.container import ServiceContainer
from driftguard.domain.models import DriftStatus


def test_baseline_metrics_are_realistic_and_drift_degrades_v1(
    container: ServiceContainer,
) -> None:
    v1 = container.registry.get_champion()
    assert v1 is not None
    assert 0.82 <= v1.metrics.f1 <= 0.985, f"Unexpected F1={v1.metrics.f1}"

    # Evaluate stale v1 on unseen drifted holdout -> should degrade significantly
    drift_recs, drift_y = container.generator.generate_dataset(
        regime="drifted", n_samples=300, seed=313
    )
    X_drift = container.feature_engineer.transform_records(drift_recs)
    v1_model = container.registry.load_artifact(v1)
    v1_trainer = container.trainer_factory.get(v1.algorithm)
    v1_drift_metrics = container.evaluator.evaluate(
        v1_trainer, v1_model, X_drift, drift_y
    )
    assert v1_drift_metrics.f1 < 0.78, f"Expected v1 degradation under drift, got {v1_drift_metrics.f1}"

    # Run drifted CT pipeline -> v2 should recover strongly without forgetting baseline
    run = container.pipeline_service.run_pipeline(
        regime="drifted", trigger="manual", seed=419
    )
    assert run.promoted is True
    assert run.new_version == "v2"

    v2 = container.registry.get_champion()
    assert v2 is not None
    v2_model = container.registry.load_artifact(v2)
    v2_trainer = container.trainer_factory.get(v2.algorithm)

    v2_drift_metrics = container.evaluator.evaluate(
        v2_trainer, v2_model, X_drift, drift_y
    )
    assert v2_drift_metrics.f1 >= v1_drift_metrics.f1 + 0.10
    assert v2_drift_metrics.f1 >= 0.85

    # Verify zero catastrophic forgetting on baseline holdout
    base_recs, base_y = container.generator.generate_dataset(
        regime="baseline", n_samples=300, seed=521
    )
    X_base = container.feature_engineer.transform_records(base_recs)
    v2_base_metrics = container.evaluator.evaluate(
        v2_trainer, v2_model, X_base, base_y
    )
    assert v2_base_metrics.f1 >= 0.82


def test_post_retrain_drift_recovers_to_healthy(container: ServiceContainer) -> None:
    container.monitoring_service.set_auto_heal(True)
    result = container.monitoring_service.simulate_traffic(regime="drifted", count=40)

    assert result["drift"].status == DriftStatus.DRIFT_DETECTED
    assert result["auto_heal_run"] is not None
    assert result["auto_heal_run"].promoted is True
    assert result["post_heal_drift"] is not None
    assert result["post_heal_drift"].status == DriftStatus.HEALTHY
    assert result["post_heal_drift"].overall_psi < 0.15
