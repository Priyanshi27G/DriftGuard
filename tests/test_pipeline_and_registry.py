"""Tests for Continuous Training pipeline, Champion-Challenger gate, and Rollback."""

from __future__ import annotations

from driftguard.container import ServiceContainer
from driftguard.domain.models import ModelStage


def test_bootstrap_trains_v1_champion(container: ServiceContainer) -> None:
    champion = container.registry.get_champion()
    assert champion is not None
    assert champion.version == "v1"
    assert champion.stage == ModelStage.CHAMPION
    assert champion.metrics.f1 >= container.settings.min_f1_score


def test_drifted_retrain_promotes_v2_and_supports_rollback(
    container: ServiceContainer,
) -> None:
    run = container.pipeline_service.run_pipeline(
        regime="drifted", trigger="manual", seed=123
    )
    assert run.promoted is True
    assert run.new_version == "v2"
    assert run.previous_champion == "v1"
    assert len(run.stages) == 5
    assert len(run.candidates) == 3

    models = container.registry.list_models()
    by_ver = {m.version: m for m in models}
    assert by_ver["v2"].stage == ModelStage.CHAMPION
    assert by_ver["v1"].stage == ModelStage.ARCHIVED

    # Instant rollback to v1
    rolled_back = container.registry.promote_model("v1")
    container.inference_service.reload_champion()
    assert rolled_back.version == "v1"
    active = container.inference_service.get_active_champion()
    assert active is not None
    assert active.version == "v1"
