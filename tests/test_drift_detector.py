"""Tests for statistical PSI and KS-test drift detection."""

from __future__ import annotations

from driftguard.config import Settings
from driftguard.data.generator import SyntheticPaymentGenerator
from driftguard.domain.models import DriftStatus
from driftguard.ml.drift import StatisticalDriftDetector


def test_drift_detector_healthy_on_baseline_traffic(
    isolated_settings: Settings,
) -> None:
    gen = SyntheticPaymentGenerator()
    detector = StatisticalDriftDetector(isolated_settings)

    train_recs, _ = gen.generate_dataset(regime="baseline", n_samples=500, seed=11)
    live_recs, _ = gen.generate_dataset(regime="baseline", n_samples=120, seed=99)

    reference = detector.compute_reference(train_recs)
    report = detector.evaluate(reference, live_recs, model_version="v1")

    assert report.status == DriftStatus.HEALTHY
    assert report.overall_psi < isolated_settings.psi_warning_threshold


def test_drift_detector_flags_drifted_traffic(
    isolated_settings: Settings,
) -> None:
    gen = SyntheticPaymentGenerator()
    detector = StatisticalDriftDetector(isolated_settings)

    train_recs, _ = gen.generate_dataset(regime="baseline", n_samples=500, seed=11)
    drifted_recs, _ = gen.generate_dataset(regime="drifted", n_samples=120, seed=202)

    reference = detector.compute_reference(train_recs)
    report = detector.evaluate(reference, drifted_recs, model_version="v1")

    assert report.status == DriftStatus.DRIFT_DETECTED
    assert report.overall_psi >= isolated_settings.psi_alert_threshold
    assert report.max_ks >= isolated_settings.ks_alert_threshold
