"""Tests for statistical PSI and KS-test drift detection."""

from __future__ import annotations

import math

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


def test_drift_detector_suppresses_small_window_false_alarms(
    isolated_settings: Settings,
) -> None:
    gen = SyntheticPaymentGenerator()
    detector = StatisticalDriftDetector(isolated_settings)
    train_recs, _ = gen.generate_dataset(regime="baseline", n_samples=400, seed=11)
    drifted_recs, _ = gen.generate_dataset(regime="drifted", n_samples=20, seed=55)
    reference = detector.compute_reference(train_recs)

    for n in (0, 1, isolated_settings.min_drift_samples - 1):
        report = detector.evaluate(reference, drifted_recs[:n], model_version="v1")
        assert report.status == DriftStatus.HEALTHY
        assert report.overall_psi == 0.0
        assert report.max_ks == 0.0
        assert report.sample_count == n


def test_drift_detector_handles_constant_and_boundary_values(
    isolated_settings: Settings,
) -> None:
    detector = StatisticalDriftDetector(isolated_settings)
    const_row = {
        "amount": 1.0,
        "hour": 0,
        "distance_km": 0.0,
        "txn_velocity_1h": 0,
        "device_trust_score": 1.0,
        "merchant_risk_score": 0.0,
    }
    extreme_row = {
        "amount": 500000.0,
        "hour": 23,
        "distance_km": 5000.0,
        "txn_velocity_1h": 50,
        "device_trust_score": 0.0,
        "merchant_risk_score": 1.0,
    }
    reference = detector.compute_reference([const_row] * 30)
    report = detector.evaluate(reference, [extreme_row] * 20, model_version="v1")

    assert math.isfinite(report.overall_psi)
    assert math.isfinite(report.max_ks)
    assert all(math.isfinite(f.psi) and math.isfinite(f.ks_statistic) for f in report.features)
