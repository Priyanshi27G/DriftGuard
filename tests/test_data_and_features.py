"""Tests for data validation and DRY feature engineering parity."""

from __future__ import annotations

import numpy as np

from driftguard.config import Settings
from driftguard.data.features import FeatureEngineer
from driftguard.data.generator import SyntheticPaymentGenerator
from driftguard.data.validator import DataValidator
from driftguard.domain.models import TransactionInput


def test_validator_accepts_clean_baseline_data(isolated_settings: Settings) -> None:
    gen = SyntheticPaymentGenerator()
    records, labels = gen.generate_dataset(regime="baseline", n_samples=100, seed=7)
    validator = DataValidator(isolated_settings)

    report = validator.validate(records, labels)
    assert report.passed is True
    assert report.row_count == 100
    assert 0.05 <= report.fraud_rate <= 0.40


def test_validator_rejects_missing_nan_and_out_of_bounds(
    isolated_settings: Settings,
) -> None:
    validator = DataValidator(isolated_settings)
    bad_records = [
        {
            "amount": -50.0,  # out of bounds
            "hour": 12,
            "distance_km": 5.0,
            "txn_velocity_1h": 1,
            "device_trust_score": float("nan"),
            "merchant_risk_score": 0.2,
        },
        {"amount": 100.0},  # missing columns
    ]
    report = validator.validate(bad_records)
    assert report.passed is False
    failed_names = {c.name for c in report.checks if not c.passed}
    assert "required_columns_present" in failed_names
    assert "no_nan_or_invalid_values" in failed_names
    assert "feature_range_bounds" in failed_names

    empty_report = validator.validate([])
    assert empty_report.passed is False
    assert empty_report.checks[0].name == "minimum_sample_count"
    assert empty_report.checks[0].passed is False


def test_feature_engineer_training_serving_parity() -> None:
    engineer = FeatureEngineer()
    raw = {
        "amount": 12500.0,
        "hour": 23,
        "distance_km": 420.5,
        "txn_velocity_1h": 6,
        "device_trust_score": 0.25,
        "merchant_risk_score": 0.82,
    }
    batch_vec = engineer.transform_records([raw])
    single_vec = engineer.transform_single(TransactionInput(**raw))

    assert batch_vec.shape == (1, len(engineer.feature_names))
    np.testing.assert_allclose(batch_vec, single_vec, rtol=1e-9, atol=1e-9)
