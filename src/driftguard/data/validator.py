"""Schema, boundary, and class-balance validation for datasets."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from driftguard.config import Settings
from driftguard.domain.interfaces import IDataValidator
from driftguard.domain.models import ValidationCheck, ValidationReport


class DataValidator(IDataValidator):
    """Validates raw payment datasets against expected schema and numeric bounds."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def validate(
        self, records: list[dict[str, Any]], labels: np.ndarray | None = None
    ) -> ValidationReport:
        checks: list[ValidationCheck] = []
        row_count = len(records)

        non_empty = row_count >= 10 if labels is not None else row_count >= 1
        checks.append(
            ValidationCheck(
                name="minimum_sample_count",
                passed=non_empty,
                detail=f"Received {row_count} records",
            )
        )

        if row_count == 0:
            return ValidationReport(
                passed=False, row_count=0, fraud_rate=0.0, checks=checks
            )

        required = set(self._settings.raw_features)
        missing_rows = 0
        invalid_numeric = 0
        out_of_bounds = 0

        for rec in records:
            if not required.issubset(rec.keys()):
                missing_rows += 1
                continue
            for feat, (lo, hi) in self._settings.feature_bounds.items():
                val = rec.get(feat)
                if val is None or isinstance(val, bool):
                    invalid_numeric += 1
                    continue
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    invalid_numeric += 1
                    continue
                if math.isnan(fval) or math.isinf(fval):
                    invalid_numeric += 1
                elif fval < lo or fval > hi:
                    out_of_bounds += 1

        checks.append(
            ValidationCheck(
                name="required_columns_present",
                passed=missing_rows == 0,
                detail=f"{missing_rows} rows missing required features",
            )
        )
        checks.append(
            ValidationCheck(
                name="no_nan_or_invalid_values",
                passed=invalid_numeric == 0,
                detail=f"{invalid_numeric} invalid/NaN/Inf values found",
            )
        )
        checks.append(
            ValidationCheck(
                name="feature_range_bounds",
                passed=out_of_bounds == 0,
                detail=f"{out_of_bounds} out-of-bounds values found",
            )
        )

        fraud_rate = 0.0
        if labels is not None:
            length_ok = len(labels) == row_count
            unique_vals = set(np.unique(labels).tolist())
            binary_ok = unique_vals.issubset({0, 1}) and len(unique_vals) == 2
            fraud_rate = float(np.mean(labels)) if length_ok and row_count > 0 else 0.0
            balance_ok = 0.01 <= fraud_rate <= 0.60
            checks.append(
                ValidationCheck(
                    name="label_integrity_and_balance",
                    passed=length_ok and binary_ok and balance_ok,
                    detail=f"Fraud rate={fraud_rate:.3f}, classes={sorted(unique_vals)}",
                )
            )

        passed = all(c.passed for c in checks)
        return ValidationReport(
            passed=passed,
            row_count=row_count,
            fraud_rate=round(fraud_rate, 4),
            checks=checks,
        )
