"""Statistical drift detection using Population Stability Index (PSI) and Two-Sample KS test."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np

from driftguard.config import Settings
from driftguard.domain.interfaces import IDriftDetector
from driftguard.domain.models import DriftReport, DriftStatus, FeatureDriftMetric


class StatisticalDriftDetector(IDriftDetector):
    """Pure-NumPy PSI + Kolmogorov-Smirnov drift monitor."""

    def __init__(self, settings: Settings, n_bins: int = 5) -> None:
        self._settings = settings
        self._n_bins = n_bins

    def compute_reference(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        if not records:
            raise ValueError("Cannot compute drift reference from empty records")

        features_profile: dict[str, Any] = {}
        for feat in self._settings.raw_features:
            values = np.asarray([float(r[feat]) for r in records], dtype=np.float64)
            quantiles = np.linspace(0.0, 1.0, self._n_bins + 1)
            edges = np.unique(np.quantile(values, quantiles))
            if len(edges) < 3:
                lo, hi = float(np.min(values)), float(np.max(values))
                if hi <= lo:
                    hi = lo + 1.0
                edges = np.linspace(lo, hi, self._n_bins + 1)
            edges[0] = -np.inf
            edges[-1] = np.inf

            counts, _ = np.histogram(values, bins=edges)
            props = (counts + 0.5) / (len(values) + 0.5 * len(counts))
            props = props / np.sum(props)

            # Downsample sorted reference values for compact KS storage
            sorted_vals = np.sort(values)
            if len(sorted_vals) > 400:
                idx = np.linspace(0, len(sorted_vals) - 1, 400, dtype=int)
                sorted_vals = sorted_vals[idx]

            features_profile[feat] = {
                "bin_edges": [
                    None if np.isneginf(e) or np.isposinf(e) else float(e)
                    for e in edges
                ],
                "expected_props": [float(p) for p in props],
                "mean": float(np.mean(values)),
                "std": float(max(np.std(values), 1e-6)),
                "ref_sample": [float(v) for v in sorted_vals],
            }

        return {"raw": features_profile, "sample_count": len(records)}

    @staticmethod
    def _decode_edges(raw_edges: list[float | None]) -> np.ndarray:
        decoded = []
        for idx, val in enumerate(raw_edges):
            if val is None:
                decoded.append(-np.inf if idx == 0 else np.inf)
            else:
                decoded.append(float(val))
        return np.asarray(decoded, dtype=np.float64)

    @staticmethod
    def _compute_psi(
        expected: np.ndarray,
        current_vals: np.ndarray,
        edges: np.ndarray,
        prior_strength: float = 15.0,
    ) -> float:
        if len(current_vals) == 0:
            return 0.0
        counts, _ = np.histogram(current_vals, bins=edges)
        expected_safe = np.clip(expected, 1e-6, None)
        expected_safe = expected_safe / np.sum(expected_safe)
        # Bayesian Dirichlet smoothing suppresses finite-sample variance on small windows
        actual = (counts + prior_strength * expected_safe) / (
            len(current_vals) + prior_strength
        )
        actual = actual / np.sum(actual)
        psi = np.sum((actual - expected_safe) * np.log(actual / expected_safe))
        if not np.isfinite(psi):
            return 0.0
        return float(max(0.0, psi))

    @staticmethod
    def _compute_ks(ref_sorted: np.ndarray, cur_vals: np.ndarray) -> float:
        if len(ref_sorted) == 0 or len(cur_vals) == 0:
            return 0.0
        cur_sorted = np.sort(cur_vals)
        grid = np.concatenate([ref_sorted, cur_sorted])
        cdf_ref = np.searchsorted(ref_sorted, grid, side="right") / len(ref_sorted)
        cdf_cur = np.searchsorted(cur_sorted, grid, side="right") / len(cur_vals)
        return float(np.max(np.abs(cdf_ref - cdf_cur)))

    def _classify_feature(self, psi: float, ks_stat: float) -> DriftStatus:
        if (
            psi >= self._settings.psi_alert_threshold
            or ks_stat >= self._settings.ks_alert_threshold * 1.75
        ):
            return DriftStatus.DRIFT_DETECTED
        if (
            psi >= self._settings.psi_warning_threshold
            or ks_stat >= self._settings.ks_alert_threshold
        ):
            return DriftStatus.WARNING
        return DriftStatus.HEALTHY

    def evaluate(
        self,
        reference: dict[str, Any],
        current_records: list[dict[str, Any]],
        model_version: str,
    ) -> DriftReport:
        now = datetime.now(timezone.utc).isoformat()
        raw_ref = reference.get("raw", {})

        if not current_records or not raw_ref:
            empty_metrics = [
                FeatureDriftMetric(
                    feature=feat,
                    psi=0.0,
                    ks_statistic=0.0,
                    baseline_mean=round(float(raw_ref.get(feat, {}).get("mean", 0.0)), 3),
                    current_mean=0.0,
                    status=DriftStatus.HEALTHY,
                )
                for feat in self._settings.raw_features
            ]
            return DriftReport(
                overall_psi=0.0,
                max_ks=0.0,
                status=DriftStatus.HEALTHY,
                sample_count=0,
                model_version=model_version,
                features=empty_metrics,
                recommendation="Awaiting live traffic window to evaluate feature drift.",
                evaluated_at=now,
            )

        if len(current_records) < self._settings.min_drift_samples:
            warmup_metrics = []
            for feat in self._settings.raw_features:
                cur_vals = np.asarray(
                    [float(r[feat]) for r in current_records], dtype=np.float64
                )
                warmup_metrics.append(
                    FeatureDriftMetric(
                        feature=feat,
                        psi=0.0,
                        ks_statistic=0.0,
                        baseline_mean=round(
                            float(raw_ref.get(feat, {}).get("mean", 0.0)), 3
                        ),
                        current_mean=round(float(np.mean(cur_vals)), 3),
                        status=DriftStatus.HEALTHY,
                    )
                )
            return DriftReport(
                overall_psi=0.0,
                max_ks=0.0,
                status=DriftStatus.HEALTHY,
                sample_count=len(current_records),
                model_version=model_version,
                features=warmup_metrics,
                recommendation=(
                    f"Collecting live traffic window ({len(current_records)}/"
                    f"{self._settings.min_drift_samples} samples) before evaluating statistical drift."
                ),
                evaluated_at=now,
            )

        feature_metrics: list[FeatureDriftMetric] = []
        for feat in self._settings.raw_features:
            profile = raw_ref[feat]
            edges = self._decode_edges(profile["bin_edges"])
            expected = np.asarray(profile["expected_props"], dtype=np.float64)
            ref_sample = np.asarray(profile["ref_sample"], dtype=np.float64)
            cur_vals = np.asarray([float(r[feat]) for r in current_records], dtype=np.float64)

            psi = self._compute_psi(expected, cur_vals, edges)
            ks_stat = self._compute_ks(ref_sample, cur_vals)
            status = self._classify_feature(psi, ks_stat)

            feature_metrics.append(
                FeatureDriftMetric(
                    feature=feat,
                    psi=round(psi, 4),
                    ks_statistic=round(ks_stat, 4),
                    baseline_mean=round(float(profile["mean"]), 3),
                    current_mean=round(float(np.mean(cur_vals)), 3),
                    status=status,
                )
            )

        overall_psi = float(np.mean([m.psi for m in feature_metrics]))
        max_ks = float(max(m.ks_statistic for m in feature_metrics))
        drifted_features = [m.feature for m in feature_metrics if m.status == DriftStatus.DRIFT_DETECTED]
        warning_features = [m.feature for m in feature_metrics if m.status == DriftStatus.WARNING]

        if overall_psi >= self._settings.psi_alert_threshold or len(drifted_features) >= 2:
            overall_status = DriftStatus.DRIFT_DETECTED
            recommendation = (
                f"Severe distribution shift detected on {', '.join(drifted_features or ['features'])}. "
                "Trigger Continuous Training pipeline to adapt Champion model."
            )
        elif (
            overall_psi >= self._settings.psi_warning_threshold
            or max_ks >= self._settings.ks_alert_threshold
            or len(warning_features) >= 3
            or len(drifted_features) == 1
        ):
            overall_status = DriftStatus.WARNING
            recommendation = (
                f"Moderate drift observed on {', '.join(drifted_features + warning_features)}. "
                "Monitor incoming window closely or pre-warm Challenger."
            )
        else:
            overall_status = DriftStatus.HEALTHY
            recommendation = "Live traffic matches baseline training distribution. Champion is healthy."

        return DriftReport(
            overall_psi=round(overall_psi, 4),
            max_ks=round(max_ks, 4),
            status=overall_status,
            sample_count=len(current_records),
            model_version=model_version,
            features=feature_metrics,
            recommendation=recommendation,
            evaluated_at=now,
        )
