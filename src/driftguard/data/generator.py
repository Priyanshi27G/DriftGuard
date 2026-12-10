"""Realistic digital payment dataset generator supporting baseline & drifted regimes."""

from __future__ import annotations

from typing import Any

import numpy as np

from driftguard.domain.models import TransactionInput


class SyntheticPaymentGenerator:
    """Generates labeled payment transactions and live traffic batches."""

    @staticmethod
    def _clip_record(
        amount: float,
        hour: int,
        distance_km: float,
        txn_velocity_1h: int,
        device_trust_score: float,
        merchant_risk_score: float,
    ) -> dict[str, Any]:
        return {
            "amount": round(float(np.clip(amount, 1.0, 499000.0)), 2),
            "hour": int(np.clip(hour, 0, 23)),
            "distance_km": round(float(np.clip(distance_km, 0.0, 4900.0)), 2),
            "txn_velocity_1h": int(np.clip(txn_velocity_1h, 0, 50)),
            "device_trust_score": round(float(np.clip(device_trust_score, 0.0, 1.0)), 3),
            "merchant_risk_score": round(float(np.clip(merchant_risk_score, 0.0, 1.0)), 3),
        }

    def generate_dataset(
        self,
        regime: str = "baseline",
        n_samples: int = 1000,
        seed: int = 42,
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        """Generate (records, labels) for 'baseline' or 'drifted' traffic regimes."""
        if regime not in {"baseline", "drifted"}:
            raise ValueError(f"Unsupported regime '{regime}'. Expected 'baseline' or 'drifted'.")

        rng = np.random.default_rng(seed)
        fraud_rate = 0.16 if regime == "baseline" else 0.24
        n_fraud = max(1, int(round(n_samples * fraud_rate)))
        n_legit = n_samples - n_fraud

        records: list[dict[str, Any]] = []
        labels: list[int] = []

        if regime == "baseline":
            # Legitimate: mostly everyday daytime UPI/card spend, with ~14% legitimate travel/evening overlap
            for _ in range(n_legit):
                is_edge_legit = rng.random() < 0.14
                records.append(
                    self._clip_record(
                        amount=rng.uniform(9000.0, 48000.0)
                        if is_edge_legit
                        else rng.lognormal(mean=7.1, sigma=0.78),
                        hour=int(rng.choice([0, 1, 20, 21, 22, 23]))
                        if is_edge_legit
                        else int(rng.choice([9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])),
                        distance_km=rng.uniform(40.0, 380.0)
                        if is_edge_legit
                        else rng.exponential(scale=9.0),
                        txn_velocity_1h=int(rng.integers(2, 7))
                        if is_edge_legit
                        else int(rng.integers(0, 3)),
                        device_trust_score=rng.uniform(0.28, 0.72)
                        if is_edge_legit
                        else rng.beta(a=7.5, b=1.8),
                        merchant_risk_score=rng.uniform(0.35, 0.74)
                        if is_edge_legit
                        else rng.beta(a=1.8, b=6.8),
                    )
                )
                labels.append(0)

            # Baseline fraud: mostly large night transfers, with ~18% subtler fraud overlapping daytime/medium spend
            for _ in range(n_fraud):
                is_subtle = rng.random() < 0.18
                records.append(
                    self._clip_record(
                        amount=rng.uniform(2500.0, 22000.0)
                        if is_subtle
                        else rng.uniform(18000.0, 95000.0),
                        hour=int(rng.integers(9, 22))
                        if is_subtle
                        else int(rng.choice([0, 1, 2, 3, 4, 22, 23])),
                        distance_km=rng.uniform(10.0, 220.0)
                        if is_subtle
                        else rng.uniform(120.0, 1600.0),
                        txn_velocity_1h=int(rng.integers(1, 6))
                        if is_subtle
                        else int(rng.integers(4, 11)),
                        device_trust_score=rng.uniform(0.35, 0.80)
                        if is_subtle
                        else rng.beta(a=1.6, b=6.0),
                        merchant_risk_score=rng.uniform(0.30, 0.72)
                        if is_subtle
                        else rng.beta(a=5.0, b=2.0),
                    )
                )
                labels.append(1)
        else:
            # Drifted legitimate: festive shopping surge (higher amounts, late-evening flash sales, still trusted devices)
            for _ in range(n_legit):
                records.append(
                    self._clip_record(
                        amount=rng.uniform(6000.0, 42000.0),
                        hour=int(rng.integers(8, 24)),
                        distance_km=rng.exponential(scale=30.0),
                        txn_velocity_1h=int(rng.integers(1, 6)),
                        device_trust_score=rng.beta(a=7.0, b=2.0),
                        merchant_risk_score=rng.beta(a=2.0, b=6.0),
                    )
                )
                labels.append(0)

            # Drifted fraud: daytime micro-structuring velocity attacks using cloned/trusted-looking devices
            # Stale baseline models over-rely on large amount + night + low device trust and suffer sharp F1 drop.
            for _ in range(n_fraud):
                records.append(
                    self._clip_record(
                        amount=rng.uniform(2000.0, 9500.0),
                        hour=int(rng.integers(10, 19)),
                        distance_km=rng.uniform(5.0, 45.0),
                        txn_velocity_1h=int(rng.integers(10, 31)),
                        device_trust_score=rng.uniform(0.55, 0.88),
                        merchant_risk_score=rng.uniform(0.68, 0.98),
                    )
                )
                labels.append(1)

        indices = rng.permutation(len(records))
        shuffled_records = [records[i] for i in indices]
        shuffled_labels = np.array([labels[i] for i in indices], dtype=np.int64)
        return shuffled_records, shuffled_labels

    def generate_traffic_batch(
        self, regime: str = "baseline", count: int = 30, seed: int | None = None
    ) -> list[TransactionInput]:
        """Generate validated TransactionInput objects for live traffic simulation."""
        actual_seed = seed if seed is not None else int(np.random.SeedSequence().generate_state(1)[0])
        records, _ = self.generate_dataset(regime=regime, n_samples=count, seed=actual_seed)
        return [TransactionInput(**rec) for rec in records]
