"""Open/Closed strategy implementations for pluggable fraud classifiers."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from driftguard.domain.interfaces import IModelTrainer


def _normalize_importances(weights: np.ndarray) -> np.ndarray:
    abs_w = np.abs(np.asarray(weights, dtype=np.float64))
    total = float(np.sum(abs_w))
    if total <= 1e-12:
        return np.full_like(abs_w, 1.0 / max(1, len(abs_w)))
    return abs_w / total


class LogisticRegressionTrainer(IModelTrainer):
    """Scaled Logistic Regression baseline classifier."""

    @property
    def algorithm_name(self) -> str:
        return "LogisticRegression"

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> Any:
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=500, class_weight="balanced", random_state=42
                    ),
                ),
            ]
        )
        pipeline.fit(X_train, y_train)
        return pipeline

    def predict_proba(self, model: Any, X: np.ndarray) -> np.ndarray:
        return np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)

    def feature_importances(self, model: Any) -> np.ndarray:
        clf = model.named_steps["clf"]
        return _normalize_importances(clf.coef_[0])


class RandomForestTrainer(IModelTrainer):
    """Balanced Random Forest ensemble classifier."""

    @property
    def algorithm_name(self) -> str:
        return "RandomForest"

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> Any:
        model = RandomForestClassifier(
            n_estimators=80,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
        model.fit(X_train, y_train)
        return model

    def predict_proba(self, model: Any, X: np.ndarray) -> np.ndarray:
        return np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)

    def feature_importances(self, model: Any) -> np.ndarray:
        return _normalize_importances(model.feature_importances_)


class GradientBoostingTrainer(IModelTrainer):
    """Gradient Boosted Trees classifier for non-linear fraud interactions."""

    @property
    def algorithm_name(self) -> str:
        return "GradientBoosting"

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> Any:
        model = GradientBoostingClassifier(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.08,
            random_state=42,
        )
        model.fit(X_train, y_train)
        return model

    def predict_proba(self, model: Any, X: np.ndarray) -> np.ndarray:
        return np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)

    def feature_importances(self, model: Any) -> np.ndarray:
        return _normalize_importances(model.feature_importances_)


class TrainerFactory:
    """Registry mapping algorithm names to IModelTrainer strategies."""

    def __init__(self) -> None:
        trainers: list[IModelTrainer] = [
            LogisticRegressionTrainer(),
            RandomForestTrainer(),
            GradientBoostingTrainer(),
        ]
        self._by_name: dict[str, IModelTrainer] = {
            t.algorithm_name: t for t in trainers
        }

    def all_trainers(self) -> list[IModelTrainer]:
        return list(self._by_name.values())

    def get(self, algorithm_name: str) -> IModelTrainer:
        if algorithm_name not in self._by_name:
            raise KeyError(f"Unknown trainer algorithm: {algorithm_name}")
        return self._by_name[algorithm_name]
