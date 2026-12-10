"""The three required candidate models, each a full preprocessing + classifier Pipeline."""
from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from . import config
from .features import build_preprocessor


def candidate_models() -> dict[str, Pipeline]:
    return {
        # Baseline: always predicts the majority class ("no"). Anything useful must beat it.
        "dummy_most_frequent": Pipeline([
            ("prep", build_preprocessor()),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        # class_weight="balanced" counteracts the ~11% positive rate.
        "logistic_regression": Pipeline([
            ("prep", build_preprocessor(scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                       random_state=config.RANDOM_STATE)),
        ]),
        # Trees do not need scaling; min_samples_leaf limits overfitting on 4k rows.
        "random_forest": Pipeline([
            ("prep", build_preprocessor(scale_numeric=False)),
            ("clf", RandomForestClassifier(
                n_estimators=400, min_samples_leaf=5, max_features="sqrt",
                class_weight="balanced_subsample", n_jobs=-1,
                random_state=config.RANDOM_STATE)),
        ]),
    }
