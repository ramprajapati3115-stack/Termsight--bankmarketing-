"""Leakage-safe preprocessing. Everything learned (medians, scales, categories) is
fitted inside the Pipeline, so cross-validation refits it on each training fold."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config


def add_pdays_features(X: pd.DataFrame) -> pd.DataFrame:
    """Stateless: pdays=999 is a sentinel. Split it into a flag + a real number of days.
    Module-level function so the fitted pipeline can be pickled with joblib."""
    X = X.copy()
    pdays = pd.to_numeric(X["pdays"], errors="coerce")
    X["previously_contacted"] = (pdays != config.PDAYS_SENTINEL).astype(int)
    X["pdays"] = pdays.where(pdays != config.PDAYS_SENTINEL, np.nan)
    return X


NUMERIC_OUT = config.NUMERIC_FEATURES + ["previously_contacted"]


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=False))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    # "unknown" is kept as its own category on purpose: missingness is informative here.
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("num", Pipeline(numeric_steps), NUMERIC_OUT),
        ("cat", categorical, config.CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("pdays", FunctionTransformer(add_pdays_features, validate=False)),
        ("columns", columns),
    ])
