"""Central configuration for TermSight. Every constant the assessment fixes lives here."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_FILE = DATA_DIR / "bank-additional.csv"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "model.joblib"
META_PATH = ARTIFACT_DIR / "model_meta.json"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

# Assessment rules (Set E): 80/20 stratified split, 5-fold stratified CV, seed 42.
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET = "y"
POSITIVE_LABEL = "yes"

# `duration` is only known AFTER the call ends -> post-event leakage. Never model it.
LEAKAGE_COLUMNS = ["duration"]

# Explicit column lists (do not rely on dtype inference: pandas 3 changed string dtypes).
CATEGORICAL_FEATURES = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]
NUMERIC_FEATURES = [
    "age", "campaign", "pdays", "previous",
    "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed",
]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES  # 19 allowed pre-call fields

# pdays == 999 means "never contacted before" (a sentinel, not a real number of days).
PDAYS_SENTINEL = 999

# Primary CV metric: average precision (PR-AUC) suits an ~11% positive class.
PRIMARY_METRIC = "average_precision"
