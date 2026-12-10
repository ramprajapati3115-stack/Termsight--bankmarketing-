"""Input-validation tests. Run: python -m pytest -q   (no trained model needed)."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from termsight import config  # noqa: E402
from termsight.features import add_pdays_features  # noqa: E402
from termsight.validation import RecordError, validate_record  # noqa: E402


def example():
    return json.loads((ROOT / "examples" / "customer_example.json").read_text())


def test_valid_record_passes():
    clean, warnings = validate_record(example())
    assert set(clean) == set(config.MODEL_FEATURES)
    assert warnings == []


def test_duration_is_ignored_not_required():
    rec = example()
    rec["duration"] = 300
    clean, warnings = validate_record(rec)
    assert "duration" not in clean
    assert any("duration" in w for w in warnings)


def test_missing_field_rejected():
    rec = example()
    del rec["euribor3m"]
    with pytest.raises(RecordError, match="Missing"):
        validate_record(rec)


@pytest.mark.parametrize("bad", ["forty", None, float("nan"), True])
def test_non_numeric_rejected(bad):
    rec = example()
    rec["age"] = bad
    with pytest.raises(RecordError):
        validate_record(rec)


def test_unseen_category_warns_not_crashes():
    rec = example()
    rec["job"] = "astronaut"
    _, warnings = validate_record(rec, {"job": ["admin.", "technician"]})
    assert any("Unseen category" in w for w in warnings)


def test_pdays_sentinel_becomes_flag():
    out = add_pdays_features(pd.DataFrame({"pdays": [999, 6]}))
    assert out["previously_contacted"].tolist() == [0, 1]
    assert pd.isna(out.loc[0, "pdays"]) and out.loc[1, "pdays"] == 6


def test_duration_not_a_model_feature():
    assert "duration" not in config.MODEL_FEATURES
    assert len(config.MODEL_FEATURES) == 19
