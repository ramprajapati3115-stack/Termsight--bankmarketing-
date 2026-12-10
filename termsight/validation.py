"""Input validation for inference (shared by predict.py and api.py)."""
from __future__ import annotations

import math

from . import config


class RecordError(ValueError):
    """Raised when a customer record cannot be scored."""


def validate_record(record: dict, known_categories: dict | None = None) -> tuple[dict, list[str]]:
    """Return (clean_record, warnings). Raise RecordError for anything unscorable.

    - all 19 allowed pre-call fields are required
    - `duration` (post-call leakage) is ignored with a warning, never used
    - numeric fields must be finite numbers
    - unseen category values are allowed (OneHotEncoder ignores them) but reported
    """
    if not isinstance(record, dict):
        raise RecordError("Customer record must be a JSON object of field -> value.")
    warnings: list[str] = []

    for col in config.LEAKAGE_COLUMNS:
        if col in record:
            warnings.append(f"'{col}' was supplied but ignored: it is only known after the call.")

    missing = [c for c in config.MODEL_FEATURES if c not in record or record[c] is None]
    if missing:
        raise RecordError(f"Missing required field(s): {missing}")

    extra = sorted(set(record) - set(config.MODEL_FEATURES) - set(config.LEAKAGE_COLUMNS))
    if extra:
        warnings.append(f"Unrecognised field(s) ignored: {extra}")

    clean: dict = {}
    for col in config.NUMERIC_FEATURES:
        value = record[col]
        if isinstance(value, bool):
            raise RecordError(f"'{col}' must be numeric, got a boolean.")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise RecordError(f"'{col}' must be numeric, got {value!r}.") from None
        if not math.isfinite(number):
            raise RecordError(f"'{col}' must be a finite number, got {value!r}.")
        clean[col] = number

    for col in config.CATEGORICAL_FEATURES:
        value = record[col]
        if not isinstance(value, str) or not value.strip():
            raise RecordError(f"'{col}' must be a non-empty text value, got {value!r}.")
        value = value.strip()
        clean[col] = value
        if known_categories and value not in known_categories.get(col, [value]):
            warnings.append(
                f"Unseen category {col}={value!r}: treated as all-zero one-hot (no crash).")
    return clean, warnings
