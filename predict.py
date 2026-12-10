"""Task 5 - score one customer record BEFORE calling them.

Usage:
  python predict.py --json examples/customer_example.json
  python predict.py --json-string "{\"age\": 35, ...}"
  python predict.py --json examples/customer_example.json --explain   # + GenAI call brief

Returns JSON: {"prediction": "yes"|"no", "probability_yes": float, "threshold": float, "warnings": [...]}
`duration` is never required; if supplied it is ignored with a warning.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from termsight import config
from termsight.validation import RecordError, validate_record


def load_artifacts():
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError("No trained model found. Run `python train.py` first.")
    meta = json.loads(config.META_PATH.read_text(encoding="utf-8"))
    return joblib.load(config.MODEL_PATH), meta


def predict_record(record: dict, model=None, meta=None) -> dict:
    if model is None or meta is None:
        model, meta = load_artifacts()
    clean, warnings = validate_record(record, meta.get("known_categories"))
    frame = pd.DataFrame([clean], columns=config.MODEL_FEATURES)
    proba = float(model.predict_proba(frame)[0, 1])
    threshold = float(meta["decision_threshold"])
    return {
        "prediction": "yes" if proba >= threshold else "no",
        "probability_yes": round(proba, 4),
        "threshold": threshold,
        "model": meta["selected_model"],
        "uses_duration": False,
        "warnings": warnings,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="TermSight pre-call subscription prediction")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--json", type=Path, help="path to a JSON file with one customer record")
    src.add_argument("--json-string", help="the customer record as an inline JSON string")
    parser.add_argument("--explain", action="store_true",
                        help="add an LLM-written call brief (needs requirements-genai.txt)")
    args = parser.parse_args(argv)

    try:
        text = args.json.read_text(encoding="utf-8") if args.json else args.json_string
        record = json.loads(text)
        result = predict_record(record)
    except (json.JSONDecodeError, OSError) as exc:
        print(json.dumps({"error": f"Could not read input JSON: {exc}"}), file=sys.stderr)
        return 2
    except RecordError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 3

    if args.explain:
        from termsight.genai.call_brief import write_call_brief
        result["call_brief"] = write_call_brief(record, result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
