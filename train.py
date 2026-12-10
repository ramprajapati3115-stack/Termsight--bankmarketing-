"""Tasks 2-5 - split, cross-validate, select, evaluate, serialize.

Usage:  python train.py
Outputs: artifacts/model.joblib, artifacts/model_meta.json, reports/RESULTS.md,
         reports/cv_results.csv, reports/threshold_table_test.csv, reports/figures/*.png
"""
from __future__ import annotations

import json
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split

from termsight import config
from termsight.data import clean, load_raw, split_xy
from termsight.evaluation import (
    CV_SCORING, best_f1_threshold, binary_metrics, save_confusion_matrix, save_pr_curve,
    threshold_table,
)
from termsight.models import candidate_models

SIMPLICITY_MARGIN = 0.01  # prefer the simpler/explainable model if CV AP is within this margin


def feature_importance(pipe, top: int = 15) -> pd.DataFrame:
    names = pipe.named_steps["prep"].named_steps["columns"].get_feature_names_out()
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "coef_"):
        values, kind = clf.coef_.ravel(), "logistic_coefficient"
    elif hasattr(clf, "feature_importances_"):
        values, kind = clf.feature_importances_, "impurity_importance"
    else:
        return pd.DataFrame()
    out = pd.DataFrame({"feature": names, kind: values})
    return out.reindex(out[kind].abs().sort_values(ascending=False).index).head(top)


def main() -> None:
    for d in (config.ARTIFACT_DIR, config.FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    df, clean_log = clean(raw)
    X, y = split_xy(df)
    assert "duration" not in X.columns, "duration must never reach the model"

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    print(f"Train {X_train.shape}, test {X_test.shape}, positive rate train={y_train.mean():.3f}")

    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    models = candidate_models()
    cv_rows = []
    for name, pipe in models.items():
        start = time.perf_counter()
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=CV_SCORING, n_jobs=1)
        row = {"model": name, "fit_seconds_total": round(time.perf_counter() - start, 2)}
        for metric in CV_SCORING:
            vals = scores[f"test_{metric}"]
            row[f"{metric}_mean"], row[f"{metric}_std"] = vals.mean(), vals.std()
        cv_rows.append(row)
        print(f"  {name:22s} AP={row['average_precision_mean']:.3f} "
              f"F1={row['f1_mean']:.3f} acc={row['accuracy_mean']:.3f}")
    cv_df = pd.DataFrame(cv_rows).set_index("model")
    cv_df.round(4).to_csv(config.REPORT_DIR / "cv_results.csv")

    # Selection: best CV average precision among real models; ties go to the explainable LR.
    contenders = cv_df.drop(index="dummy_most_frequent")
    best = contenders["average_precision_mean"].idxmax()
    lr_ap = contenders.loc["logistic_regression", "average_precision_mean"]
    if best != "logistic_regression" and contenders.loc[best, "average_precision_mean"] - lr_ap < SIMPLICITY_MARGIN:
        best = "logistic_regression"
    print(f"Selected: {best}")

    # Decision threshold chosen on out-of-fold TRAIN predictions (test set untouched).
    oof = cross_val_predict(models[best], X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    tuned_threshold = best_f1_threshold(y_train.to_numpy(), oof)

    final = models[best].fit(X_train, y_train)
    proba_test = final.predict_proba(X_test)[:, 1]
    test_default = binary_metrics(y_test, proba_test, 0.5)
    test_tuned = binary_metrics(y_test, proba_test, tuned_threshold)
    baseline_test = binary_metrics(
        y_test, models["dummy_most_frequent"].fit(X_train, y_train).predict_proba(X_test)[:, 1], 0.5)

    save_confusion_matrix(y_test, proba_test, 0.5, config.FIG_DIR / "confusion_matrix_t050.png",
                          f"{best} @ threshold 0.50")
    save_confusion_matrix(y_test, proba_test, tuned_threshold, config.FIG_DIR / "confusion_matrix_tuned.png",
                          f"{best} @ threshold {tuned_threshold:.2f}")
    save_pr_curve(y_test, proba_test, config.FIG_DIR / "precision_recall_curve.png", best)
    threshold_table(y_test.to_numpy(), proba_test).round(4).to_csv(
        config.REPORT_DIR / "threshold_table_test.csv", index=False)
    importance = feature_importance(final)
    importance.to_csv(config.REPORT_DIR / "feature_importance.csv", index=False)

    encoder = final.named_steps["prep"].named_steps["columns"].named_transformers_["cat"].named_steps["onehot"]
    known_categories = {c: [str(v) for v in cats]
                        for c, cats in zip(config.CATEGORICAL_FEATURES, encoder.categories_)}

    joblib.dump(final, config.MODEL_PATH)
    meta = {
        "project": "TermSight",
        "selected_model": best,
        "decision_threshold": tuned_threshold,
        "threshold_policy": "max F1 on 5-fold out-of-fold train predictions",
        "features": config.MODEL_FEATURES,
        "excluded_features": config.LEAKAGE_COLUMNS,
        "known_categories": known_categories,
        "cleaning": clean_log,
        "cv_results": cv_df.round(4).reset_index().to_dict(orient="records"),
        "test_metrics_threshold_0_5": test_default,
        "test_metrics_tuned_threshold": test_tuned,
        "test_metrics_dummy": baseline_test,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    config.META_PATH.write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")

    def fmt(m):
        cm = m["confusion_matrix"]
        return (f"| {m['threshold']:.2f} | {m['accuracy']:.3f} | {m['precision_yes']:.3f} | "
                f"{m['recall_yes']:.3f} | {m['f1_yes']:.3f} | {m['average_precision']:.3f} | "
                f"TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']} | {m['contacts_per_1000']} |")

    report = [
        "# TermSight - training results (auto-generated by train.py)", "",
        f"Cleaning: {clean_log}", "",
        "## 5-fold stratified CV on the training set (mean +/- std)", "",
        cv_df[[c for c in cv_df.columns if c.endswith(("_mean", "_std"))]].round(4).to_markdown(), "",
        f"**Selected model:** `{best}` (highest CV average precision; "
        f"LR preferred when within {SIMPLICITY_MARGIN} for explainability).", "",
        "## Held-out test set (used once, after selection)", "",
        "| threshold | accuracy | precision(yes) | recall(yes) | F1(yes) | avg precision | confusion | calls/1000 |",
        "|---|---|---|---|---|---|---|---|",
        "dummy: " + fmt(baseline_test), fmt(test_default), fmt(test_tuned), "",
        "Figures: reports/figures/confusion_matrix_t050.png, confusion_matrix_tuned.png, "
        "precision_recall_curve.png. Workload table: reports/threshold_table_test.csv.", "",
        "## Top features", "", importance.round(4).to_markdown(index=False),
    ]
    (config.REPORT_DIR / "RESULTS.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Saved {config.MODEL_PATH} and {config.META_PATH}; see reports/RESULTS.md")


if __name__ == "__main__":
    main()
