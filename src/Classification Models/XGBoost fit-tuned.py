"""Cancellation classifier tuned against overfitting and underfitting.

Run from the repository root:  python "src/Classification Models/XGBoost fit-tuned.py"

How it works:
1. Split H2 into train / validation / test (60 / 20 / 20, stratified on IsCanceled).
   The test part is the same 20% holdout every other classifier uses.
2. Fit reference models on train and score them on train and validation:
   GaussianNB and LDA (simple, expected to underfit) and an untuned deep XGBoost
   (flexible, expected to overfit). The train-validation ROC-AUC gap shows which is which.
3. Search XGBoost settings that control model complexity (tree depth, minimum child
   weight, L2 penalty), with early stopping on the validation set to choose the number
   of trees. The winner has the best validation ROC-AUC among settings whose
   train-validation gap is at most MAX_GAP.
4. Pick the decision threshold on validation, then score the winner on test once.

Features follow the existing tuned classifier: ADR and DepositType are left out.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # lets this file run directly and still import src.preprocessing

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

from src.preprocessing import (Configuration, get_classification_split, load_clean_data,
                               make_classification_pipeline)

TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"
ARTIFACTS_DIR = ROOT / "artifacts"

RANDOM_STATE = 42
DROPPED = ["ADR", "DepositType"]
# Largest train-validation ROC-AUC gap we accept. Above it the model is memorising training rows.
MAX_GAP = 0.03
# Settings that control how complex each tree can get.
GRID = {
    "max_depth": [4, 6, 8],
    "min_child_weight": [1, 10, 20],
    "reg_lambda": [1.0, 10.0, 50.0],
}
FIXED = dict(learning_rate=0.05, subsample=0.8, colsample_bytree=0.6)
MAX_TREES = 3000
EARLY_STOPPING = 100


def get_classification_train_val_test(df, val_size=0.25):
    """Split into train / validation / test (60 / 20 / 20 by default), stratified on IsCanceled.

    The test part is the same 20% holdout that get_classification_split() returns.
    The validation part is carved out of the 80% training part, so it is used to
    compare settings and spot over/underfitting while the test part stays untouched.
    """
    X_train, X_test, y_train, y_test = get_classification_split(df)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_size, random_state=RANDOM_STATE, stratify=y_train)
    return X_train, X_val, X_test, y_train, y_val, y_test


def _xgb(n_jobs, **params):
    return XGBClassifier(objective="binary:logistic", tree_method="hist", eval_metric="auc",
                         n_jobs=n_jobs, random_state=RANDOM_STATE, **params)


def _build(model):
    return make_classification_pipeline(model, include_adr=False, include_deposit_type=False)


def feature_summary():
    """Source columns and engineered model inputs used by this classifier."""
    c = Configuration["classification"]
    return {
        "source_columns": [col for col in c["raw"] if col not in DROPPED],
        "log_scaled": [col for col in c["num_log"] if col not in DROPPED],
        "scaled": c["num_plain"],
        "binary": c["binary"],
        "one_hot": [col for col in c["category_low"] if col not in DROPPED],
        "one_hot_rare_grouped": c["category_high"],
        "dropped": DROPPED,
    }


def fit_report(proba_train, y_train, proba_val, y_val):
    train_auc = roc_auc_score(y_train, proba_train)
    val_auc = roc_auc_score(y_val, proba_val)
    gap = train_auc - val_auc
    if gap > MAX_GAP:
        verdict = "overfit"
    elif val_auc < 0.82:
        verdict = "underfit"
    else:
        verdict = "good fit"
    return {
        "train_accuracy": accuracy_score(y_train, proba_train >= 0.5),
        "val_accuracy": accuracy_score(y_val, proba_val >= 0.5),
        "train_f1": f1_score(y_train, proba_train >= 0.5),
        "val_f1": f1_score(y_val, proba_val >= 0.5),
        "train_roc_auc": train_auc,
        "val_roc_auc": val_auc,
        "auc_gap": gap,
        "verdict": verdict,
    }


def reference_models(X_train, y_train, X_val, y_val, n_jobs):
    """Simple and untuned models that show what under- and overfitting look like here."""
    models = {
        "GaussianNB": GaussianNB(),
        "LDA (shrinkage)": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        "XGBoost untuned (depth 8, 1000 trees)": _xgb(n_jobs, n_estimators=1000, max_depth=8,
                                                      learning_rate=0.1),
    }
    rows = []
    for name, model in models.items():
        pipe = _build(model).fit(X_train, y_train)
        rows.append({"model": name, **fit_report(pipe.predict_proba(X_train)[:, 1], y_train,
                                                 pipe.predict_proba(X_val)[:, 1], y_val)})
    return rows


def search_xgboost(A_train, y_train, A_val, y_val, n_jobs):
    """Try each complexity setting, stopping tree growth when validation AUC stops improving."""
    rows, models = [], []
    for depth in GRID["max_depth"]:
        for mcw in GRID["min_child_weight"]:
            for lam in GRID["reg_lambda"]:
                params = dict(max_depth=depth, min_child_weight=mcw, reg_lambda=lam, **FIXED)
                model = _xgb(n_jobs, n_estimators=MAX_TREES, early_stopping_rounds=EARLY_STOPPING,
                             **params)
                model.fit(A_train, y_train, eval_set=[(A_train, y_train), (A_val, y_val)],
                          verbose=False)
                report = fit_report(model.predict_proba(A_train)[:, 1], y_train,
                                    model.predict_proba(A_val)[:, 1], y_val)
                rows.append({"model": "XGBoost", **params, "n_trees": model.best_iteration + 1,
                             **report})
                models.append(model)
    return rows, models


def pick(rows):
    allowed = [i for i, r in enumerate(rows) if r["auc_gap"] <= MAX_GAP]
    pool = allowed or range(len(rows))  # fall back to the smallest-risk pick if none qualify
    key = (lambda i: rows[i]["val_roc_auc"]) if allowed else (lambda i: -rows[i]["auc_gap"])
    return max(pool, key=key)


def best_threshold(y, proba):
    precision, recall, thresholds = precision_recall_curve(y, proba)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[np.argmax(f1)])


def test_scores(y, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
    }


def plot_learning_curve(model, path):
    history = model.evals_result()
    train, val = history["validation_0"]["auc"], history["validation_1"]["auc"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train, label="train")
    ax.plot(val, label="validation")
    ax.axvline(model.best_iteration, color="grey", linestyle="--", label="early stop")
    ax.set_xlabel("Boosting round (trees)")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Selected XGBoost: train vs validation ROC-AUC")
    ax.legend()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_fit_tuning(n_jobs=2):
    for d in (TABLES_DIR, FIGURES_DIR, ARTIFACTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test = get_classification_train_val_test(load_clean_data())
    X_train, X_val, X_test = (X.drop(columns=DROPPED) for X in (X_train, X_val, X_test))
    print(f"Rows  train {len(X_train)}  validation {len(X_val)}  test {len(X_test)}")
    print(f"Cancellation rate  train {y_train.mean():.3f}  validation {y_val.mean():.3f}  "
          f"test {y_test.mean():.3f}")
    print("\nFeatures used:")
    for group, cols in feature_summary().items():
        print(f"  {group}: {', '.join(cols)}")

    rows = reference_models(X_train, y_train, X_val, y_val, n_jobs)

    # Preprocessing is fitted on train only, then applied to validation and test.
    pipe = _build(None)
    prep = pipe[:-1].fit(X_train, y_train)
    A_train, A_val = prep.transform(X_train), prep.transform(X_val)
    print(f"\nModel inputs after encoding: {A_train.shape[1]} columns")

    search_rows, models = search_xgboost(A_train, y_train, A_val, y_val, n_jobs)
    best = pick(search_rows)
    search_rows[best]["model"] = "XGBoost selected"
    rows += search_rows

    table = pd.DataFrame(rows)
    table.to_csv(TABLES_DIR / "classifier_fit_tuning.csv", index=False)
    cols = ["model", "max_depth", "min_child_weight", "reg_lambda", "n_trees",
            "train_roc_auc", "val_roc_auc", "auc_gap", "val_f1", "verdict"]
    print("\nTrain vs validation (sorted by validation ROC-AUC)")
    print(table[cols].sort_values("val_roc_auc", ascending=False).round(4).to_string(index=False))

    model = models[best]
    pipe.steps[-1] = ("model", model)
    plot_learning_curve(model, FIGURES_DIR / "classifier_fit_learning_curve.png")

    threshold = best_threshold(y_val, model.predict_proba(A_val)[:, 1])
    test = test_scores(y_test, pipe.predict_proba(X_test)[:, 1], threshold)
    chosen = {k: search_rows[best][k] for k in ("max_depth", "min_child_weight", "reg_lambda",
                                                "n_trees")}
    print(f"\nSelected: {chosen} (gap limit {MAX_GAP})")
    print("Test scores: " + json.dumps({k: round(float(v), 4) for k, v in test.items()}))

    joblib.dump({"pipeline": pipe, "threshold": threshold},
                ARTIFACTS_DIR / "xgboost_fit_tuned.joblib")
    with open(TABLES_DIR / "classifier_fit_tuning_test.json", "w") as f:
        json.dump({"selected": {**chosen, **FIXED}, "validation": {
            k: search_rows[best][k] for k in ("train_roc_auc", "val_roc_auc", "auc_gap")},
            "test": test, "features": feature_summary()}, f, indent=2, default=float)
    return pipe, test


if __name__ == "__main__":
    run_fit_tuning()
