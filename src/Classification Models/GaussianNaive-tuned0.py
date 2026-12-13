"""Tuned classification models for predicting booking cancellations.

Models:
  - Linear Discriminant Analysis (baseline step up from GaussianNB)
  - XGBoost (tuned)
  - Stacking: LDA predictions + original features -> XGBoost

Metrics: accuracy, precision, recall, F1, ROC-AUC, PR-AUC.
Also includes decision-threshold tuning on out-of-fold probabilities.
"""

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from src.preprocessing import (
    get_classification_split,
    load_clean_data,
    make_classification_pipeline,
)

METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _load():
    """Load the split and drop ADR / DepositType, matching the GaussianNB baseline."""
    X_train, X_test, y_train, y_test = get_classification_split(load_clean_data())
    X_train = X_train.drop(columns=["ADR", "DepositType"])
    X_test = X_test.drop(columns=["ADR", "DepositType"])
    return X_train, X_test, y_train, y_test


def _build(estimator):
    return make_classification_pipeline(
        estimator, include_adr=False, include_deposit_type=False
    )


def _final_step_name(model):
    """Name of the last step in the pipeline (the classifier)."""
    return model.steps[-1][0]


def _cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def _pos_weight(y_train):
    """Ratio of negatives to positives, used by XGBoost to handle imbalance."""
    y = np.asarray(y_train)
    return float((y == 0).sum() / max((y == 1).sum(), 1))


def _tune(model, param_dist, X_train, y_train, n_iter):
    search = RandomizedSearchCV(
        model,
        param_dist,
        n_iter=n_iter,
        cv=_cv(),
        scoring=list(METRICS),
        refit="average_precision",  # PR-AUC: threshold-free and good for imbalance
        n_jobs=None,
        random_state=42,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    i = search.best_index_
    scores = {m: float(search.cv_results_[f"mean_test_{m}"][i]) for m in METRICS}
    return search.best_estimator_, search.best_params_, scores


# --------------------------------------------------------------------------- #
# Threshold tuning and final evaluation
# --------------------------------------------------------------------------- #
def find_best_threshold(model, X_train, y_train):
    """Pick the probability cutoff that maximizes F1, using out-of-fold predictions."""
    proba = cross_val_predict(
        model, X_train, y_train, cv=_cv(), method="predict_proba", n_jobs=None
    )[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_train, proba)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[np.argmax(f1)])


def evaluate_on_test(model, X_test, y_test, threshold=0.5):
    """Run once on the held-out test split, for the final winning model only."""
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "average_precision": average_precision_score(y_test, proba),
    }


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def run_lda(n_iter=6):
    """LDA: linear model that accounts for feature correlations (unlike GaussianNB)."""
    X_train, _, y_train, _ = _load()
    model = _build(LinearDiscriminantAnalysis(solver="lsqr"))
    p = _final_step_name(model)

    # shrinkage regularizes the covariance estimate, important with many one-hot columns
    param_dist = {f"{p}__shrinkage": [None, "auto", 0.1, 0.3, 0.5, 0.7]}
    return _tune(model, param_dist, X_train, y_train, min(n_iter, 6))


def run_xgboost(n_iter=40):
    """XGBoost classifier with class-imbalance handling."""
    X_train, _, y_train, _ = _load()
    model = _build(
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            scale_pos_weight=_pos_weight(y_train),
            n_jobs=1,  # the search already parallelizes across folds
            random_state=42,
        )
    )
    p = _final_step_name(model)

    param_dist = {
        f"{p}__n_estimators": [300, 600, 1000],
        f"{p}__learning_rate": [0.02, 0.05, 0.1, 0.2],
        f"{p}__max_depth": [3, 4, 6, 8],
        f"{p}__min_child_weight": [1, 5, 10],
        f"{p}__subsample": [0.6, 0.8, 1.0],
        f"{p}__colsample_bytree": [0.6, 0.8, 1.0],
        f"{p}__reg_alpha": [0.0, 0.1, 1.0],
        f"{p}__reg_lambda": [1.0, 5.0, 10.0],
    }
    return _tune(model, param_dist, X_train, y_train, n_iter)


def run_stacking(n_iter=25):
    """LDA out-of-fold probabilities are added as a feature for XGBoost."""
    X_train, _, y_train, _ = _load()
    stack = StackingClassifier(
        estimators=[("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))],
        final_estimator=XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            scale_pos_weight=_pos_weight(y_train),
            n_jobs=1,
            random_state=42,
        ),
        stack_method="predict_proba",
        passthrough=True,  # XGBoost sees original features + LDA output
        cv=5,  # out-of-fold LDA predictions, so no label leakage
    )
    model = _build(stack)
    p = f"{_final_step_name(model)}__final_estimator"

    param_dist = {
        f"{p}__n_estimators": [300, 600],
        f"{p}__learning_rate": [0.05, 0.1, 0.2],
        f"{p}__max_depth": [3, 4, 6],
        f"{p}__subsample": [0.8, 1.0],
        f"{p}__colsample_bytree": [0.6, 0.8, 1.0],
    }
    return _tune(model, param_dist, X_train, y_train, n_iter)


# --------------------------------------------------------------------------- #
# Run everything
# --------------------------------------------------------------------------- #
def run_tuned(n_iter=None):
    """Compare candidates and evaluate the selected model on the holdout."""
    X_train, X_test, y_train, y_test = _load()

    runners = {
        "LDA": run_lda,
        "XGBoost": run_xgboost,
        "LDA + XGBoost stack": run_stacking,
    }

    results = {}
    for name, runner in runners.items():
        estimator, params, cv_scores = runner() if n_iter is None else runner(n_iter)
        results[name] = (estimator, cv_scores)
        print(f"\n{name}")
        print(f"  best params: {params}")
        print(f"  CV scores:   { {k: round(v, 4) for k, v in cv_scores.items()} }")

    # Pick the winner by CV PR-AUC, tune its threshold on training data only,
    # then evaluate on the test set exactly once.
    winner = max(results, key=lambda n: results[n][1]["average_precision"])
    best_model = results[winner][0]
    threshold = find_best_threshold(best_model, X_train, y_train)
    test_scores = evaluate_on_test(best_model, X_test, y_test, threshold)

    print(f"\nWinner (highest CV PR-AUC): {winner}")
    print(f"Test scores: { {k: round(float(v), 4) for k, v in test_scores.items()} }")

# REDEEM ENGMAHMOUD
if __name__ == "__main__":
    run_tuned()
