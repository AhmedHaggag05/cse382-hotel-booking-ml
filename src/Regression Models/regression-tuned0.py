"""Tuned regression models for average daily rate (ADR).

Models:
  - KNN on PCA-reduced features
  - HistGradientBoosting (boosting)
  - HistGradientBoosting on PCA-reduced features (experiment)

Metrics: MAE, MSE, RMSE, MASE, R2, plus tolerance "accuracy"
(share of predictions within an absolute or percentage margin).
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    make_scorer,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from src.preprocessing import get_regression_split, load_clean_data, make_regression_pipeline


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def make_metrics(y_train, tol_abs=10.0, tol_pct=0.10):
    """Return {name: (scorer, sign)}; sign converts sklearn's score to the real value.

    MASE here is MAE divided by the MAE of a naive "always predict the train
    median" model. MASE < 1 means the model beats that naive baseline.
    The scale is computed from y_train only, so there is no leakage.
    """
    y_train = np.asarray(y_train, dtype=float)
    scale = float(np.mean(np.abs(y_train - np.median(y_train))))

    def mase(y_true, y_pred):
        return mean_absolute_error(y_true, y_pred) / scale

    def rmse(y_true, y_pred):
        return mean_squared_error(y_true, y_pred) ** 0.5

    def within_abs(y_true, y_pred):
        return float(np.mean(np.abs(np.asarray(y_true) - y_pred) <= tol_abs))

    def within_pct(y_true, y_pred):
        y_true = np.asarray(y_true)
        return float(np.mean(np.abs(y_true - y_pred) <= tol_pct * np.abs(y_true)))

    return {
        "mae": (make_scorer(mean_absolute_error, greater_is_better=False), -1),
        "mse": (make_scorer(mean_squared_error, greater_is_better=False), -1),
        "rmse": (make_scorer(rmse, greater_is_better=False), -1),
        "mase": (make_scorer(mase, greater_is_better=False), -1),
        "r2": (make_scorer(r2_score), 1),
        f"acc_within_{tol_abs:g}": (make_scorer(within_abs), 1),
        f"acc_within_{int(tol_pct * 100)}pct": (make_scorer(within_pct), 1),
    }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _final_step_name(model):
    """Name of the last step inside the TransformedTargetRegressor's pipeline."""
    return model.regressor.steps[-1][0]


def _tune(model, param_dist, X_train, y_train, n_iter):
    metrics = make_metrics(y_train)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        model,
        param_dist,
        n_iter=n_iter,
        cv=cv,
        scoring={name: scorer for name, (scorer, _) in metrics.items()},
        refit="mae",  # choose best config by MAE, robust to ADR outliers
        n_jobs=None,
        random_state=42,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    i = search.best_index_
    scores = {
        name: float(search.cv_results_[f"mean_test_{name}"][i]) * sign
        for name, (_, sign) in metrics.items()
    }
    return search.best_estimator_, search.best_params_, scores


def evaluate_on_test(estimator, X_test, y_test, y_train):
    """Run once on the held-out test split, for the final winning model only."""
    metrics = make_metrics(y_train)
    return {
        name: float(scorer(estimator, X_test, y_test)) * sign
        for name, (scorer, sign) in metrics.items()
    }


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def run_knn_pca_tuned(n_iter=20):
    """KNN on PCA-reduced features: less noise, fewer dimensions."""
    X_train, _, y_train, _ = get_regression_split(load_clean_data())

    estimator = Pipeline(
        [
            ("pca", PCA(n_components=0.95, svd_solver="full", random_state=42)),
            ("knn", KNeighborsRegressor(algorithm="auto")),
        ]
    )
    model = make_regression_pipeline(estimator)
    p = f"regressor__{_final_step_name(model)}"

    param_dist = {
        f"{p}__pca__n_components": [0.80, 0.90, 0.95, 0.99],
        f"{p}__knn__n_neighbors": [5, 10, 20, 40, 80],
        f"{p}__knn__weights": ["uniform", "distance"],
        f"{p}__knn__p": [1, 2],
    }
    return _tune(model, param_dist, X_train, y_train, n_iter)


def run_hist_gradient_boosting(n_iter=30):
    """Histogram-based gradient boosting: strong nonlinear model."""
    X_train, _, y_train, _ = get_regression_split(load_clean_data())

    model = make_regression_pipeline(
        HistGradientBoostingRegressor(
            loss="absolute_error",  # robust to ADR outliers; try "squared_error" too
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=42,
        )
    )
    p = f"regressor__{_final_step_name(model)}"

    param_dist = {
        f"{p}__learning_rate": [0.02, 0.05, 0.1, 0.2],
        f"{p}__max_iter": [300, 600, 1000],
        f"{p}__max_depth": [None, 4, 6, 8],
        f"{p}__max_leaf_nodes": [15, 31, 63],
        f"{p}__min_samples_leaf": [10, 20, 50],
        f"{p}__l2_regularization": [0.0, 0.1, 1.0, 10.0],
    }
    return _tune(model, param_dist, X_train, y_train, n_iter)


def run_pca_boosting(n_iter=30):
    """Boosting on PCA-reduced features (experiment; often not better than plain boosting)."""
    X_train, _, y_train, _ = get_regression_split(load_clean_data())

    estimator = Pipeline(
        [
            ("pca", PCA(n_components=0.95, svd_solver="full", random_state=42)),
            (
                "gb",
                HistGradientBoostingRegressor(
                    loss="absolute_error",
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=20,
                    random_state=42,
                ),
            ),
        ]
    )
    model = make_regression_pipeline(estimator)
    p = f"regressor__{_final_step_name(model)}"

    param_dist = {
        f"{p}__pca__n_components": [0.90, 0.95, 0.99],
        f"{p}__gb__learning_rate": [0.02, 0.05, 0.1, 0.2],
        f"{p}__gb__max_iter": [300, 600, 1000],
        f"{p}__gb__max_depth": [None, 4, 6, 8],
        f"{p}__gb__min_samples_leaf": [10, 20, 50],
        f"{p}__gb__l2_regularization": [0.0, 0.1, 1.0, 10.0],
    }
    return _tune(model, param_dist, X_train, y_train, n_iter)


# --------------------------------------------------------------------------- #
# Run everything
# --------------------------------------------------------------------------- #
def run_tuned(n_iter=None):
    """Compare candidates and evaluate the selected model on the holdout."""
    X_train, X_test, y_train, y_test = get_regression_split(load_clean_data())

    runners = {
        "KNN + PCA": run_knn_pca_tuned,
        "HistGB": run_hist_gradient_boosting,
        "PCA + HistGB": run_pca_boosting,
    }

    results = {}
    for name, runner in runners.items():
        estimator, params, cv_scores = runner() if n_iter is None else runner(n_iter)
        results[name] = (estimator, cv_scores)
        print(f"\n{name}")
        print(f"  best params: {params}")
        print(f"  CV scores:   { {k: round(v, 4) for k, v in cv_scores.items()} }")

    # Pick the winner by CV MAE, then evaluate on the test set exactly once.
    winner = min(results, key=lambda n: results[n][1]["mae"])
    test_scores = evaluate_on_test(results[winner][0], X_test, y_test, y_train)
    print(f"\nWinner (lowest CV MAE): {winner}")
    print(f"Test scores: { {k: round(v, 4) for k, v in test_scores.items()} }")


if __name__ == "__main__":
    run_tuned()
