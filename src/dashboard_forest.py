"""Prepare matched Random Forest comparisons and fitted GUI models on H2."""

import argparse
from importlib import import_module
import json

import joblib
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import get_scorer
from sklearn.model_selection import KFold, RandomizedSearchCV
from threadpoolctl import threadpool_limits

from src.dashboard_results import CLASSIFICATION_METRICS, REGRESSION_METRICS, TABLES_DIR, save_atomic
from src.preprocessing import ROOT, get_regression_split, load_clean_data, make_regression_pipeline

REGRESSION_GRID = {
    "regressor__model__max_depth": [None, 15, 20, 25],
    "regressor__model__min_samples_split": [2, 5, 10, 20],
    "regressor__model__min_samples_leaf": [1, 2, 5],
    "regressor__model__max_features": ["sqrt", 0.8, 1.0],
}


def _comparison(model_id, name, task, split, baseline, grid, cv, selection, metrics, filenames, n_iter):
    train, test, y_train, y_test = split
    search = RandomizedSearchCV(
        clone(baseline), grid, n_iter=n_iter, cv=cv, scoring=selection,
        random_state=42, n_jobs=1, error_score="raise",
    )
    print(f"Training {name} with {n_iter} search candidates...", flush=True)
    baseline.fit(train, y_train)
    search.fit(train, y_train)
    tuned = search.best_estimator_

    def evaluate(model):
        return {
            label: direction * float(get_scorer(scorer)(model, test, y_test))
            for label, (scorer, direction) in metrics.items()
        }

    comparison = {
        "id": model_id,
        "name": name,
        "task": task,
        "evaluation": (
            f"Shared held-out test split ({len(test):,} bookings). "
            f"Tuning used {n_iter} training-only search candidates."
        ),
        "before_label": "Default hyperparameters",
        "after_label": f"Best configuration by {cv.get_n_splits()}-fold training cross-validation",
        "before": evaluate(baseline),
        "after": evaluate(tuned),
        "best_parameters": search.best_params_,
    }
    for model, filename in zip((baseline, tuned), filenames):
        save_atomic(ROOT / "artifacts" / filename, lambda output: joblib.dump(model, output, compress=3))
    return comparison



def prepare_forests(n_iter=3, jobs=4):
    classifier = import_module("src.Classification Models.Random Forest")
    data = load_clean_data()
    classifier_scores = {label: (name, 1) for name, label in CLASSIFICATION_METRICS.items()}
    classifier_baseline = classifier.make_baseline().set_params(model__n_jobs=jobs)
    regression_scores = {
        REGRESSION_METRICS["mae"]: ("neg_mean_absolute_error", -1),
        REGRESSION_METRICS["mse"]: ("neg_mean_squared_error", -1),
        REGRESSION_METRICS["rmse"]: ("neg_root_mean_squared_error", -1),
        REGRESSION_METRICS["r2"]: ("r2", 1),
    }
    regressor_baseline = make_regression_pipeline(
        RandomForestRegressor(random_state=42, n_jobs=jobs),
    )
    with threadpool_limits(limits=1):
        rows = [
            _comparison(
                "rf-classifier", "Random Forest Classifier", "Classification",
                classifier.get_classification_split(data), classifier_baseline,
                classifier.PARAM_DISTRIBUTIONS, classifier.cv_splitter(), "roc_auc",
                classifier_scores, ("dashboard_rf_classifier_before.joblib", "dashboard_rf_classifier_after.joblib"),
                n_iter,
            ),
            _comparison(
                "rf-regression", "Random Forest Regressor", "Regression",
                get_regression_split(data), regressor_baseline,
                REGRESSION_GRID, KFold(n_splits=3, shuffle=True, random_state=42), "r2",
                regression_scores, ("dashboard_rf_regression_before.joblib", "dashboard_rf_regression_after.joblib"),
                n_iter,
            ),
        ]
    path = TABLES_DIR / "dashboard_forest_comparisons.json"
    report = json.dumps(rows, indent=2, allow_nan=False) + "\n"
    save_atomic(path, lambda output: output.write(report.encode("utf-8")))
    print(f"Random Forest comparisons saved to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-iter", type=int, default=3, help="Tuning candidates for each forest")
    parser.add_argument("--jobs", type=int, default=4, help="Threads per forest")
    args = parser.parse_args()
    if args.n_iter < 2 or args.jobs < 1:
        parser.error("Use at least 2 tuning candidates and 1 thread.")
    prepare_forests(args.n_iter, args.jobs)


if __name__ == "__main__":
    main()
