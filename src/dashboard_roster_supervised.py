"""Export comparable Gaussian Naive Bayes and KNN dashboard model pairs."""

import argparse
from importlib import import_module
import json

import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from threadpoolctl import threadpool_limits

from src.dashboard_results import CLASSIFICATION_METRICS, REGRESSION_METRICS, TABLES_DIR, save_atomic
from src.preprocessing import ROOT, get_regression_split, load_clean_data


CLASSIFICATION_MODULE = "src.Classification Models.GaussianNaive-tuned0"
KNN_BASELINE_MODULE = "src.Regression Models.K-nearest-neighbors"
KNN_TUNED_MODULE = "src.Regression Models.K-nearest-neighbours-tuned"
SMOOTHING_VALUES = (1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 0.1, 1.0)


def _export(model_id, before, after, report):
    artifacts = ROOT / "artifacts"
    for stage, estimator in (("before", before), ("after", after)):
        path = artifacts / f"dashboard_{model_id}_{stage}.joblib"
        save_atomic(path, lambda file: joblib.dump(estimator, file))
    payload = json.dumps({"id": model_id, **report}, indent=2, allow_nan=False) + "\n"
    save_atomic(TABLES_DIR / f"dashboard_roster_{model_id}.json", lambda file: file.write(payload.encode()))


def train_gaussian_nb():
    # Reuse the team's shared split and feature exclusions for both classifiers.
    module = import_module(CLASSIFICATION_MODULE)
    train, test, y_train, y_test = module._load()
    baseline = module._build(GaussianNB())
    validator = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(
        baseline, {"model__var_smoothing": SMOOTHING_VALUES}, cv=validator,
        scoring="f1", error_score="raise",
    )
    search.fit(train, y_train)
    baseline.fit(train, y_train)
    smoothing = search.best_params_["model__var_smoothing"]

    def score(model):
        results = module.evaluate_on_test(model, test, y_test)
        return {label: float(results[key]) for key, label in CLASSIFICATION_METRICS.items()}

    baseline_artifact = {"estimator": baseline, "threshold": 0.5}
    tuned_artifact = {"estimator": search.best_estimator_, "threshold": 0.5}
    _export("gaussian-nb", baseline_artifact, tuned_artifact, {
        "name": "Gaussian Naive Bayes",
        "task": "Classification",
        "evaluation": f"H2 holdout · {len(y_test):,} bookings · decision threshold 0.50",
        "before": score(baseline),
        "after": score(search.best_estimator_),
        "before_label": "Default variance smoothing",
        "after_label": f"Variance smoothing {smoothing:g}, selected by 5-fold cross-validation",
        "search_configurations": len(SMOOTHING_VALUES),
        "selection_metric": "F1",
    })


def _regression_scores(model, inputs, target):
    predictions = model.predict(inputs)
    mse = mean_squared_error(target, predictions)
    values = {
        "mae": mean_absolute_error(target, predictions),
        "mse": mse,
        "rmse": mse ** 0.5,
        "r2": r2_score(target, predictions),
    }
    return {REGRESSION_METRICS[key]: float(value) for key, value in values.items()}


def train_knn(n_iter):
    baseline, _ = import_module(KNN_BASELINE_MODULE).run_knn_baseline()
    tuned, params, _ = import_module(KNN_TUNED_MODULE).run_knn_pca_tuned(n_iter)
    _, test, _, y_test = get_regression_split(load_clean_data())
    tuned_steps = tuned.regressor_.named_steps["model"].named_steps
    neighbors = tuned_steps["knn"]
    _export("knn", baseline, tuned, {
        "name": "K-Nearest Neighbors",
        "task": "Regression",
        "evaluation": f"H2 holdout · {len(y_test):,} bookings · errors in ADR units",
        "before": _regression_scores(baseline, test, y_test),
        "after": _regression_scores(tuned, test, y_test),
        "before_label": "Original features · 5 neighbors · uniform weights",
        "after_label": f"PCA · {neighbors.n_neighbors} neighbors · {neighbors.weights} weights · 5-fold CV",
        "search_configurations": min(n_iter, 80),
        "selection_metric": "MAE",
        "selected_parameters": params,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("gaussian-nb", "knn"), action="append")
    parser.add_argument("--n-iter", type=int, default=2, help="KNN search candidates")
    args = parser.parse_args()
    if args.n_iter < 1:
        parser.error("--n-iter must be positive")
    chosen = args.model or ("gaussian-nb", "knn")
    with threadpool_limits(limits=1):
        if "gaussian-nb" in chosen:
            print("Training Gaussian Naive Bayes...", flush=True)
            train_gaussian_nb()
        if "knn" in chosen:
            print("Training K-Nearest Neighbors...", flush=True)
            train_knn(args.n_iter)


if __name__ == "__main__":
    main()
