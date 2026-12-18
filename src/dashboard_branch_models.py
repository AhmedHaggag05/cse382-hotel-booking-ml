"""Export the merged team's Decision Tree and linear-family dashboard results."""

import argparse
import json
from importlib import import_module

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.model_selection import GridSearchCV, ParameterGrid, RandomizedSearchCV
from sklearn.neighbors import LocalOutlierFactor
from threadpoolctl import threadpool_limits

from src.dashboard_results import CLASSIFICATION_METRICS, TABLES_DIR, save_atomic
from src.preprocessing import ROOT, get_classification_split, get_regression_split, load_clean_data


def _publish(comparison, baseline, tuned):
    model_id = comparison["id"]
    for variant, model in (("before", baseline), ("after", tuned)):
        artifact = ROOT / "artifacts" / f"dashboard_{model_id}_{variant}.joblib"
        save_atomic(artifact, lambda output: joblib.dump(model, output))
    report = json.dumps(comparison, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path = TABLES_DIR / f"dashboard_roster_{model_id}.json"
    save_atomic(path, lambda output: output.write(report.encode("utf-8")))
    print(f"Saved {comparison['name']} comparison: {path}", flush=True)
    return comparison


def _decision_tree(data, n_iter, jobs):
    tree = import_module("src.Classification Models.Decision Tree")
    train, test, y_train, y_test = get_classification_split(data)
    baseline = tree.build_pipeline(tree.new_tree())
    search = RandomizedSearchCV(
        clone(baseline), tree.PARAM_DIST, n_iter=60 if n_iter is None else n_iter,
        cv=tree._cv(), scoring=tree.SCORING, refit="roc_auc",
        random_state=tree.SEED, n_jobs=jobs, error_score="raise",
    )
    baseline.fit(train, y_train)
    search.fit(train, y_train)

    def evaluate(model):
        metrics = tree.evaluate_on_test(model, test, y_test)
        return {
            label: float(metrics["Test_PR_AUC" if metric == "average_precision"
                                 else f"Test_{metric.upper()}"])
            for metric, label in CLASSIFICATION_METRICS.items()
        }

    comparison = {
        "id": "decision-tree",
        "name": "Decision Tree",
        "task": "Classification",
        "evaluation": f"Shared H2 holdout · {len(test):,} bookings",
        "before_label": "Decision tree with default settings",
        "after_label": f"Decision tree selected by stratified {tree.CV_FOLDS}-fold cross-validation",
        "selection_metric": "ROC AUC",
        "search_configurations": len(search.cv_results_["params"]),
        "best_parameters": search.best_params_,
        "before": evaluate(baseline),
        "after": evaluate(search.best_estimator_),
    }
    return _publish(comparison, baseline, search.best_estimator_)


def _linear_regression(data, n_iter, jobs):
    linear = import_module("src.Regression Models.Linear Regression")
    train, test, y_train, y_test = get_regression_split(data)
    # Preserve the team's training-only 1% Local Outlier Factor filter.
    normalized = linear._lof_matrix(train, y_train)
    # Ensure a nonidentical neighbor when identical feature vectors fill the
    # nominal 50-neighbor window, avoiding zero-distance LOF neighborhoods.
    _, multiplicity = np.unique(normalized, axis=0, return_counts=True)
    neighbors = max(50, int(multiplicity.max()))
    outlier_filter = LocalOutlierFactor(n_neighbors=neighbors, contamination=0.01, n_jobs=jobs)
    keep = outlier_filter.fit_predict(normalized) == 1
    train, y_train = train.loc[keep], y_train.loc[keep]

    baseline = linear.make_regression_pipeline(LinearRegression())
    # The full source grid includes weak regularization, which can require
    # more than 5,000 coordinate-descent steps to reach the default tolerance.
    # Dense preprocessed features permit a Gram matrix to accelerate convergence.
    estimator = linear.make_regression_pipeline(
        ElasticNet(max_iter=50_000, precompute=True, random_state=linear.SEED)
    )
    settings = {
        "cv": linear._cv(), "scoring": linear.SCORING, "refit": "rmse",
        "n_jobs": jobs, "error_score": "raise",
    }
    if n_iter is None or n_iter >= len(ParameterGrid(linear.PARAM_GRID)):
        search = GridSearchCV(estimator, linear.PARAM_GRID, **settings)
    else:
        search = RandomizedSearchCV(
            estimator, linear.PARAM_GRID, n_iter=n_iter, random_state=linear.SEED,
            **settings,
        )
    baseline.fit(train, y_train)
    search.fit(train, y_train)

    def evaluate(model):
        metrics = linear.regression_metrics(y_test, model.predict(test))
        return {"R²" if key == "R2" else key: float(value) for key, value in metrics.items()}

    comparison = {
        "id": "linear-regression",
        "name": "Linear Regression / ElasticNet",
        "task": "Regression",
        "evaluation": f"Shared H2 holdout · {len(test):,} bookings. Both fits use the same outlier-filtered training rows.",
        "before_label": "Ordinary least squares",
        "after_label": f"ElasticNet selected by {linear.CV_FOLDS}-fold cross-validation",
        "selection_metric": "RMSE",
        "lof_neighbors": neighbors,
        "search_configurations": len(search.cv_results_["params"]),
        "best_parameters": search.best_params_,
        "before": evaluate(baseline),
        "after": evaluate(search.best_estimator_),
    }
    return _publish(comparison, baseline, search.best_estimator_)


TRAINERS = {"decision-tree": _decision_tree, "linear-regression": _linear_regression}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", choices=TRAINERS, help="Train only the selected pair.")
    parser.add_argument("--n-iter", type=int, help="Limit search configurations per model (defaults to 60 tree draws and the 30-candidate ElasticNet grid).")
    parser.add_argument("--jobs", type=int, default=2, help="Parallel workers for the search.")
    args = parser.parse_args()
    if (args.n_iter is not None and args.n_iter < 2) or args.jobs < 1:
        parser.error("Use at least 2 search configurations and 1 worker.")
    data = load_clean_data()
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1), threadpool_limits(limits=1):
        for model_id in args.model or TRAINERS:
            print(f"Training {model_id} on H2...", flush=True)
            TRAINERS[model_id](data, args.n_iter, args.jobs)


if __name__ == "__main__":
    main()
