"""Generate the dashboard's matched K-Means comparison and fitted pipelines."""

import argparse
import json
from importlib import import_module

import joblib
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.cluster import KMeans
from sklearn.model_selection import ParameterGrid, train_test_split
from threadpoolctl import threadpool_limits

from src.dashboard_results import save_atomic
from src.preprocessing import ROOT, get_clustering_data, load_clean_data, make_clustering_pipeline

SILHOUETTE_SAMPLE = 2_000


def _candidate(train, validation, params):
    recipe = import_module("src.Clustering Models.KMeans")
    model = KMeans(random_state=recipe.RANDOM_STATE, **params).fit(train)
    scores = recipe.evaluate_clustering(
        validation, model.predict(validation), silhouette_sample=SILHOUETTE_SAMPLE
    )
    return {**params, **scores}


def _metrics(recipe, pipeline, holdout):
    transformed = pipeline[:-1].transform(holdout)
    scores = recipe.evaluate_clustering(
        transformed, pipeline.named_steps["model"].predict(transformed),
        silhouette_sample=SILHOUETTE_SAMPLE,
    )
    return {
        "Silhouette": float(scores["silhouette"]),
        "Davies–Bouldin": float(scores["davies_bouldin"]),
        "Calinski–Harabasz": float(scores["calinski_harabasz"]),
        "Smallest cluster share": float(scores["min_cluster_pct"]) / 100,
    }


def prepare_kmeans(*, jobs=4):
    recipe = import_module("src.Clustering Models.KMeans")
    seed = recipe.RANDOM_STATE
    bookings = get_clustering_data(load_clean_data(), cap_adr=False)
    train, holdout = train_test_split(bookings, test_size=0.2, random_state=seed)
    development, validation = train_test_split(train, test_size=0.25, random_state=seed)
    grid = ParameterGrid(recipe.PARAM_GRID)

    print(f"Comparing {len(grid)} K-Means configurations on the development split.", flush=True)
    with threadpool_limits(limits=1):
        features = make_clustering_pipeline(KMeans(), cap_adr=True)[:-1]
        development_values = features.fit_transform(development)
        validation_values = features.transform(validation)
        with parallel_config(backend="loky", inner_max_num_threads=1):
            results = Parallel(n_jobs=jobs, verbose=5)(
                delayed(_candidate)(development_values, validation_values, params)
                for params in grid
            )
        _, params = recipe.select_best(pd.DataFrame(results))
        baseline = make_clustering_pipeline(
            KMeans(n_clusters=recipe.BASELINE_K, random_state=seed), cap_adr=True
        ).fit(train)
        tuned = make_clustering_pipeline(KMeans(random_state=seed, **params), cap_adr=True).fit(train)
        report = {
            "id": "kmeans",
            "name": "K-Means",
            "task": "Clustering",
            "evaluation": (
                f"H2 holdout · {len(holdout):,} bookings. "
                f"Silhouette uses a fixed {SILHOUETTE_SAMPLE:,}-booking sample."
            ),
            "before_label": f"{recipe.BASELINE_K} clusters · scikit-learn defaults",
            "after_label": f"{params['n_clusters']} clusters · {params['init']} · {params['n_init']} initializations",
            "search_configurations": len(grid),
            "selection_metric": "Mean validation rank across three clustering metrics",
            "before": _metrics(recipe, baseline, holdout),
            "after": _metrics(recipe, tuned, holdout),
        }

    for variant, pipeline in (("before", baseline), ("after", tuned)):
        path = ROOT / "artifacts" / f"dashboard_kmeans_{variant}.joblib"
        save_atomic(path, lambda file: joblib.dump(pipeline, file))
    report_path = ROOT / "outputs" / "tables" / "dashboard_roster_kmeans.json"
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")
    save_atomic(report_path, lambda file: file.write(payload + b"\n"))
    print(f"Saved K-Means comparison: {report['before']} → {report['after']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4, help="Number of search workers (default 4).")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use at least one search worker.")
    prepare_kmeans(jobs=args.jobs)
