"""Prepare a bounded dashboard DBSCAN search and out-of-sample core assignments."""

import argparse
import json
from importlib import import_module

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from src.dashboard_results import save_atomic
from src.preprocessing import ROOT, get_clustering_data, load_clean_data, make_clustering_pipeline

RECIPE = "src.Clustering Models.DBSCAN"
SILHOUETTE_SAMPLE = 2_000
MIN_SAMPLES = (5, 15, 35, 50, 90, 175, 275, 450, 600)
KDIST_SAMPLE = 4_000


def _unique_rows(values):
    unique, inverse, counts = np.unique(values, axis=0, return_inverse=True, return_counts=True)
    return unique, inverse.ravel(), counts.astype(float)


class NearestCoreDBSCAN(BaseEstimator):
    """Fit weighted DBSCAN; assign future points to the closest fitted core within eps."""

    def __init__(self, eps=0.5, min_samples=5, metric="euclidean", jobs=4):
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.jobs = jobs

    def fit(self, X, y=None):
        recipe = import_module(RECIPE)
        unique, _, weights = _unique_rows(X)
        nn = NearestNeighbors(metric=self.metric, n_jobs=self.jobs).fit(unique)
        graph = nn.radius_neighbors_graph(radius=self.eps, mode="connectivity")
        context = recipe._graph_context(graph, weights)
        labels = recipe._dbscan_from_context(context, self.min_samples)
        is_core = context["count"] >= self.min_samples
        self.core_labels_ = labels[is_core]
        self.core_points_ = unique[is_core]
        self.nearest_core_ = None
        if len(self.core_points_):
            self.nearest_core_ = NearestNeighbors(
                n_neighbors=1, metric=self.metric, n_jobs=self.jobs
            ).fit(self.core_points_)
        return self

    def predict(self, X):
        check_is_fitted(self, "core_labels_")
        predictions = np.full(len(X), -1, dtype=int)
        if self.nearest_core_ is not None:
            distances, indices = self.nearest_core_.kneighbors(X)
            reachable = distances[:, 0] <= self.eps
            predictions[reachable] = self.core_labels_[indices[reachable, 0]]
        return predictions


def _search_cells(values, recipe, jobs):
    sampled = values[np.random.default_rng(recipe.SEED).choice(
        len(values), min(KDIST_SAMPLE, len(values)), replace=False
    )]
    elbows = {}
    for metric in recipe.METRICS:
        nn = NearestNeighbors(
            n_neighbors=max(MIN_SAMPLES), metric=metric, n_jobs=jobs
        ).fit(values)
        distances, _ = nn.kneighbors(sampled)
        for count in MIN_SAMPLES:
            # Includes a zero-distance self neighbor, matching the team's k-distance rule.
            elbows[(metric, count)] = recipe._elbow(distances[:, count - 1])
    return {
        (metric, float(eps)): MIN_SAMPLES
        for metric, grid in recipe.dbscan_eps_grid(elbows, n=12).items()
        for eps in grid
    }


def _run_cells(prep, cells, recipe, jobs):
    rows = []
    nns = {}
    for index, ((metric, eps), counts) in enumerate(cells.items(), 1):
        if metric not in nns:
            nns[metric] = NearestNeighbors(metric=metric, n_jobs=jobs).fit(prep["Zu"])
        nn = nns[metric]
        if recipe._avg_neighbors(nn, prep["Zu"], eps) > recipe.MAX_AVG_NEIGHBORS:
            continue
        context = recipe._graph_context(
            nn.radius_neighbors_graph(radius=eps, mode="connectivity"), prep["w"]
        )
        for count in counts:
            labels = recipe._dbscan_from_context(context, count)
            scores = recipe._evaluate(prep, labels, metric)
            rows.append({"Metric": metric, "eps": eps, "min_samples": count, **scores})
        print(f"DBSCAN search cell {index}/{len(cells)} · {metric}, eps={eps:.4g}", flush=True)
        del context
    return pd.DataFrame(rows)


def _tune(values, recipe, jobs):
    unique, inverse, weights = _unique_rows(values)
    indices = np.random.default_rng(recipe.SEED).choice(
        len(values), min(SILHOUETTE_SAMPLE, len(values)), replace=False
    )
    prep = {"Z": values, "Zu": unique, "w": weights, "inverse": inverse, "sil_idx": indices}
    result = _run_cells(prep, _search_cells(values, recipe, jobs), recipe, jobs)
    refinement = recipe.dbscan_refine_cells(result, list(MIN_SAMPLES), top=3, n_eps=5, span=0.2)
    if refinement:
        result = pd.concat([result, _run_cells(prep, refinement, recipe, jobs)], ignore_index=True)
    selected = recipe.dbscan_select(result)
    if selected is None:
        raise RuntimeError("DBSCAN dashboard search did not find a configuration satisfying the team validity rules.")
    return selected.iloc[0], len(result.drop_duplicates(["Metric", "eps", "min_samples"]))


def _holdout_metrics(pipeline, holdout, seed):
    values = pipeline[:-1].transform(holdout)
    labels = pipeline.named_steps["model"].predict(values)
    assigned = labels >= 0
    cluster_ids, counts = np.unique(labels[assigned], return_counts=True)
    result = {
        "Noise share": float((~assigned).mean()),
        "Number of clusters": int(len(cluster_ids)),
        "Largest cluster share": float(counts.max() / counts.sum()) if len(counts) else 0.0,
    }
    assigned_indices = np.flatnonzero(assigned)
    sampled = np.random.default_rng(seed).choice(
        assigned_indices, size=min(SILHOUETTE_SAMPLE, len(assigned_indices)), replace=False
    )
    unique_sample = np.unique(labels[sampled])
    if 1 < len(unique_sample) < len(sampled):
        result["Silhouette"] = float(silhouette_score(values[sampled], labels[sampled]))
        result["Davies–Bouldin"] = float(davies_bouldin_score(values[sampled], labels[sampled]))
    return result


def prepare_dbscan(jobs=4):
    recipe = import_module(RECIPE)
    bookings = get_clustering_data(load_clean_data(), cap_adr=False)
    bookings = bookings.loc[bookings["ADR"] > -1]
    train, holdout = train_test_split(bookings, test_size=0.2, random_state=recipe.SEED)
    with threadpool_limits(limits=1):
        features = make_clustering_pipeline(NearestCoreDBSCAN(), cap_adr=True)[:-1]
        values = features.fit_transform(train)
        selected, candidate_count = _tune(values, recipe, jobs)
        params = {
            "eps": float(selected["eps"]),
            "min_samples": int(selected["min_samples"]),
            "metric": selected["Metric"],
        }
        baseline = make_clustering_pipeline(NearestCoreDBSCAN(jobs=jobs), cap_adr=True).fit(train)
        tuned = make_clustering_pipeline(
            NearestCoreDBSCAN(**params, jobs=jobs), cap_adr=True
        ).fit(train)
        before = _holdout_metrics(baseline, holdout, recipe.SEED)
        after = _holdout_metrics(tuned, holdout, recipe.SEED)

    report = {
        "id": "dbscan",
        "name": "DBSCAN",
        "task": "Clustering",
        "evaluation": (
            f"H2 holdout · {len(holdout):,} bookings, assigned to nearest fitted core within eps. "
            "Silhouette and Davies–Bouldin use Euclidean geometry on up to 2,000 non-noise "
            "bookings per variant. Noise share uses all bookings; largest cluster share is among assigned bookings."
        ),
        "before_label": "eps=0.5 · min_samples=5 · euclidean",
        "after_label": f"eps={params['eps']:.4f} · min_samples={params['min_samples']} · {params['metric']}",
        "search_configurations": candidate_count,
        "selection_metric": "Maximum training silhouette among valid bounded-grid candidates",
        "before": before,
        "after": after,
        "tuned_parameters": params,
    }
    for variant, pipeline in (("before", baseline), ("after", tuned)):
        save_atomic(
            ROOT / "artifacts" / f"dashboard_dbscan_{variant}.joblib",
            lambda file: joblib.dump(pipeline, file),
        )
    payload = json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False).encode("utf8")
    save_atomic(ROOT / "outputs" / "tables" / "dashboard_roster_dbscan.json",
                lambda file: file.write(payload + b"\n"))
    print(f"Saved tuned DBSCAN {params}: {before} → {after}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4, help="Number of neighbor-search workers.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use at least one worker.")
    prepare_dbscan(args.jobs)


if __name__ == "__main__":
    # Pickled estimators must import by their stable module name, including CLI-generated artifacts.
    from src.dashboard_dbscan import main
    main()
