"""Fit and evaluate Gaussian mixtures for historical H2 booking segments."""

import json
import warnings
from itertools import product

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import davies_bouldin_score, pairwise_distances, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from src.preprocessing import (
    ROOT,
    engineer_features,
    get_clustering_data,
    load_clean_data,
    make_clustering_pipeline,
)

from matplotlib import pyplot as plt


RANDOM_SEED = 42
HOLDOUT_FRACTION = 0.2
VALIDATION_FRACTION = 0.25
COMPONENT_COUNTS = tuple(range(2, 11))
COVARIANCE_TYPES = ("diag", "tied", "spherical", "full")
COVARIANCE_REGULARIZATIONS = (1e-3, 1e-4, 1e-2, 1e-1)
BASELINE = (3, "diag", 1e-3)
MIN_VALIDATION_CLUSTER_SHARE = 0.01
SILHOUETTE_SAMPLE_SIZE = 2_000
PLOT_SAMPLE_SIZE = 3_500
GMM_INITIALIZATIONS = 2
GMM_MAX_ITERATIONS = 200


def _make_mixture(n_components, covariance_type, reg_covar=BASELINE[2]):
    return GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        reg_covar=reg_covar,
        n_init=GMM_INITIALIZATIONS,
        max_iter=GMM_MAX_ITERATIONS,
        random_state=RANDOM_SEED,
    )


def _silhouette_indices(size):
    return np.random.default_rng(RANDOM_SEED).choice(
        size, min(size, SILHOUETTE_SAMPLE_SIZE), replace=False,
    )


def _cluster_metrics(model, features, labels, validation_sample=None):
    sample = _silhouette_indices(len(labels)) if validation_sample is None else validation_sample[0]
    sample_size = len(sample)
    counts = np.bincount(labels, minlength=model.n_components)
    sample_labels = labels[sample]
    silhouette = None
    if 1 < len(np.unique(sample_labels)) < sample_size:
        if validation_sample is None:
            silhouette = float(silhouette_score(features[sample], sample_labels))
        else:
            silhouette = float(silhouette_score(validation_sample[1], sample_labels, metric="precomputed"))
    davies_bouldin = None
    if 1 < np.count_nonzero(counts) < len(features):
        davies_bouldin = float(davies_bouldin_score(features, labels))
    return {
        "silhouette": silhouette,
        "silhouette_rows": sample_size,
        "davies_bouldin": davies_bouldin,
        "mean_log_likelihood": float(model.score(features)),
        "min_cluster_share": float(counts.min() / len(features)),
        "cluster_counts": counts.tolist(),
    }


def _score_candidate(params, development, validation, validation_sample):
    n_components, covariance_type, reg_covar = params
    row = {
        "n_components": n_components,
        "covariance_type": covariance_type,
        "reg_covar": reg_covar,
        "baseline": params == BASELINE,
    }
    mixture = _make_mixture(*params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        try:
            mixture.fit(development)
        except (np.linalg.LinAlgError, ValueError) as exc:
            covariance_failure = isinstance(exc, np.linalg.LinAlgError) or (
                "ill-defined empirical covariance" in str(exc)
            )
            if not covariance_failure:
                raise
            return {**row, "converged": False, "fit_error": str(exc)}
    labels = mixture.predict(validation)
    metrics = _cluster_metrics(mixture, validation, labels, validation_sample)
    return {
        **row,
        "converged": bool(mixture.converged_),
        "iterations": int(mixture.n_iter_),
        **{f"validation_{metric}": value for metric, value in metrics.items()
           if metric != "cluster_counts"},
    }


def _select_mixture(train, *, jobs):
    development, validation = train_test_split(
        train, test_size=VALIDATION_FRACTION, random_state=RANDOM_SEED
    )
    feature_steps = make_clustering_pipeline(_make_mixture(*BASELINE), cap_adr=True)[:-1]
    development_features = feature_steps.fit_transform(development)
    validation_features = feature_steps.transform(validation)
    sample = _silhouette_indices(len(validation))
    sampled_features = validation_features[sample]
    distances = pairwise_distances(sampled_features)
    validation_sample = (sample, distances)

    configurations = product(COMPONENT_COUNTS, COVARIANCE_TYPES, COVARIANCE_REGULARIZATIONS)
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        rows = joblib.Parallel(n_jobs=jobs, verbose=5)(
            joblib.delayed(_score_candidate)(
                params, development_features, validation_features, validation_sample,
            )
            for params in configurations
        )

    eligible = [
        row for row in rows
        if row["converged"] and row["validation_silhouette"] is not None
        and row["validation_min_cluster_share"] >= MIN_VALIDATION_CLUSTER_SHARE
    ]
    if not eligible:
        raise RuntimeError("No GMM configuration converged with usable validation clusters.")
    selected = max(eligible, key=lambda row: row["validation_silhouette"])
    for row in rows:
        row["selected"] = row is selected
    return rows, selected, len(development), len(validation)


def _most_common(series):
    modes = series.mode()
    return modes.iloc[0] if not modes.empty else None


def _cluster_profiles(holdout, labels, confidence):
    profiles = engineer_features(holdout).assign(cluster=labels, posterior_confidence=confidence)
    return profiles.groupby("cluster").agg(
        bookings=("cluster", "size"),
        median_adr=("ADR", "median"),
        median_lead_time=("LeadTime", "median"),
        median_nights=("TotalNights", "median"),
        median_guests=("TotalGuests", "median"),
        mean_posterior_confidence=("posterior_confidence", "mean"),
        most_common_market_segment=("MarketSegment", _most_common),
        most_common_customer_type=("CustomerType", _most_common),
    )


def _plot_clusters(train_features, holdout_features, labels, path):
    pca = PCA(n_components=2, svd_solver="full").fit(train_features)
    sample_size = min(len(labels), PLOT_SAMPLE_SIZE)
    sample = np.random.default_rng(RANDOM_SEED).choice(len(labels), sample_size, replace=False)
    points = pca.transform(holdout_features[sample])
    plot_labels = labels[sample]
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    for cluster in np.unique(plot_labels):
        group = points[plot_labels == cluster]
        ax.scatter(group[:, 0], group[:, 1], s=16, alpha=0.55, label=f"Cluster {cluster}")
    ax.set(
        title="Historical booking segments on held-out H2 bookings",
        xlabel=f"PC 1 ({pca.explained_variance_ratio_[0]:.1%} of variance)",
        ylabel=f"PC 2 ({pca.explained_variance_ratio_[1]:.1%} of variance)",
    )
    ax.legend(title="GMM assignment")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return pca.explained_variance_ratio_.tolist()


def run_gmm_baseline():
    bookings = get_clustering_data(load_clean_data())
    training, _ = train_test_split(bookings, test_size=HOLDOUT_FRACTION, random_state=RANDOM_SEED)
    development, validation = train_test_split(training, test_size=VALIDATION_FRACTION, random_state=RANDOM_SEED)
    model = make_clustering_pipeline(_make_mixture(*BASELINE))
    model.fit(development)
    validation_features = model[:-1].transform(validation)
    labels = model.named_steps["model"].predict(validation_features)
    sample = np.random.default_rng(RANDOM_SEED).choice(
        len(labels), min(SILHOUETTE_SAMPLE_SIZE, len(labels)), replace=False
    )
    scores = {
        "silhouette": float(silhouette_score(validation_features[sample], labels[sample])),
        "davies_bouldin": float(davies_bouldin_score(validation_features, labels)),
    }
    return model.fit(training), scores


@threadpool_limits.wrap(limits=1)
def train_gmm_clustering(*, jobs=4):
    """Tune on training bookings, then evaluate and save the selected model."""
    bookings = get_clustering_data(load_clean_data(), cap_adr=False)
    train, holdout = train_test_split(
        bookings, test_size=HOLDOUT_FRACTION, random_state=RANDOM_SEED
    )
    search_size = len(COMPONENT_COUNTS) * len(COVARIANCE_TYPES) * len(COVARIANCE_REGULARIZATIONS)
    print(f"Comparing {search_size} Gaussian mixture configurations on training data...", flush=True)
    comparison, selected, development_rows, validation_rows = _select_mixture(train, jobs=jobs)
    pipeline = make_clustering_pipeline(
        _make_mixture(selected["n_components"], selected["covariance_type"], selected["reg_covar"]),
        cap_adr=True,
    )
    pipeline.fit(train)
    model = pipeline.named_steps["model"]
    if not model.converged_:
        raise RuntimeError("The selected GMM failed to converge on the full training split.")

    feature_steps = pipeline[:-1]
    train_features = feature_steps.transform(train)
    holdout_features = feature_steps.transform(holdout)
    labels = model.predict(holdout_features)
    confidence = model.predict_proba(holdout_features).max(axis=1)
    metrics = _cluster_metrics(model, holdout_features, labels)
    profiles = _cluster_profiles(holdout, labels, confidence)
    profiles["share"] = profiles["bookings"] / len(holdout)

    tables = ROOT / "outputs" / "tables"
    figures = ROOT / "outputs" / "figures"
    artifacts = ROOT / "artifacts"
    for directory in (tables, figures, artifacts):
        directory.mkdir(parents=True, exist_ok=True)
    explained_variance = _plot_clusters(
        train_features, holdout_features, labels, figures / "gmm_clustering_pca.png"
    )
    summary = {
        "scope": "Historical H2 bookings with recorded ADR and without the cancellation outcome.",
        "selection_metric": "Largest validation silhouette after convergence and cluster size checks",
        "seed": RANDOM_SEED,
        "training_rows": len(train),
        "development_rows": development_rows,
        "validation_rows": validation_rows,
        "holdout_rows": len(holdout),
        "fixed_parameters": {
            "n_init": GMM_INITIALIZATIONS,
            "max_iter": GMM_MAX_ITERATIONS,
            "min_validation_cluster_share": MIN_VALIDATION_CLUSTER_SHARE,
        },
        "search_configurations": len(comparison),
        "search_space": {
            "n_components": COMPONENT_COUNTS,
            "covariance_type": COVARIANCE_TYPES,
            "reg_covar": COVARIANCE_REGULARIZATIONS,
        },
        "baseline": next(row for row in comparison if row["baseline"]),
        "selected": selected,
        "holdout_metrics": metrics,
        "plot_pca_explained_variance_ratios": explained_variance,
        "scikit_learn_version": sklearn.__version__,
    }
    pd.DataFrame(comparison).to_csv(tables / "gmm_clustering_comparison.csv", index=False)
    profiles.to_csv(tables / "gmm_clustering_profiles.csv")
    (tables / "gmm_clustering_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    joblib.dump(pipeline, artifacts / "gmm_clustering.joblib")
    print(f"Selected {model.n_components} components ({model.covariance_type} covariance, reg_covar={model.reg_covar:g})")
    print(f"Held-out metrics: {json.dumps(metrics)}")
