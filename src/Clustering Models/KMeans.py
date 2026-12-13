"""K-Means clustering on the H2 bookings.

This part holds the settings, the evaluation metrics and the untuned baseline.
Clustering has no target, so models are judged only with internal metrics
(Silhouette, Davies-Bouldin and Calinski-Harabasz) and IsCanceled is never used.
"""
import sys
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Lets us import src.preprocessing when this file is run directly.
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.model_selection import ParameterGrid

from src.preprocessing import get_clustering_data, load_clean_data, make_clustering_pipeline

RANDOM_STATE = 42
# Silhouette on all 53k rows needs too much memory, so we score a random sample instead.
SILHOUETTE_SAMPLE = 10_000
# 8 is scikit-learn's default, which makes it a fair untuned baseline.
BASELINE_K = 8

PARAM_GRID = {
    "n_clusters": list(range(2, 13)),
    "init": ["k-means++", "random"],
    "n_init": [10, 20],
}
# The free stay group (ADR = 0) is a real segment of about 1.9% of bookings,
# so the minimum cluster size is set just below it at 1.5%.
MIN_CLUSTER_PCT = 1.5
STABILITY_SEEDS = [0, 1, 2, 3, 4]
PCA_PLOT_SAMPLE = 8_000

TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"
ARTIFACTS_DIR = ROOT / "artifacts"


def evaluate_clustering(X_prep, labels):
    """Score a clustering. Higher Silhouette and Calinski-Harabasz are better, lower Davies-Bouldin is better."""
    sizes = pd.Series(labels).value_counts().sort_index()
    return {
        "silhouette": silhouette_score(X_prep, labels, sample_size=SILHOUETTE_SAMPLE,
                                       random_state=RANDOM_STATE),
        "davies_bouldin": davies_bouldin_score(X_prep, labels),
        "calinski_harabasz": calinski_harabasz_score(X_prep, labels),
        "min_cluster_pct": 100 * sizes.min() / sizes.sum(),
        "cluster_sizes": sizes.to_dict(),
    }


def fit_and_evaluate(X, model, config):
    """Fit the preprocessing and K-Means together, then score the clusters it found."""
    pipe = make_clustering_pipeline(model)

    start = time.time()
    pipe.fit(X)
    fit_time = time.time() - start

    # Score on the preprocessed data, since that's what K-Means actually saw.
    X_prep = pipe[:-1].transform(X)
    km = pipe.named_steps['model']

    results = {
        "model": "KMeans",
        "config": config,
        "params": {"n_clusters": km.n_clusters, "init": km.init, "n_init": km.n_init,
                   "random_state": RANDOM_STATE},
        "n_rows": X_prep.shape[0],
        "n_features": X_prep.shape[1],
        "inertia": km.inertia_,
        **evaluate_clustering(X_prep, km.labels_),
        "fit_time_s": fit_time,
    }
    return pipe, X_prep, results


def baseline_kmeans(X):
    """Untuned baseline: only k and the seed are set, everything else is a scikit-learn default."""
    print("Baseline K-Means with default parameters")
    model = KMeans(n_clusters=BASELINE_K, random_state=RANDOM_STATE)
    return fit_and_evaluate(X, model, "baseline")


def plot_pca_clusters(X_prep, labels, title, filename):
    """Draw the clusters in 2D using the first two PCA components.

    This is only a picture. K-Means itself still uses all the features,
    so some overlap in 2D is expected and doesn't mean the clusters are wrong.
    """
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_prep)
    # Plotting all 53k points would just be a solid blob, so we draw a random sample.
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_prep), size=min(PCA_PLOT_SAMPLE, len(X_prep)), replace=False)
    Z = pca.transform(X_prep[idx])

    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=labels[idx], cmap="tab10", s=6, alpha=0.6)
    ax.legend(*sc.legend_elements(), title="Cluster", loc="best", fontsize=8)
    ev = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({ev[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1f}% variance)")
    ax.set_title(f"{title} (random sample of {len(idx):,} bookings)")
    fig.savefig(FIGURES_DIR / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
