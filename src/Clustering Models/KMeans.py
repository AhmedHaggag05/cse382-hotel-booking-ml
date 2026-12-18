
import sys
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import ParameterGrid
from src.preprocessing import get_clustering_data, load_clean_data, make_clustering_pipeline

RANDOM_STATE = 42
# Silhouette on all 53k rows needs too much memory, so we score a random sample instead.
SILHOUETTE_SAMPLE = 10_000
# 8 is scikit-learn's default, which makes it a fair untuned baseline.
BASELINE_K = 8
PCA_PLOT_SAMPLE = 8_000

# The search grid has 11 values of k, 2 init methods and 2 n_init values, so 44 configurations.
PARAM_GRID = {
    "n_clusters": list(range(2, 13)),
    "init": ["k-means++", "random"],
    "n_init": [10, 20],
}
# Smallest allowed cluster, as a percentage of bookings. We use 1.5% instead of 3% because the
# free stay group (ADR = 0, about 1.9% of bookings) is a real segment that shows up at every k.
MIN_CLUSTER_PCT = 1.5
STABILITY_SEEDS = [0, 1, 2, 3, 4]


TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"
ARTIFACTS_DIR = ROOT / "artifacts"

# Clustering Scoring (Higher Silhouette and Calinski-Harabasz are better, lower Davies-Bouldin is better)
def evaluate_clustering(X_prep, labels, *, silhouette_sample=SILHOUETTE_SAMPLE):
    sizes = pd.Series(labels).value_counts().sort_index()
    return {
        "silhouette": silhouette_score(X_prep, labels, sample_size=silhouette_sample,
                                       random_state=RANDOM_STATE),
        "davies_bouldin": davies_bouldin_score(X_prep, labels),
        "calinski_harabasz": calinski_harabasz_score(X_prep, labels),
        "min_cluster_pct": 100 * sizes.min() / sizes.sum(),
        "cluster_sizes": sizes.to_dict(),
    }

# Fit the preprocessing and K-Means together, then score the clusters it found
def fit_and_evaluate(X, model, config):
    pipe = make_clustering_pipeline(model)

    start = time.time()
    pipe.fit(X)
    fit_time = time.time() - start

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

# Untuned baseline: only k and the seed are set, everything else is a scikit-learn default
def baseline_kmeans(X):
    print("Baseline K-Means with default parameters")
    model = KMeans(n_clusters=BASELINE_K, random_state=RANDOM_STATE)
    return fit_and_evaluate(X, model, "baseline")

# For Plotting Reasons
def plot_pca_clusters(X_prep, labels, title, filename):
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_prep)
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

# Tuned Model
def tune_kmeans(X):
    print(f"Tuning K-Means over {len(ParameterGrid(PARAM_GRID))} configurations")

    X_prep = make_clustering_pipeline(KMeans())[:-1].fit_transform(X)

    rows = []
    for params in ParameterGrid(PARAM_GRID):
        model = KMeans(random_state=RANDOM_STATE, **params)
        start = time.time()
        model.fit(X_prep)
        fit_time = time.time() - start

        metrics = evaluate_clustering(X_prep, model.labels_)
        metrics.pop("cluster_sizes")
        rows.append({**params, "inertia": model.inertia_, **metrics, "fit_time_s": fit_time})
        print(f"  k={params['n_clusters']} init={params['init']} n_init={params['n_init']} "
              f"sil={metrics['silhouette']:.4f} DB={metrics['davies_bouldin']:.4f} "
              f"CH={metrics['calinski_harabasz']:.0f} min%={metrics['min_cluster_pct']:.2f}")

    return pd.DataFrame(rows), X_prep

# Picks the best configuration
def select_best(results):

    df = results.copy()
    df["valid"] = df["min_cluster_pct"] >= MIN_CLUSTER_PCT
    valid = df[df["valid"]].copy()
    valid["rank_silhouette"] = valid["silhouette"].rank(ascending=False)
    valid["rank_davies_bouldin"] = valid["davies_bouldin"].rank(ascending=True)
    valid["rank_calinski_harabasz"] = valid["calinski_harabasz"].rank(ascending=False)
    valid["mean_rank"] = valid[["rank_silhouette", "rank_davies_bouldin",
                                "rank_calinski_harabasz"]].mean(axis=1)
    df = df.join(valid[["rank_silhouette", "rank_davies_bouldin",
                        "rank_calinski_harabasz", "mean_rank"]])

    best = valid.sort_values(["mean_rank", "n_clusters", "n_init"]).iloc[0]
    best_params = {"n_clusters": int(best["n_clusters"]), "init": best["init"],
                   "n_init": int(best["n_init"])}
    return df, best_params

# Refit the chosen configuration with different seeds and compare the runs
def stability_check(X_prep, params):

    labels = [KMeans(random_state=s, **params).fit_predict(X_prep) for s in STABILITY_SEEDS]
    scores = [adjusted_rand_score(labels[i], labels[j])
              for i in range(len(labels)) for j in range(i + 1, len(labels))]
    return float(np.mean(scores)), float(np.min(scores))


# Plot for k-selection
def plot_k_selection(results, best_k):
    """Plot each metric against k. For each k we show the init and n_init with the best silhouette."""
    per_k = results.loc[results.groupby("n_clusters")["silhouette"].idxmax()].sort_values("n_clusters")
    panels = [("inertia", "Inertia (elbow)", "lower"),
              ("silhouette", "Silhouette", "higher"),
              ("davies_bouldin", "Davies-Bouldin", "lower"),
              ("calinski_harabasz", "Calinski-Harabasz", "higher")]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (col, title, better) in zip(axes.ravel(), panels):
        ax.plot(per_k["n_clusters"], per_k[col], marker="o")
        ax.axvline(best_k, color="red", linestyle="--", label=f"chosen k = {best_k}")
        ax.set_title(f"{title} ({better} is better)")
        ax.set_xlabel("k (number of clusters)")
        ax.set_xticks(per_k["n_clusters"])
        ax.legend()
    fig.suptitle("K-Means: choosing k with internal metrics")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "kmeans_k_selection.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# Output helpers
def results_row(results):
    """Turn a results dictionary into a single CSV row."""
    row = {k: v for k, v in results.items() if k not in ("params", "cluster_sizes")}
    row["params"] = json.dumps(results["params"])
    return row

def print_results(res):
    print(f"Rows x features: {res['n_rows']} x {res['n_features']}")
    print(f"Params: {res['params']}")
    print(f"Inertia: {res['inertia']:.1f}")
    print(f"Silhouette: {res['silhouette']:.4f} (higher is better)")
    print(f"Davies-Bouldin: {res['davies_bouldin']:.4f} (lower is better)")
    print(f"Calinski-Harabasz: {res['calinski_harabasz']:.1f} (higher is better)")
    print(f"Smallest cluster: {res['min_cluster_pct']:.2f}% of bookings")
    print(f"Cluster sizes: {res['cluster_sizes']}")
    print(f"Fit time: {res['fit_time_s']:.2f}s\n")


if __name__ == "__main__":
    for d in (TABLES_DIR, FIGURES_DIR, ARTIFACTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print("Loading clustering data")
    X = get_clustering_data(load_clean_data())
    print(f"Clustering data: {X.shape}\n")

    # baseline
    base_pipe, base_Xp, base_res = baseline_kmeans(X)
    print_results(base_res)
    pd.DataFrame([results_row(base_res)]).to_csv(TABLES_DIR / "kmeans_baseline.csv", index=False)
    joblib.dump(base_pipe, ARTIFACTS_DIR / "kmeans_baseline.joblib")

    # grid search and selection
    grid, X_prep = tune_kmeans(X)
    grid, best_params = select_best(grid)
    grid.to_csv(TABLES_DIR / "kmeans_tuning.csv", index=False)
    print(f"\nBest configuration: {best_params}\n")

    # refit the best configuration as a full pipeline, then check how stable it is
    print("Tuned K-Means")
    tuned_pipe, tuned_Xp, tuned_res = fit_and_evaluate(
        X, KMeans(random_state=RANDOM_STATE, **best_params), "tuned")
    ari_mean, ari_min = stability_check(tuned_Xp, best_params)
    tuned_res["stability_ari_mean"] = ari_mean
    tuned_res["stability_ari_min"] = ari_min
    print_results(tuned_res)
    print(f"Stability (ARI over {len(STABILITY_SEEDS)} seeds): mean {ari_mean:.3f}, min {ari_min:.3f}\n")
    joblib.dump(tuned_pipe, ARTIFACTS_DIR / "kmeans_tuned.joblib")

    # compare the baseline with the tuned model
    comparison = pd.DataFrame([results_row(base_res), results_row(tuned_res)])
    comparison.to_csv(TABLES_DIR / "kmeans_baseline_vs_tuned.csv", index=False)
    print(comparison[["config", "params", "inertia", "silhouette", "davies_bouldin",
                      "calinski_harabasz", "min_cluster_pct", "fit_time_s"]].to_string(index=False))

    # figures (plot_pca_clusters is defined in the first part of the file)
    plot_k_selection(grid, best_params["n_clusters"])
    plot_pca_clusters(base_Xp, base_pipe.named_steps['model'].labels_,
                      f"Baseline K-Means (k = {BASELINE_K})", "kmeans_pca_baseline.png")
    plot_pca_clusters(tuned_Xp, tuned_pipe.named_steps['model'].labels_,
                      f"Tuned K-Means (k = {best_params['n_clusters']})", "kmeans_pca_tuned.png")

    print("\nSaved tables: outputs/tables/kmeans_baseline.csv, kmeans_tuning.csv and kmeans_baseline_vs_tuned.csv")
    print("Saved figures: outputs/figures/kmeans_k_selection.png, kmeans_pca_baseline.png and kmeans_pca_tuned.png")
    print("Saved models: artifacts/kmeans_baseline.joblib and kmeans_tuned.joblib")
