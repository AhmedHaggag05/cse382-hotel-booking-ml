"""Task C - clustering: DBSCAN.

One call does everything:  dbscan_run_all(df)

Steps
  1. Prepare   : your clustering preprocessing (features -> scaling / one-hot), then merge
                 identical rows into one weighted row (same result, faster search).
  2. k-distance: plots that show where `eps` should be (sets the search range).
  3. Baseline  : sklearn defaults (eps=0.5, min_samples=5, euclidean).
  4. Search A  : wide grid over eps x min_samples x distance metric
                 (uses a vectorised DBSCAN with the same definition as sklearn's - see _dbscan_from_context).
  5. Search B  : finer zoom around the best settings found in A.
  6. Select    : best silhouette among VALID runs (see rules below). No labels are used.
  7. Final fit, 2D PCA picture, cluster profiles, saved tables / figures.

Leakage: the clustering features come from the project config (booking attributes only).
IsCanceled / ReservationStatus* are never used to choose features or settings. The
cancellation rate per cluster is shown afterwards as a post-hoc check only.
Nothing runs at import.
"""
import json
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline

import src.preprocessing as pre

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"

SEED = 42

# ---- search space -------------------------------------------------------
MIN_SAMPLES_LIST = [3, 5, 8, 10, 12, 15, 20, 25, 30, 35, 40, 45, 50]
METRICS = ("euclidean", "manhattan")
KDIST_MS = (5, 10, 20, 50)          # min_samples values used for the k-distance plots
N_EPS = 30                          # eps values per metric in search A

# ---- a run is VALID (allowed to win) only if ----------------------------
MIN_CLUSTERS, MAX_CLUSTERS = 2, 15
MAX_NOISE_PCT = 30.0
MAX_LARGEST_SHARE_PCT = 90.0        # biggest cluster's share of the non-noise points (set 100 to disable)

SILHOUETTE_SAMPLE = 5000            # silhouette / Davies-Bouldin are computed on a sample
MAX_AVG_NEIGHBORS = 1500            # eps larger than this is skipped (everything would merge anyway)


def _make_dirs():
    for d in (ARTIFACTS_DIR, TABLES_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# 1. Prepare the data
# --------------------------------------------------------------------------
def dbscan_prepare(df):
    """Clustering features -> numeric matrix -> unique rows with weights (counts)."""
    X = pre.get_clustering_data(df)
    ok = X["ADR"] > -1                                   # log1p needs ADR > -1
    if (~ok).any():
        print(f"Dropping {(~ok).sum()} rows with ADR <= -1 (log1p is undefined for them)")
    X = X[ok]

    # features -> prep (scaling + one-hot) from YOUR clustering pipeline; no model step is needed
    pipe = Pipeline(pre.make_clustering_pipeline(DBSCAN()).steps[:2])
    Z = np.asarray(pipe.fit_transform(X), dtype=float)
    if np.isnan(Z).any():
        raise ValueError("NaN values after preprocessing; check the clustering columns.")

    Zu, inverse, counts = np.unique(Z, axis=0, return_inverse=True, return_counts=True)
    inverse = np.asarray(inverse).ravel()
    rng = np.random.default_rng(SEED)
    sil_idx = rng.choice(len(Z), size=min(20000, len(Z)), replace=False)
    print(f"Rows: {len(Z)} | unique rows: {len(Zu)} | features after preprocessing: {Z.shape[1]}")
    return {"X": X, "df_rows": df.loc[X.index], "pipeline": pipe, "Z": Z, "Zu": Zu,
            "w": counts.astype(float), "inverse": inverse, "sil_idx": sil_idx,
            "names": list(pipe.named_steps["prep"].get_feature_names_out())}


# --------------------------------------------------------------------------
# 2. k-distance plots -> eps range
# --------------------------------------------------------------------------
def _elbow(d):
    """Height of the bend of a sorted k-distance curve (point farthest below the diagonal)."""
    d = np.sort(d)
    y = np.minimum(d, np.percentile(d, 99.5))            # ignore a few extreme loners
    if y.max() <= y.min():
        return float(d[-1])
    yn = (y - y.min()) / (y.max() - y.min())
    xn = np.linspace(0, 1, len(d))
    return float(y[np.argmax(xn - yn)])


def dbscan_kdistance(prep, ms=KDIST_MS, metrics=METRICS):
    """Sorted distance to the (m-1)-th neighbour (self excluded = DBSCAN's min_samples m)."""
    Z = prep["Z"]
    curves, elbows = {}, {}
    for metric in metrics:
        dist, _ = NearestNeighbors(n_neighbors=max(ms) - 1, metric=metric, n_jobs=-1).fit(Z).kneighbors()
        for m in ms:
            d = np.sort(dist[:, m - 2])
            curves[(metric, m)], elbows[(metric, m)] = d, _elbow(d)
    return curves, elbows


def dbscan_plot_kdistance(curves, elbows, filename="clustering_dbscan_kdistance.png"):
    _make_dirs()
    metrics = list(dict.fromkeys(k[0] for k in curves))
    fig, axes = plt.subplots(1, len(metrics), figsize=(7 * len(metrics), 5), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        for (mt, m), d in curves.items():
            if mt != metric:
                continue
            line, = ax.plot(np.linspace(0, 1, len(d)), d, label=f"min_samples={m}")
            ax.plot(np.argmin(np.abs(d - elbows[(mt, m)])) / len(d), elbows[(mt, m)], "o",
                    color=line.get_color())
        top = max(np.percentile(d, 99.5) for (mt, m), d in curves.items() if mt == metric)
        ax.set(ylim=(0, top * 1.05), xlabel="bookings, sorted by distance", ylabel="distance to k-th neighbour",
               title=f"k-distance ({metric}); dots = detected bend")
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close(fig)


def dbscan_eps_grid(elbows, n=N_EPS, lo_factor=0.5, hi_factor=2.0):
    """n log-spaced eps values per metric, from half the lowest bend to twice the highest."""
    grid = {}
    for metric in dict.fromkeys(k[0] for k in elbows):
        e = [v for (mt, m), v in elbows.items() if mt == metric]
        hi = hi_factor * max(e)
        lo = max(lo_factor * min(e), 1e-3 * hi)
        grid[metric] = np.geomspace(lo, hi, n)
    return grid


# --------------------------------------------------------------------------
# 3-5. Running and scoring DBSCAN
# --------------------------------------------------------------------------
def _is_valid(n_clusters, noise_pct, largest_pct):
    return (MIN_CLUSTERS <= n_clusters <= MAX_CLUSTERS and noise_pct <= MAX_NOISE_PCT
            and largest_pct <= MAX_LARGEST_SHARE_PCT)


def _evaluate(prep, labels_u, metric, force_score=False):
    """Label-free quality numbers. Silhouette / Davies-Bouldin only for valid runs
    (or when force_score=True), on a sample of the non-noise bookings."""
    w = prep["w"]
    clustered = labels_u >= 0
    n_clusters = int(labels_u.max()) + 1 if clustered.any() else 0
    noise_pct = 100 * w[~clustered].sum() / w.sum()
    if n_clusters:
        sizes = np.bincount(labels_u[clustered], weights=w[clustered])
        largest_pct = 100 * sizes.max() / sizes.sum()
    else:
        largest_pct = 0.0
    out = {"n_clusters": n_clusters, "noise_pct": noise_pct, "largest_cluster_pct": largest_pct,
           "silhouette": np.nan, "davies_bouldin": np.nan,
           "valid": _is_valid(n_clusters, noise_pct, largest_pct)}
    if (out["valid"] or force_score) and n_clusters >= 2:
        lab = labels_u[prep["inverse"]][prep["sil_idx"]]
        keep = lab >= 0
        idx, lab = prep["sil_idx"][keep], lab[keep]
        if len(idx) > SILHOUETTE_SAMPLE:
            pick = np.random.default_rng(SEED).choice(len(idx), SILHOUETTE_SAMPLE, replace=False)
            idx, lab = idx[pick], lab[pick]
        if len(np.unique(lab)) >= 2:
            Zs = prep["Z"][idx]
            out["silhouette"] = silhouette_score(Zs, lab, metric=metric)
            out["davies_bouldin"] = davies_bouldin_score(Zs, lab)
    return out


def dbscan_fit(prep, eps, min_samples, metric="euclidean"):
    """Plain sklearn DBSCAN on the unique rows, weighted by how often each row occurs."""
    return DBSCAN(eps=eps, min_samples=min_samples, metric=metric, n_jobs=-1).fit(
        prep["Zu"], sample_weight=prep["w"]).labels_


def _graph_context(graph, w):
    """Neighbour lists (CSR, no self entries) + weighted neighbourhood size of every unique row."""
    n = graph.shape[0]
    indptr, indices = graph.indptr, graph.indices
    rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr))
    neigh_w = np.bincount(rows, weights=w[indices], minlength=n)
    return {"n": n, "indptr": indptr, "indices": indices, "rows": rows, "count": neigh_w + w}


def _dbscan_from_context(ctx, min_samples):
    """DBSCAN with sklearn's definition, vectorised:
       core point   = weighted neighbourhood (itself included) >= min_samples
       clusters     = connected groups of core points
       border point = non-core point with a core neighbour (takes that neighbour's cluster)
       noise (-1)   = everything else.
    Core points, clusters and noise are identical to sklearn; a border point that touches
    two clusters may be assigned differently (as it can also be between sklearn runs)."""
    n, indices, rows = ctx["n"], ctx["indices"], ctx["rows"]
    core = ctx["count"] >= min_samples
    labels = np.full(n, -1, dtype=int)
    if not core.any():
        return labels
    edge = core[rows] & core[indices]                       # edges between two core points
    sub = sparse.csr_matrix((edge.astype(np.int8), indices, ctx["indptr"]), shape=(n, n), copy=True)
    sub.eliminate_zeros()
    _, comp = connected_components(sub, directed=False)
    _, inv = np.unique(comp[core], return_inverse=True)
    labels[core] = inv
    border = (~core[rows]) & core[indices]
    if border.any():
        r, c = rows[border], indices[border]
        ur, first = np.unique(r, return_index=True)
        labels[ur] = labels[c[first]]
    return labels


def dbscan_fit_final(prep, eps, min_samples, metric="euclidean"):
    """Final model: plain sklearn DBSCAN when the setting is light, the vectorised version when it is
    dense (sklearn becomes extremely slow there). Returns (labels, method)."""
    nn = NearestNeighbors(metric=metric, n_jobs=-1).fit(prep["Zu"])
    avg = _avg_neighbors(nn, prep["Zu"], eps)
    if avg <= 300:
        print(f"Final fit: sklearn DBSCAN (about {avg:.0f} neighbours per booking)")
        return dbscan_fit(prep, eps, min_samples, metric), "sklearn DBSCAN"
    print(f"Final fit: vectorised DBSCAN (about {avg:.0f} neighbours per booking; sklearn would be too slow)")
    ctx = _graph_context(nn.radius_neighbors_graph(radius=eps, mode="connectivity"), prep["w"])
    return _dbscan_from_context(ctx, min_samples), "vectorised (same definition as sklearn)"


def dbscan_baseline(prep):
    t0 = time.time()
    labels = dbscan_fit(prep, 0.5, 5, "euclidean")                 # sklearn defaults
    row = {"Stage": "baseline", "Metric": "euclidean", "eps": 0.5, "min_samples": 5,
           **_evaluate(prep, labels, "euclidean", force_score=True), "seconds": time.time() - t0}
    return pd.DataFrame([row])


def _avg_neighbors(nn, Zu, eps, n=1000):
    idx = np.random.default_rng(SEED).choice(len(Zu), size=min(n, len(Zu)), replace=False)
    hits = nn.radius_neighbors(Zu[idx], radius=eps, return_distance=False)
    return float(np.mean([len(h) for h in hits]))


def dbscan_run_cells(prep, cells, stage, time_budget_s=None):
    """cells: {(metric, eps): [min_samples, ...]}. For every (metric, eps) the neighbour graph
    is built ONCE and reused for all min_samples values (this is what makes a wide grid fast)."""
    Zu, w = prep["Zu"], prep["w"]
    nns, dense_from, rows = {}, {}, []
    t_start = time.time()
    for i, ((metric, eps), ms) in enumerate(cells.items(), 1):
        if time_budget_s and time.time() - t_start > time_budget_s:
            print(f"[{stage}] time budget reached after {i - 1}/{len(cells)} cells")
            break
        if metric in dense_from and eps >= dense_from[metric]:
            continue
        if metric not in nns:
            nns[metric] = NearestNeighbors(metric=metric, n_jobs=-1).fit(Zu)
        if _avg_neighbors(nns[metric], Zu, eps) > MAX_AVG_NEIGHBORS:
            dense_from[metric] = eps
            print(f"[{stage}] {metric}: eps >= {eps:.4g} skipped (too dense, everything would merge)")
            continue
        ctx = _graph_context(nns[metric].radius_neighbors_graph(radius=eps, mode="connectivity"), w)
        for m in ms:
            t0 = time.time()
            labels = _dbscan_from_context(ctx, m)
            rows.append({"Stage": stage, "Metric": metric, "eps": eps, "min_samples": m,
                         **_evaluate(prep, labels, metric), "seconds": time.time() - t0})
        print(f"[{stage}] cell {i}/{len(cells)} | {metric} eps={eps:.4g} | {len(ms)} runs | "
              f"{time.time() - t_start:.0f}s elapsed")
    return pd.DataFrame(rows)


def dbscan_select(results, top=1):
    """Best VALID runs: highest silhouette, ties broken by lower Davies-Bouldin."""
    valid = results[results["valid"]].dropna(subset=["silhouette"])
    if valid.empty:
        return None
    return valid.sort_values(["silhouette", "davies_bouldin"], ascending=[False, True]).head(top)


def dbscan_refine_cells(results_a, ms_list, top=5, n_eps=12, span=0.3):
    """Finer eps steps (+/- span) around the best `top` settings of search A."""
    best = dbscan_select(results_a, top)
    cells = {}
    if best is None:
        return cells
    for _, r in best.iterrows():
        j = ms_list.index(int(r["min_samples"]))
        ms = ms_list[max(0, j - 1): j + 2]
        for e in np.linspace(r["eps"] * (1 - span), r["eps"] * (1 + span), n_eps):
            cells.setdefault((r["Metric"], float(e)), set()).update(ms)
    return {k: sorted(v) for k, v in sorted(cells.items())}


# --------------------------------------------------------------------------
# 6-7. Figures, profiles
# --------------------------------------------------------------------------
def dbscan_plot_heatmaps(results, prefix="clustering_dbscan_grid"):
    """Search-A grid: silhouette (valid runs only), number of clusters, noise % per (eps, min_samples)."""
    _make_dirs()
    A = results[results["Stage"] == "A"]
    for metric in A["Metric"].unique():
        sub = A[A["Metric"] == metric]
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        for ax, col, title in zip(axes, ["silhouette", "n_clusters", "noise_pct"],
                                  ["silhouette (valid runs only)", "number of clusters", "noise %"]):
            piv = sub.pivot(index="eps", columns="min_samples", values=col)
            im = ax.imshow(piv.values, aspect="auto", origin="lower")
            ax.set_xticks(range(len(piv.columns)))
            ax.set_xticklabels(piv.columns, rotation=90)
            ys = np.arange(0, len(piv.index), max(1, len(piv.index) // 8))
            ax.set_yticks(ys)
            ax.set_yticklabels([f"{piv.index[i]:.3g}" for i in ys])
            ax.set(xlabel="min_samples", ylabel="eps", title=f"{title} ({metric})")
            fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"{prefix}_{metric}.png", dpi=300)
        plt.close(fig)


def dbscan_plot_clusters(prep, labels_full, filename="clustering_dbscan_pca_clusters.png"):
    """2D PCA picture (noise in grey) and a cluster-size chart."""
    _make_dirs()
    Z = prep["Z"]
    xy = PCA(n_components=2, random_state=SEED).fit_transform(Z)
    idx = np.random.default_rng(SEED).choice(len(Z), size=min(20000, len(Z)), replace=False)
    lab = labels_full[idx]
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    noise = lab == -1
    ax[0].scatter(xy[idx][noise, 0], xy[idx][noise, 1], s=3, c="lightgrey", label="noise")
    sc = ax[0].scatter(xy[idx][~noise, 0], xy[idx][~noise, 1], s=4, c=lab[~noise], cmap="tab20")
    ax[0].set(xlabel="PC1", ylabel="PC2", title="DBSCAN clusters (2D PCA, 20k sample)")
    ax[0].legend(markerscale=4)
    fig.colorbar(sc, ax=ax[0], label="cluster")
    sizes = pd.Series(labels_full).value_counts().sort_index()
    ax[1].bar([("noise" if k == -1 else str(k)) for k in sizes.index], sizes.values)
    ax[1].set(xlabel="cluster", ylabel="bookings", title="Cluster sizes", yscale="log")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close(fig)


def _mode(s):
    m = s.mode()
    return m.iloc[0] if not m.empty else None


def dbscan_profile(prep, labels_full):
    """What each cluster looks like. Cancellation rate is a POST-HOC check, never used for fitting."""
    X = pre.engineer_features(prep["X"]).copy()
    X["Cluster"] = labels_full
    if "IsCanceled" in prep["df_rows"].columns:
        X["IsCanceled"] = prep["df_rows"]["IsCanceled"].values
    g = X.groupby("Cluster")
    prof = pd.DataFrame({
        "Size": g.size(), "Share_%": 100 * g.size() / len(X),
        "ADR_mean": g["ADR"].mean(), "LeadTime_mean": g["LeadTime"].mean(),
        "TotalNights_mean": g["TotalNights"].mean(), "TotalGuests_mean": g["TotalGuests"].mean(),
        "Children_mean": g["Children"].mean(),
        "RepeatedGuest_%": 100 * g["IsRepeatedGuest"].mean(), "HasCompany_%": 100 * g["HasCompany"].mean(),
        "Top_MarketSegment": g["MarketSegment"].agg(_mode), "Top_CustomerType": g["CustomerType"].agg(_mode),
        "Top_Meal": g["Meal"].agg(_mode)})
    if "IsCanceled" in X.columns:
        prof["Cancel_rate_%_posthoc"] = 100 * g["IsCanceled"].mean()
    return prof.round(2)


# --------------------------------------------------------------------------
# The one call
# --------------------------------------------------------------------------
def dbscan_run_all(df, n_eps=N_EPS, min_samples_list=None, top=5, n_refine_eps=12, time_budget_s=None):
    """Prepare -> k-distance -> baseline -> search A -> search B -> select -> final fit -> outputs."""
    _make_dirs()
    ms_list = list(min_samples_list or MIN_SAMPLES_LIST)

    prep = dbscan_prepare(df)

    curves, elbows = dbscan_kdistance(prep)
    dbscan_plot_kdistance(curves, elbows)
    elbow_table = pd.Series(elbows).rename("elbow_eps").rename_axis(["metric", "min_samples"]).reset_index()
    elbow_table.to_csv(TABLES_DIR / "clustering_dbscan_kdistance_elbows.csv", index=False)
    print("Detected k-distance bends:\n", elbow_table.to_string(index=False))

    baseline = dbscan_baseline(prep)
    print("Baseline (eps=0.5, min_samples=5):\n", baseline.iloc[0].to_string())

    eps_grid = dbscan_eps_grid(elbows, n_eps)
    cells_a = {(mt, float(e)): ms_list for mt, grid in eps_grid.items() for e in grid}
    res_a = dbscan_run_cells(prep, cells_a, "A", time_budget_s)
    res_a.to_csv(TABLES_DIR / "clustering_dbscan_search_A.csv", index=False)

    cells_b = dbscan_refine_cells(res_a, ms_list, top, n_refine_eps)
    res_b = dbscan_run_cells(prep, cells_b, "B", time_budget_s) if cells_b else pd.DataFrame()

    runs = pd.concat([res_a, res_b], ignore_index=True)
    runs.to_csv(TABLES_DIR / "clustering_dbscan_search_runs.csv", index=False)
    dbscan_plot_heatmaps(runs)

    best = dbscan_select(runs, 1)
    if best is None:
        print("No run satisfied the validity rules "
              f"({MIN_CLUSTERS}-{MAX_CLUSTERS} clusters, noise <= {MAX_NOISE_PCT}%, "
              f"largest cluster <= {MAX_LARGEST_SHARE_PCT}%). See clustering_dbscan_search_runs.csv.")
        return {"prep": prep, "runs": runs, "baseline": baseline, "best": None}
    best = best.iloc[0]
    print("Best valid setting:\n", best.to_string())

    labels_u, fit_method = dbscan_fit_final(prep, float(best["eps"]), int(best["min_samples"]), best["Metric"])
    labels_full = labels_u[prep["inverse"]]
    final = pd.DataFrame([{"Stage": "optimized", "Metric": best["Metric"], "eps": best["eps"],
                           "min_samples": int(best["min_samples"]),
                           **_evaluate(prep, labels_u, best["Metric"], force_score=True),
                           "seconds": best["seconds"]}])
    summary = pd.concat([baseline, final], ignore_index=True)
    summary.to_csv(TABLES_DIR / "clustering_dbscan_baseline_vs_optimized.csv", index=False)

    dbscan_plot_clusters(prep, labels_full)
    profile = dbscan_profile(prep, labels_full)
    profile.to_csv(TABLES_DIR / "clustering_dbscan_profile.csv")

    with open(TABLES_DIR / "clustering_dbscan_best_params.json", "w") as f:
        json.dump({"best": {"metric": best["Metric"], "eps": float(best["eps"]),
                            "min_samples": int(best["min_samples"])},
                   "search_space": {"min_samples": ms_list, "metrics": list(METRICS), "n_eps_stage_A": n_eps,
                                    "eps_range": "0.5 x lowest to 2 x highest k-distance bend, per metric"},
                   "selection_rule": {"valid_clusters": [MIN_CLUSTERS, MAX_CLUSTERS],
                                      "max_noise_pct": MAX_NOISE_PCT,
                                      "max_largest_cluster_share_pct": MAX_LARGEST_SHARE_PCT,
                                      "criterion": "max silhouette, tie-break min Davies-Bouldin",
                                      "silhouette_sample": SILHOUETTE_SAMPLE},
                   "final_fit_method": fit_method, "seed": SEED}, f, indent=2, default=str)
    joblib.dump({"preprocessor": prep["pipeline"], "best": best.to_dict(), "labels": labels_full},
                ARTIFACTS_DIR / "clustering_dbscan.joblib")

    print("Baseline vs optimized:\n", summary.to_string(index=False))
    print("Cluster profiles:\n", profile.to_string())
    return {"prep": prep, "runs": runs, "baseline": baseline, "best": best,
            "summary": summary, "profile": profile, "labels": labels_full}