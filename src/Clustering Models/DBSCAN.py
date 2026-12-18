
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

ROOT = Path(__file__).resolve().parent.parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"

SEED = 42


MIN_SAMPLES_LIST = [
    100, 175, 250, 300, 350, 400, 450, 500, 600
]

METRICS = ("manhattan", "euclidean")

KDIST_MS = [100, 175, 250, 300, 350, 400, 450, 500, 600]


EPS_GRID = {
    "manhattan": [
        0.75, 0.85, 0.95, 1.05, 1.15,
        1.25, 1.35, 1.425, 1.4735
    ],
    "euclidean": [
        0.40, 0.45, 0.50, 0.55, 0.60,
        0.65, 0.70, 0.75, 0.80, 0.85
    ]
}

# a run is valid only if
MIN_CLUSTERS, MAX_CLUSTERS = 2, 15
MAX_NOISE_PCT = 30.0
MAX_LARGEST_SHARE_PCT = 90.0
SILHOUETTE_SAMPLE = 5000
MAX_AVG_NEIGHBORS = 1500


def _make_dirs():
    for d in (ARTIFACTS_DIR, TABLES_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)




def dbscan_prepare(df):
    X = pre.get_clustering_data(df)
    ok = X["ADR"] > -1                                   # log1p needs ADR > -1
    if (~ok).any():
        print(f"Dropping {(~ok).sum()} rows with ADR <= -1 (log1p is undefined for them)")
    X = X[ok]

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




def _is_valid(n_clusters, noise_pct, largest_pct):
    return (MIN_CLUSTERS <= n_clusters <= MAX_CLUSTERS and noise_pct <= MAX_NOISE_PCT
            and largest_pct <= MAX_LARGEST_SHARE_PCT)


def _evaluate(prep, labels_u, metric, force_score=False):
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
    return DBSCAN(eps=eps, min_samples=min_samples, metric=metric, n_jobs=-1).fit(
        prep["Zu"], sample_weight=prep["w"]).labels_


def _graph_context(graph, w):
    n = graph.shape[0]
    indptr, indices = graph.indptr, graph.indices
    rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr))
    neigh_w = np.bincount(rows, weights=w[indices], minlength=n)
    return {"n": n, "indptr": indptr, "indices": indices, "rows": rows, "count": neigh_w + w}


def _dbscan_from_context(ctx, min_samples):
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
    valid = results[results["valid"]].dropna(subset=["silhouette"])
    if valid.empty:
        return None
    return valid.sort_values(["silhouette", "davies_bouldin"], ascending=[False, True]).head(top)


def dbscan_refine_cells(results_a):
    cells = {}

    for metric in METRICS:
        subset = results_a[results_a["Metric"] == metric]

        best = dbscan_select(subset, 1)

        if best is None:
            continue

        row = best.iloc[0]

        eps = float(row["eps"])
        ms = int(row["min_samples"])

        grid = EPS_GRID[metric]

        ms_values = [
            ms - 50,
            ms - 25,
            ms,
            ms + 25,
            ms + 50
        ]

        ms_values = sorted(set(m for m in ms_values if m >= 2))

        for delta in [-0.04, -0.02, 0.02, 0.04]:
            e = round(eps + delta, 5)

            if 0 < e <= max(grid) and e not in grid:
                cells[(metric, e)] = ms_values

    return cells



def dbscan_plot_heatmaps(results, prefix="clustering_dbscan_grid"):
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



def dbscan_run_all(df, time_budget_s=None):
    _make_dirs()

    ms_list = list(MIN_SAMPLES_LIST)

    prep = dbscan_prepare(df)

    curves, elbows = dbscan_kdistance(prep)

    dbscan_plot_kdistance(curves, elbows)

    elbow_table = (
        pd.Series(elbows)
        .rename("elbow_eps")
        .rename_axis(["metric", "min_samples"])
        .reset_index()
    )

    elbow_table.to_csv(
        TABLES_DIR / "clustering_dbscan_kdistance_elbows.csv",
        index=False
    )

    print("Detected k-distance bends:\n", elbow_table.to_string(index=False))

    baseline = dbscan_baseline(prep)

    print(
        "Baseline (eps=0.5, min_samples=5):\n",
        baseline.iloc[0].to_string()
    )

    cells_a = {
        (metric, float(eps)): ms_list
        for metric, grid in EPS_GRID.items()
        for eps in grid
    }

    res_a = dbscan_run_cells(
        prep,
        cells_a,
        "A",
        time_budget_s
    )

    if res_a.empty:
        raise RuntimeError("No Stage A configurations were evaluated.")

    res_a.to_csv(
        TABLES_DIR / "clustering_dbscan_search_A.csv",
        index=False
    )

    cells_b = dbscan_refine_cells(res_a)

    res_b = (
        dbscan_run_cells(
            prep,
            cells_b,
            "B",
            time_budget_s
        )
        if cells_b else pd.DataFrame()
    )

    if not res_b.empty:
        res_b.to_csv(
            TABLES_DIR / "clustering_dbscan_search_B.csv",
            index=False
        )

    runs = pd.concat(
        [res_a, res_b],
        ignore_index=True
    )

    runs.to_csv(
        TABLES_DIR / "clustering_dbscan_search_runs.csv",
        index=False
    )

    valid_runs = (
        runs[runs["valid"]]
        .dropna(subset=["silhouette"])
        .sort_values(
            ["silhouette", "davies_bouldin"],
            ascending=[False, True]
        )
    )

    valid_runs.to_csv(
        TABLES_DIR / "clustering_dbscan_valid_runs.csv",
        index=False
    )

    print("Total configurations evaluated:", len(runs))
    print("Valid configurations:", len(valid_runs))
    print("Top 20 configurations:\n", valid_runs.head(20).to_string(index=False))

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
                   "search_space": {
                                 "min_samples": ms_list,
                                 "metrics": list(METRICS),
                                 "eps_grid": EPS_GRID,
                                 "stage_A_configurations": len(res_a),
                                 "stage_B_configurations": len(res_b),
                                 "total_configurations": len(runs),
                                 "valid_configurations": len(valid_runs),
                                 "refinement": {
                                 "selection": "Best valid configuration per metric",
                                 "eps_offsets": [-0.04, -0.02, 0.02, 0.04],
                                 "min_samples_offsets": [-50, -25, 0, 25, 50]
                                }
},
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