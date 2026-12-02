"""Task A - ADR regression: LOF outlier handling, Linear Regression baseline,
tuned ElasticNet, evaluation.

Reuses the existing project code (cleaning, split, engineer_features,
make_regression_pipeline). Nothing is rebuilt here, and nothing runs at import.
"""
import json
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

# >>> ADJUST these two imports to wherever your existing code lives <<<
from src.preprocessing import engineer_features
from src.preprocessing import make_regression_pipeline

ROOT = Path(__file__).resolve().parent.parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"

SEED = 42
CV_FOLDS = 5

# Search space (optimisation metric: RMSE on the original ADR scale).
# Paths follow your pipeline's step names: features -> prep -> model.
PARAM_GRID = {
    "regressor__model__alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1.0],
    "regressor__model__l1_ratio": [0.1, 0.5, 0.9],
    "regressor__prep__cat_high__onehot__min_frequency": [50, 200],
}

SCORING = {
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}


def _make_dirs():
    for d in (ARTIFACTS_DIR, TABLES_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _cv():
    return KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)


# --------------------------------------------------------------------------
# Outliers: LocalOutlierFactor, fitted on TRAINING data only
# --------------------------------------------------------------------------
def _lof_matrix(X, y):
    f = engineer_features(X)
    m = pd.DataFrame({
        "ADR": np.log1p(y.values),
        "LeadTime": np.log1p(f["LeadTime"].values),
        "TotalNights": np.log1p(f["TotalNights"].values),
        "TotalGuests": f["TotalGuests"].values,
    }, index=X.index)
    return StandardScaler().fit_transform(m)


def flag_outliers_lof(X, y, contamination, n_neighbors=50):
    """Boolean mask, True = outlier."""
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination, n_jobs=-1)
    return lof.fit_predict(_lof_matrix(X, y)) == -1


def inspect_outliers(X_train, y_train, contaminations=("auto", 0.01)):
    """Inspection only: nothing is removed. Saves flagged training rows to CSV."""
    _make_dirs()
    print("Training rows:", len(X_train))
    print("\nTop 10 ADR:\n", y_train.sort_values(ascending=False).head(10).to_string())
    print("\nADR summary:\n", y_train.describe().to_string())
    for cont in contaminations:
        mask = flag_outliers_lof(X_train, y_train, cont)
        flagged = X_train[mask].assign(ADR=y_train[mask]).sort_values("ADR", ascending=False)
        print(f"\n--- contamination={cont}: {mask.sum()} flagged ({mask.mean():.2%}) ---")
        print("Flagged ADR:\n", flagged["ADR"].describe().to_string())
        print("Kept ADR:\n", y_train[~mask].describe().to_string())
        out = TABLES_DIR / f"regression_lof_flagged_{cont}.csv"
        flagged.to_csv(out)
        print("Saved ->", out)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(y_true, y_pred)}


def _cv_summary(cv):
    out = {}
    for m in SCORING:
        v = cv[f"test_{m}"]
        v = v if m == "r2" else -v
        out[f"CV_{m.upper()}_mean"], out[f"CV_{m.upper()}_std"] = v.mean(), v.std()
    return out


def plot_diagnostics(y_true, y_pred, name):
    _make_dirs()
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].scatter(y_true, y_pred, s=4, alpha=0.3)
    lim = [0, max(y_true.max(), y_pred.max())]
    ax[0].plot(lim, lim, "r--")
    ax[0].set(xlabel="Actual ADR", ylabel="Predicted ADR", title=f"{name}: predicted vs actual")
    ax[1].scatter(y_pred, y_true - y_pred, s=4, alpha=0.3)
    ax[1].axhline(0, color="r", ls="--")
    ax[1].set(xlabel="Predicted ADR", ylabel="Residual", title=f"{name}: residuals")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"regression_{name}_diagnostics.png", dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------
# Baseline, tuning, full run
# --------------------------------------------------------------------------
def run_baseline(X_train, y_train):
    model = make_regression_pipeline(LinearRegression())
    cv = cross_validate(model, X_train, y_train, cv=_cv(), scoring=SCORING, n_jobs=-1)
    t0 = time.time()
    model.fit(X_train, y_train)
    return model, _cv_summary(cv), time.time() - t0


def run_tuning(X_train, y_train):
    gs = GridSearchCV(make_regression_pipeline(ElasticNet(max_iter=5000, random_state=SEED)),
                      PARAM_GRID, scoring=SCORING, refit="rmse", cv=_cv(), n_jobs=-1, verbose=1)
    t0 = time.time()
    gs.fit(X_train, y_train)          # includes refit on the full training set
    elapsed = time.time() - t0
    i, res = gs.best_index_, gs.cv_results_
    summary = {}
    for m in SCORING:
        sign = 1 if m == "r2" else -1
        summary[f"CV_{m.upper()}_mean"] = sign * res[f"mean_test_{m}"][i]
        summary[f"CV_{m.upper()}_std"] = res[f"std_test_{m}"][i]
    return gs, summary, elapsed


def run_regression(Xr_train, Xr_test, yr_train, yr_test, contamination):
    """Takes YOUR existing split. The test set is evaluated once, at the end."""
    _make_dirs()
    mask = flag_outliers_lof(Xr_train, yr_train, contamination)
    X_train, y_train = Xr_train[~mask], yr_train[~mask]      # test set is NOT filtered
    print(f"LOF (contamination={contamination}) removed {mask.sum()} training rows; "
          f"{len(X_train)} remain. Test rows: {len(Xr_test)} (untouched)")

    base_model, base_cv, base_time = run_baseline(X_train, y_train)
    gs, tuned_cv, tuned_time = run_tuning(X_train, y_train)
    print("Best params:", gs.best_params_)

    rows = []
    for name, tag, model, cv, t in [
            ("LinearRegression (baseline)", "linear_baseline", base_model, base_cv, base_time),
            ("ElasticNet (tuned)", "elasticnet_tuned", gs.best_estimator_, tuned_cv, tuned_time)]:
        pred = model.predict(Xr_test)
        test = {f"Test_{k}": v for k, v in regression_metrics(yr_test, pred).items()}
        rows.append({"Model": name, **cv, **test, "Train_time_s": round(t, 2),
                     "LOF_contamination": str(contamination), "n_train": len(X_train)})
        plot_diagnostics(yr_test, pred, tag)

    results = pd.DataFrame(rows)
    results.to_csv(TABLES_DIR / "regression_linear_family_results.csv", index=False)
    pd.DataFrame(gs.cv_results_).to_csv(TABLES_DIR / "regression_elasticnet_search_results.csv", index=False)
    with open(TABLES_DIR / "regression_elasticnet_best_params.json", "w") as f:
        json.dump({"best_params": gs.best_params_, "param_grid": PARAM_GRID,
                   "optimisation_metric": "RMSE (original ADR scale)",
                   "cv_folds": CV_FOLDS, "seed": SEED}, f, indent=2, default=str)

    joblib.dump(base_model, ARTIFACTS_DIR / "regression_linear_baseline.joblib")
    joblib.dump(gs.best_estimator_, ARTIFACTS_DIR / "regression_elasticnet_tuned.joblib")
    print(results.T.to_string())
    return results


def lof_clean(X_train, y_train, contamination=0.01):
    """Same LOF-cleaned training set used by run_regression."""
    mask = flag_outliers_lof(X_train, y_train, contamination)
    return X_train[~mask], y_train[~mask]


def explained_variance(X_train, thresholds=(0.90, 0.95, 0.99)):
    """Fit features + prep, then a full PCA (training data only).
    Returns (variance table, components needed per threshold, n features after prep)."""
    inner = make_regression_pipeline(LinearRegression()).regressor   # features -> prep -> model
    Z = Pipeline(inner.steps[:2]).fit_transform(X_train)             # features -> prep
    ratio = PCA(random_state=SEED).fit(Z).explained_variance_ratio_
    cum = np.cumsum(ratio)
    table = pd.DataFrame({"component": np.arange(1, len(ratio) + 1),
                          "explained_variance_ratio": ratio, "cumulative": cum})
    needed = {t: int(np.searchsorted(cum, t) + 1) for t in thresholds}
    return table, needed, Z.shape[1]


def plot_explained_variance(table, needed, filename="pca_explained_variance.png"):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(table["component"], table["cumulative"], marker=".")
    for t, k in needed.items():
        ax.axhline(t, color="gray", ls="--", lw=0.8)
        ax.axvline(k, color="gray", ls=":", lw=0.8)
        ax.annotate(f"{t:.0%} -> {k}", (k, t), textcoords="offset points", xytext=(5, -12))
    ax.set(xlabel="Number of components", ylabel="Cumulative explained variance",
           title="PCA explained variance (training data)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close(fig)


def make_pca_regression_pipeline(model, n_components):
    inner = make_regression_pipeline(model).regressor
    steps = [("features", inner.named_steps["features"]),
             ("prep", inner.named_steps["prep"]),
             ("pca", PCA(n_components=n_components, random_state=SEED)),
             ("model", model)]
    return TransformedTargetRegressor(regressor=Pipeline(steps),
                                      func=np.log1p, inverse_func=np.expm1)


def run_pca_cv(X_train, y_train, model_name, model, n_components=None):
    """5-fold CV for one model, with (n_components) or without (None) PCA."""
    est = (make_regression_pipeline(model) if n_components is None
           else make_pca_regression_pipeline(model, n_components))
    cv = cross_validate(est, X_train, y_train, cv=_cv(), scoring=SCORING, n_jobs=-1)
    row = {"Model": model_name,
           "Features": "original" if n_components is None else f"PCA ({n_components} comps)",
           "n_components": n_components, "Fit_time_s_mean": cv["fit_time"].mean()}
    for m in SCORING:
        v = cv[f"test_{m}"]
        v = v if m == "r2" else -v
        row[f"CV_{m.upper()}_mean"], row[f"CV_{m.upper()}_std"] = v.mean(), v.std()
    return row
