import json
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

import src.preprocessing as pre

ROOT = Path(__file__).resolve().parent.parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"

SEED = 42
CV_FOLDS = 5

# Search space (optimisation metric: ROC-AUC, 5-fold stratified CV on the training set).
PARAM_DIST = {
    "model__max_depth": [3, 5, 8, 10, 15, 20, 30, None],
    "model__min_samples_leaf": [1, 5, 10, 20, 50, 100],
    "model__min_samples_split": [2, 10, 20, 50, 100],
    "model__criterion": ["gini", "entropy"],
    "model__ccp_alpha": [0.0, 1e-5, 1e-4, 1e-3],
    "model__class_weight": [None, "balanced"],
    "prep__cat_high__onehot__min_frequency": [50, 200],
}

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}

# Dimensionality-reduction options explored in stage 3.
# LDA on a binary target gives at most 1 component (n_classes - 1).
REDUCERS = {
    "pca90": lambda: [("pca", PCA(n_components=0.90, svd_solver="full", random_state=SEED))],
    "pca95": lambda: [("pca", PCA(n_components=0.95, svd_solver="full", random_state=SEED))],
    "pca99": lambda: [("pca", PCA(n_components=0.99, svd_solver="full", random_state=SEED))],
    "lda_svd": lambda: [("lda", LinearDiscriminantAnalysis(solver="svd"))],
    "lda_shrinkage": lambda: [("lda", LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto"))],
    "pca95_lda": lambda: [("pca", PCA(n_components=0.95, svd_solver="full", random_state=SEED)),
                          ("lda", LinearDiscriminantAnalysis(solver="svd"))],
}


def _make_dirs():
    for d in (ARTIFACTS_DIR, TABLES_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _cv():
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)


# --------------------------------------------------------------------------
# Pipelines (built on top of the project's make_classification_pipeline)
# --------------------------------------------------------------------------
def _base_pipeline(model, scale, drop_adr):
    """features -> prep -> model. drop_adr removes ADR from the numeric features."""
    cfg = pre.Configuration["classification"]
    saved = cfg["num_log"]
    try:
        if drop_adr:
            cfg["num_log"] = [c for c in saved if c != "ADR"]
        return pre.make_classification_pipeline(model, scale=scale)
    finally:
        cfg["num_log"] = saved


def build_pipeline(model, reducer=None, drop_adr=False):
    """reducer: None or a key of REDUCERS. PCA/LDA need scaled inputs, trees do not."""
    base = _base_pipeline(model, scale=reducer is not None, drop_adr=drop_adr)
    if reducer is None:
        return base
    return Pipeline(base.steps[:2] + REDUCERS[reducer]() + [("model", model)])


def new_tree():
    return DecisionTreeClassifier(random_state=SEED)


# --------------------------------------------------------------------------
# Metrics / CV helpers
# --------------------------------------------------------------------------
def cv_row(label, pipe, X, y, train_scores=False):
    cv = cross_validate(pipe, X, y, cv=_cv(), scoring=SCORING, n_jobs=-1,
                        return_train_score=train_scores)
    row = {"Model": label, "Fit_time_s_mean": cv["fit_time"].mean()}
    for m in SCORING:
        row[f"CV_{m.upper()}_mean"] = cv[f"test_{m}"].mean()
        row[f"CV_{m.upper()}_std"] = cv[f"test_{m}"].std()
        if train_scores:
            row[f"Train_{m.upper()}_mean"] = cv[f"train_{m}"].mean()
    return row


def evaluate_on_test(model, X_test, y_test):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {"Test_ACCURACY": accuracy_score(y_test, pred),
            "Test_PRECISION": precision_score(y_test, pred),
            "Test_RECALL": recall_score(y_test, pred),
            "Test_F1": f1_score(y_test, pred),
            "Test_ROC_AUC": roc_auc_score(y_test, proba),
            "Test_PR_AUC": average_precision_score(y_test, proba),
            "Test_TN": tn, "Test_FP": fp, "Test_FN": fn, "Test_TP": tp}


def plot_test_diagnostics(model, X_test, y_test, tag):
    _make_dirs()
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, colorbar=False)
    ax.set_title(f"{tag}: confusion matrix (test)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"classification_{tag}_confusion_matrix.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    RocCurveDisplay.from_predictions(y_test, proba, ax=ax[0])
    PrecisionRecallDisplay.from_predictions(y_test, proba, ax=ax[1])
    ax[0].set_title(f"{tag}: ROC (test)")
    ax[1].set_title(f"{tag}: precision-recall (test)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"classification_{tag}_roc_pr.png", dpi=300)
    plt.close(fig)


def plot_tree_views(model, tag, top=15):
    """Feature importances + a shallow view of the tree (only when no PCA/LDA is used)."""
    if "pca" in model.named_steps or "lda" in model.named_steps:
        return
    _make_dirs()
    names = model.named_steps["prep"].get_feature_names_out()
    tree = model.named_steps["model"]
    imp = pd.Series(tree.feature_importances_, index=names).sort_values(ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(8, 5))
    imp[::-1].plot(kind="barh", ax=ax)
    ax.set_title(f"{tag}: top {top} feature importances")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"classification_{tag}_feature_importance.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(tree, max_depth=3, feature_names=list(names), class_names=["Not canceled", "Canceled"],
              filled=True, fontsize=7, ax=ax)
    fig.savefig(FIGURES_DIR / f"classification_{tag}_tree_top3_levels.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Stage 1: baseline (+ ADR check)
# --------------------------------------------------------------------------
def run_baseline(X_train, y_train, drop_adr=False):
    pipe = build_pipeline(new_tree(), None, drop_adr)
    row = cv_row("DecisionTree (baseline)", pipe, X_train, y_train, train_scores=True)
    t0 = time.time()
    pipe.fit(X_train, y_train)
    return pipe, row, time.time() - t0


def adr_check(X_train, y_train):
    """Leakage-audit evidence: baseline CV with ADR kept vs dropped (training data only)."""
    rows = []
    for drop in (False, True):
        pipe = build_pipeline(new_tree(), None, drop)
        rows.append(cv_row(f"baseline tree, ADR {'DROPPED' if drop else 'kept'}",
                           pipe, X_train, y_train, train_scores=True))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Stage 2: tuning
# --------------------------------------------------------------------------
def run_tuning(X_train, y_train, drop_adr=False, reducer=None, n_iter=60):
    gs = RandomizedSearchCV(build_pipeline(new_tree(), reducer, drop_adr), PARAM_DIST,
                            n_iter=n_iter, scoring=SCORING, refit="roc_auc", cv=_cv(),
                            n_jobs=-1, random_state=SEED, verbose=1)
    t0 = time.time()
    gs.fit(X_train, y_train)          # includes the refit on the full training set
    elapsed = time.time() - t0
    i, res = gs.best_index_, gs.cv_results_
    row = {"Fit_time_s_mean": res["mean_fit_time"][i]}
    for m in SCORING:
        row[f"CV_{m.upper()}_mean"] = res[f"mean_test_{m}"][i]
        row[f"CV_{m.upper()}_std"] = res[f"std_test_{m}"][i]
    return gs, row, elapsed


def _save_table(rows, filename):
    _make_dirs()
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / filename, index=False)
    return df


def run_decision_tree(Xc_train, Xc_test, yc_train, yc_test, drop_adr=False, n_iter=60):
    """Stages 1 + 2: baseline vs tuned, with the test set evaluated once for each."""
    _make_dirs()
    base_model, base_row, base_time = run_baseline(Xc_train, yc_train, drop_adr)
    gs, tuned_row, tuned_time = run_tuning(Xc_train, yc_train, drop_adr, None, n_iter)
    print("Best params:", gs.best_params_)

    rows = []
    for label, tag, model, cv, t in [("DecisionTree (baseline)", "dt_baseline", base_model, base_row, base_time),
                                     ("DecisionTree (tuned)", "dt_tuned", gs.best_estimator_, tuned_row, tuned_time)]:
        rows.append({**cv, "Model": label, **evaluate_on_test(model, Xc_test, yc_test),
                     "Train_time_s": round(t, 2), "ADR_dropped": drop_adr})
        plot_test_diagnostics(model, Xc_test, yc_test, tag)
        plot_tree_views(model, tag)

    results = _save_table(rows, "classification_decision_tree_results.csv")
    pd.DataFrame(gs.cv_results_).to_csv(TABLES_DIR / "classification_dt_search_results.csv", index=False)
    with open(TABLES_DIR / "classification_dt_best_params.json", "w") as f:
        json.dump({"best_params": gs.best_params_, "param_distributions": PARAM_DIST, "n_iter": n_iter,
                   "optimisation_metric": "ROC-AUC", "cv_folds": CV_FOLDS, "seed": SEED,
                   "ADR_dropped": drop_adr}, f, indent=2, default=str)
    joblib.dump(base_model, ARTIFACTS_DIR / "classification_dt_baseline.joblib")
    joblib.dump(gs.best_estimator_, ARTIFACTS_DIR / "classification_dt_tuned.joblib")
    return {"results": results, "gs": gs, "baseline": base_model, "tuned": gs.best_estimator_}


# --------------------------------------------------------------------------
# Stage 3: PCA / LDA exploration, then use the winner
# --------------------------------------------------------------------------
def explained_variance(X_train, drop_adr=False, thresholds=(0.90, 0.95, 0.99)):
    """Full PCA on the scaled, encoded training features (fitted on training data only)."""
    pipe = _base_pipeline(new_tree(), scale=True, drop_adr=drop_adr)
    Z = Pipeline(pipe.steps[:2]).fit_transform(X_train)
    ratio = PCA(random_state=SEED).fit(Z).explained_variance_ratio_
    cum = np.cumsum(ratio)
    table = pd.DataFrame({"component": np.arange(1, len(ratio) + 1),
                          "explained_variance_ratio": ratio, "cumulative": cum})
    needed = {t: int(np.searchsorted(cum, t) + 1) for t in thresholds}
    return table, needed, Z.shape[1]


def plot_explained_variance(table, needed, filename="classification_pca_explained_variance.png"):
    _make_dirs()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(table["component"], table["cumulative"], marker=".")
    for t, k in needed.items():
        ax.axhline(t, color="gray", ls="--", lw=0.8)
        ax.axvline(k, color="gray", ls=":", lw=0.8)
        ax.annotate(f"{t:.0%} -> {k}", (k, t), textcoords="offset points", xytext=(5, -12))
    ax.set(xlabel="Number of components", ylabel="Cumulative explained variance",
           title="PCA explained variance (training data, classification features)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close(fig)


def explore_reducers(X_train, y_train, best_params, drop_adr=False, reducers=None):
    """CV on the TRAINING set only: original features vs each PCA / LDA option, using the
    tuned tree settings for a fair comparison. Sorted by CV ROC-AUC (the tuning metric)."""
    reducers = [None] + list(reducers if reducers is not None else REDUCERS)
    rows = []
    for r in reducers:
        pipe = build_pipeline(new_tree(), r, drop_adr).set_params(**best_params)
        row = cv_row(f"tuned tree + {r or 'original features'}", pipe, X_train, y_train)
        fitted = pipe.fit(X_train, y_train)
        row["Reducer"] = r or "original"
        row["n_features_into_tree"] = fitted[:-1].transform(X_train.iloc[:200]).shape[1]
        rows.append(row)
    cols = ["Model", "Reducer", "n_features_into_tree", "CV_ROC_AUC_mean", "CV_ROC_AUC_std",
            "CV_PR_AUC_mean", "CV_F1_mean", "CV_ACCURACY_mean", "CV_PRECISION_mean",
            "CV_RECALL_mean", "Fit_time_s_mean"]
    out = pd.DataFrame(rows)[cols].sort_values("CV_ROC_AUC_mean", ascending=False).reset_index(drop=True)
    _make_dirs()
    out.to_csv(TABLES_DIR / "classification_dt_reducer_exploration.csv", index=False)
    return out


def run_with_reducer(Xc_train, Xc_test, yc_train, yc_test, reducer, drop_adr=False, n_iter=60):
    """Use the chosen reducer: re-tune the tree on top of it and evaluate on the test set once."""
    _make_dirs()
    gs, row, t = run_tuning(Xc_train, yc_train, drop_adr, reducer, n_iter)
    print("Best params:", gs.best_params_)
    model = gs.best_estimator_
    label = f"DecisionTree (tuned) + {reducer}"
    result = {**row, "Model": label, **evaluate_on_test(model, Xc_test, yc_test),
              "Train_time_s": round(t, 2), "ADR_dropped": drop_adr}
    plot_test_diagnostics(model, Xc_test, yc_test, f"dt_{reducer}")
    results = _save_table([result], f"classification_dt_{reducer}_results.csv")
    joblib.dump(model, ARTIFACTS_DIR / f"classification_dt_{reducer}.joblib")
    return {"results": results, "gs": gs, "model": model}