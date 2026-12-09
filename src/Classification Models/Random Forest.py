"""Random Forest classifier for IsCanceled: baseline, tuned, PCA + RF and LDA + RF.

Run the full experiment from here
Or train only the untuned baseline:python main.py baseline random-forest

How we avoid test set leakage:
Hyperparameters are picked with RandomizedSearchCV using only the training split.
Cross validation scores also come from the training split only.
The test split is used once per model, to fill the final comparison table.
"""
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
import seaborn as sns
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.preprocessing import get_classification_split, load_clean_data, make_classification_pipeline

# Settings
RANDOM_STATE = 42
CV_FOLDS = 3
SEARCH_N_ITER = 10
SEARCH_SCORING = "roc_auc"
# PCA keeps as many components as needed to explain 95% of the variance.
PCA_VARIANCE = 0.95

PARAM_DISTRIBUTIONS = {
    "model__n_estimators": [100, 200, 300, 500],
    "model__max_depth": [None, 10, 20, 30, 40],
    "model__min_samples_split": [2, 5, 10, 20],
    "model__min_samples_leaf": [1, 2, 4, 8],
    "model__max_features": ["sqrt", "log2", 0.5],
    "model__class_weight": ["balanced", "balanced_subsample"],
}
CV_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")

TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"
ARTIFACTS_DIR = ROOT / "artifacts"


def cv_splitter():
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


# Models

def make_baseline():
    """The untuned Random Forest, using scikit-learn's default settings."""
    return make_classification_pipeline(RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))


def with_reduction(fitted_pipe, reducer):
    """Build a new pipeline with the same preprocessing and model settings, plus a reduction step.

    clone() copies only the settings, not the learned values,
    so the new pipeline is trained again from scratch on the training split.
    """
    return Pipeline([
        ("features", clone(fitted_pipe.named_steps["features"])),
        ("prep", clone(fitted_pipe.named_steps["prep"])),
        ("reduction", reducer),
        ("model", clone(fitted_pipe.named_steps["model"])),
    ])


def tune_random_forest(X_train, y_train):
    """Search the hyperparameters with RandomizedSearchCV, using the training split only."""
    pipe = make_classification_pipeline(RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=SEARCH_N_ITER,
        scoring=SEARCH_SCORING,
        cv=cv_splitter(),
        random_state=RANDOM_STATE,
        # The forest already uses every core, so the search itself runs one fit at a time.
        n_jobs=1,
        refit=True,
        verbose=1,
    )
    search.fit(X_train, y_train)
    return search


# Evaluation

def cv_scores(pipe, X_train, y_train):
    """Average and standard deviation of each metric across the CV folds of the training split."""
    res = cross_validate(clone(pipe), X_train, y_train, cv=cv_splitter(), scoring=CV_METRICS, n_jobs=1)
    out = {f"cv_{m}": float(res[f"test_{m}"].mean()) for m in CV_METRICS}
    out.update({f"cv_{m}_std": float(res[f"test_{m}"].std()) for m in CV_METRICS})
    out["cv_fit_time_s"] = float(res["fit_time"].mean())
    return out


def test_scores(pipe, X_test, y_test, name):
    """Score a model on the test split and save its confusion matrix."""
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    scores = {
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred),
        "test_recall": recall_score(y_test, y_pred),
        "test_f1": f1_score(y_test, y_pred),
        "test_roc_auc": roc_auc_score(y_test, y_prob),
        "test_pr_auc": average_precision_score(y_test, y_prob),
    }
    print(f"\n{name} test results")
    for k, v in scores.items():
        print(f"  {k}: {v:.4f}")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(f"{name} Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.savefig(FIGURES_DIR / f"rf_cm_{name.lower().replace(' ', '_').replace('+', 'plus')}.png",
                dpi=200, bbox_inches="tight")
    plt.close(fig)
    return scores


def plot_pca_variance(pca):
    """Plot the cumulative explained variance to justify how many components PCA keeps."""
    cum = np.cumsum(pca.explained_variance_ratio_)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, len(cum) + 1), cum, marker="o")
    ax.axhline(PCA_VARIANCE, color="red", linestyle="--", label=f"{PCA_VARIANCE:.0%} threshold")
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title(f"PCA: {pca.n_components_} components keep {cum[-1]:.1%} of the variance")
    ax.legend()
    fig.savefig(FIGURES_DIR / "rf_pca_explained_variance.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# Entry point used by main.py

def run_random_forest_baseline():
    """Train the untuned baseline for `python main.py baseline random-forest`.

    Returns the fitted model and its cross validation scores.
    """
    X_train, _, y_train, _ = get_classification_split(load_clean_data())
    model = make_baseline()
    scores = cv_scores(model, X_train, y_train)
    return model.fit(X_train, y_train), scores


# Full experiment

if __name__ == "__main__":
    for d in (TABLES_DIR, FIGURES_DIR, ARTIFACTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print("Loading classification split")
    X_train, X_test, y_train, y_test = get_classification_split(load_clean_data())
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Cancellation rate in train: {y_train.mean():.3f}, in test: {y_test.mean():.3f}")

    rows = []

    # Step 1: baseline
    print("\nBaseline Random Forest")
    baseline = make_baseline()
    start = time.time()
    baseline.fit(X_train, y_train)
    fit_time = time.time() - start
    rows.append({"model": "Baseline RF", "fit_time_s": fit_time,
                 **cv_scores(baseline, X_train, y_train),
                 **test_scores(baseline, X_test, y_test, "Baseline RF")})

    # Step 2: tuned model
    print("\nTuning Random Forest with RandomizedSearchCV")
    start = time.time()
    search = tune_random_forest(X_train, y_train)
    search_time = time.time() - start
    best_rf = search.best_estimator_
    print(f"Best params: {search.best_params_}")
    print(f"Best CV {SEARCH_SCORING}: {search.best_score_:.4f} (search took {search_time:.0f}s)")
    rows.append({"model": "Tuned RF", "fit_time_s": search.refit_time_,
                 **cv_scores(best_rf, X_train, y_train),
                 **test_scores(best_rf, X_test, y_test, "Tuned RF")})

    # Save the tuned model and its settings so the app can load them without retraining.
    joblib.dump(best_rf, ARTIFACTS_DIR / "rf_classifier.joblib")
    with open(ARTIFACTS_DIR / "rf_best_params.json", "w") as f:
        json.dump({"best_params": search.best_params_,
                   "best_cv_score": search.best_score_,
                   "search": "RandomizedSearchCV", "n_iter": SEARCH_N_ITER,
                   "cv_folds": CV_FOLDS, "scoring": SEARCH_SCORING,
                   "search_space": PARAM_DISTRIBUTIONS}, f, indent=2, default=str)

    # Step 3: PCA before the tuned Random Forest
    print("\nPCA + Random Forest")
    pca_rf = with_reduction(best_rf, PCA(n_components=PCA_VARIANCE, svd_solver="full",
                                         random_state=RANDOM_STATE))
    start = time.time()
    pca_rf.fit(X_train, y_train)
    fit_time = time.time() - start
    pca = pca_rf.named_steps["reduction"]
    print(f"PCA components: {pca.n_components_} "
          f"(explained variance {pca.explained_variance_ratio_.sum():.3f})")
    plot_pca_variance(pca)
    rows.append({"model": "PCA + RF", "fit_time_s": fit_time, "n_components": pca.n_components_,
                 **cv_scores(pca_rf, X_train, y_train),
                 **test_scores(pca_rf, X_test, y_test, "PCA + RF")})

    # Step 4: LDA before the tuned Random Forest.
    # The target has two classes, so LDA can produce at most one component.
    print("\nLDA + Random Forest")
    lda_rf = with_reduction(best_rf, LinearDiscriminantAnalysis(n_components=1, solver="svd"))
    start = time.time()
    lda_rf.fit(X_train, y_train)
    fit_time = time.time() - start
    rows.append({"model": "LDA + RF", "fit_time_s": fit_time, "n_components": 1,
                 **cv_scores(lda_rf, X_train, y_train),
                 **test_scores(lda_rf, X_test, y_test, "LDA + RF")})

    # Step 5: comparison table
    comparison = pd.DataFrame(rows)
    comparison.to_csv(TABLES_DIR / "rf_classification_comparison.csv", index=False)
    cols = ["model", "cv_roc_auc", "cv_f1", "test_accuracy", "test_precision", "test_recall",
            "test_f1", "test_roc_auc", "test_pr_auc", "fit_time_s"]
    print("\nComparison")
    print(comparison[cols].round(4).to_string(index=False))

    print("\nSaved table: outputs/tables/rf_classification_comparison.csv")
    print("Saved figures: outputs/figures/rf_cm_*.png and rf_pca_explained_variance.png")
    print("Saved models: artifacts/rf_classifier.joblib and artifacts/rf_best_params.json")
