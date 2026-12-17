import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

# Import preprocessing tools from preprocessing file
from src.preprocessing import (
    Configuration,
    cat_block,
    engineer_features,
    get_regression_split,
    load_clean_data,
    make_regression_pipeline,
    num_block,
)

# Global settings
ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = ROOT / "artifacts"
BEST_PARAMS_PATH = ARTIFACTS_DIR / "rf_best_params.json"

N_TREES_FINAL = 300
N_TREES_SEARCH = 100
SEARCH_SAMPLE_SIZE = 20000
SEARCH_N_ITER = 12
SEARCH_FOLDS = 3
RANDOM_STATE = 42
PCA_VARIANCE = 0.99

# Load data and splits globally for the script
print("Loading and preparing data splits")
df = load_clean_data()
Xr_train, Xr_test, yr_train, yr_test = get_regression_split(df)
print(f"Train: {Xr_train.shape}, Test: {Xr_test.shape}")
print(f"ADR train range: {yr_train.min():.2f} to {yr_train.max():.2f}\n")


def make_regression_pipeline_pca(model, n_components=0.95, scale=True):
    """Create a regression pipeline incorporating PCA right after preprocessing."""
    c = Configuration["regression"]
    prep = ColumnTransformer(
        [
            ("num_log", num_block(True, scale), c["num_log"]),
            ("num_plain", num_block(False, scale), c["num_plain"]),
            ("binary", "passthrough", c["binary"]),
            ("cat_low", cat_block(False), c["category_low"]),
            ("cat_high", cat_block(True), c["category_high"]),
        ],
        remainder="drop",
    )

    pipe = Pipeline(
        [
            ("features", FunctionTransformer(engineer_features)),
            ("prep", prep),
            ("pca", PCA(n_components=n_components, random_state=RANDOM_STATE)),
            ("model", model),
        ]
    )
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def baseline_random_forest():
    print("--- Training Baseline Random Forest Regressor ---")
    start = time.time()

    rf_baseline = RandomForestRegressor(
        random_state=RANDOM_STATE,  # fixed seed for reproducibility
        n_jobs=-1,
    )

    rf_pipeline = make_regression_pipeline(rf_baseline, scale=True)

    print("Running 5-fold shuffled cross-validation on training data...")
    cv_strategy = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    cv_scores = cross_val_score(
        rf_pipeline, Xr_train, yr_train, cv=cv_strategy, scoring="r2", n_jobs=1
    )
    print(f"CV R² Scores: {cv_scores}")
    print(f"Mean CV R²  : {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    rf_pipeline.fit(Xr_train, yr_train)
    y_pred = rf_pipeline.predict(Xr_test)

    mae = mean_absolute_error(yr_test, y_pred)
    rmse = np.sqrt(mean_squared_error(yr_test, y_pred))
    r2 = r2_score(yr_test, y_pred)

    print("\n--- Baseline Random Forest Test-Set Performance ---")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}  (RMSE/MAE = {rmse / mae:.2f})")
    print(f"R²   : {r2:.4f}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = ARTIFACTS_DIR / "rf_regression_baseline.pkl"

    joblib.dump(rf_pipeline, artifact_path)
    print(f"\nBaseline model artifact saved successfully to {artifact_path}")
    print(f"Baseline finished in {(time.time() - start) / 60:.1f} min\n")


def pca_random_forest_baseline():
    print("--- Training PCA-Enhanced Baseline Random Forest (Vanilla Parameters) ---")
    start = time.time()
    if PCA_VARIANCE is None:
        variance_label = "all components (rotation only, no variance dropped)"
    else:
        variance_label = f"{PCA_VARIANCE:.0%} of the variance"
    print(f"PCA keeps {variance_label}")

    rf_pca_baseline = RandomForestRegressor(
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    pca_pipeline = make_regression_pipeline_pca(
        rf_pca_baseline, n_components=PCA_VARIANCE, scale=True
    )

    print("Running 5-fold shuffled cross-validation for PCA baseline model...")
    cv_strategy = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    cv_scores = cross_val_score(
        pca_pipeline, Xr_train, yr_train, cv=cv_strategy, scoring="r2", n_jobs=1
    )
    print(f"PCA Baseline CV R² Scores: {cv_scores}")
    print(f"Mean PCA Baseline CV R²  : {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    print("\nFitting PCA pipeline on full training data...")
    pca_pipeline.fit(Xr_train, yr_train)

    fitted_pca = pca_pipeline.regressor_.named_steps["pca"]
    print(
        f"PCA selected {fitted_pca.n_components_} components "
        f"({fitted_pca.explained_variance_ratio_.sum():.2%} of the variance)."
    )

    y_pred = pca_pipeline.predict(Xr_test)

    mae = mean_absolute_error(yr_test, y_pred)
    rmse = np.sqrt(mean_squared_error(yr_test, y_pred))
    r2 = r2_score(yr_test, y_pred)

    print("\n--- PCA Baseline Random Forest Test-Set Performance ---")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}  (RMSE/MAE = {rmse / mae:.2f})")
    print(f"R²   : {r2:.4f}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = ARTIFACTS_DIR / "rf_regression_pca_baseline.pkl"

    joblib.dump(pca_pipeline, artifact_path)
    print(f"\nPCA baseline model artifact saved successfully to {artifact_path}")
    print(f"Finished in {(time.time() - start) / 60:.1f} min\n")


def tuned_random_forest():
    print("--- Starting Hyperparameter Tuning (Standard Pipeline) ---")
    start = time.time()

    rf_base = RandomForestRegressor(
        n_estimators=N_TREES_SEARCH, random_state=RANDOM_STATE, n_jobs=-1
    )

    rf_pipeline = make_regression_pipeline(rf_base, scale=True)

    param_distributions = {
        "regressor__model__max_depth": [None, 15, 20, 25],
        "regressor__model__min_samples_split": [2, 5, 10, 20],
        "regressor__model__min_samples_leaf": [1, 2, 5],
        "regressor__model__max_features": ["sqrt", 0.8, 1.0],
    }

    cv_strategy = KFold(n_splits=SEARCH_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    random_search = RandomizedSearchCV(
        estimator=rf_pipeline,
        param_distributions=param_distributions,
        n_iter=SEARCH_N_ITER,
        cv=cv_strategy,
        scoring="r2",
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=2,
        refit=False,
    )

    print(f"Sampling {SEARCH_SAMPLE_SIZE:,} rows for rapid hyperparameter search...")
    Xr_train_sample = Xr_train.sample(n=SEARCH_SAMPLE_SIZE, random_state=RANDOM_STATE)
    yr_train_sample = yr_train.loc[Xr_train_sample.index]

    print("\nRunning RandomizedSearchCV...")
    random_search.fit(Xr_train_sample, yr_train_sample)

    print("\n--- Tuning Complete ---")
    print(f"Best Parameters Found:\n{random_search.best_params_}")
    print(f"Best CV R² (on the sample): {random_search.best_score_:.4f}")

    best_params = random_search.best_params_
    cleaned_params = {
        k.replace("regressor__model__", ""): v for k, v in best_params.items()
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with BEST_PARAMS_PATH.open("w", encoding="utf-8") as f:
        json.dump(cleaned_params, f, indent=2)
    print(f"Saved best tuned parameters to {BEST_PARAMS_PATH}")

    final_tuned_rf = RandomForestRegressor(
        n_estimators=N_TREES_FINAL, random_state=RANDOM_STATE, n_jobs=-1, **cleaned_params
    )
    final_pipeline = make_regression_pipeline(final_tuned_rf, scale=True)

    print("\nRunning 5-fold shuffled cross-validation for the tuned model...")
    cv_strategy_final = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(
        final_pipeline, Xr_train, yr_train, cv=cv_strategy_final, scoring="r2", n_jobs=1
    )
    print(f"Tuned CV R² Scores: {cv_scores}")
    print(f"Mean Tuned CV R²  : {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    print("\nTraining final model with best parameters on the FULL dataset...")
    final_pipeline.fit(Xr_train, yr_train)

    y_pred = final_pipeline.predict(Xr_test)
    mae = mean_absolute_error(yr_test, y_pred)
    rmse = np.sqrt(mean_squared_error(yr_test, y_pred))
    r2 = r2_score(yr_test, y_pred)

    print("\n--- Tuned Random Forest Test-Set Performance ---")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}  (RMSE/MAE = {rmse / mae:.2f})")
    print(f"R²   : {r2:.4f}")

    artifact_path = ARTIFACTS_DIR / "rf_regression_tuned.pkl"

    joblib.dump(final_pipeline, artifact_path)
    print(f"\nTuned model artifact saved successfully to {artifact_path}")
    print(f"Tuning + final training finished in {(time.time() - start) / 60:.1f} min\n")
    return cleaned_params


def pca_random_forest_pretrained(tuned_params=None):
    print("--- Training PCA-Enhanced Random Forest (Tuned Parameters) ---")
    start = time.time()
    if PCA_VARIANCE is None:
        variance_label = "all components (rotation only, no variance dropped)"
    else:
        variance_label = f"{PCA_VARIANCE:.0%} of the variance"
    print(f"PCA keeps {variance_label}")

    if tuned_params is None:
        if BEST_PARAMS_PATH.exists():
            with BEST_PARAMS_PATH.open("r", encoding="utf-8") as f:
                tuned_params = json.load(f)
            print(f"Loaded tuned parameters from {BEST_PARAMS_PATH}: {tuned_params}")
        else:
            raise ValueError(
                f"No tuned_params passed and {BEST_PARAMS_PATH} not found. "
                "Run tuned_random_forest() first or pass tuned_params explicitly."
            )

    rf_pca_model = RandomForestRegressor(
        n_estimators=N_TREES_FINAL,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **tuned_params,
    )

    pca_pipeline = make_regression_pipeline_pca(
        rf_pca_model, n_components=PCA_VARIANCE, scale=True
    )

    print("Running 5-fold shuffled cross-validation for PCA tuned model...")
    cv_strategy = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    cv_scores = cross_val_score(
        pca_pipeline, Xr_train, yr_train, cv=cv_strategy, scoring="r2", n_jobs=1
    )
    print(f"PCA Tuned CV R² Scores: {cv_scores}")
    print(f"Mean PCA Tuned CV R²  : {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    print("\nFitting PCA pipeline on full training data...")
    pca_pipeline.fit(Xr_train, yr_train)

    fitted_pca = pca_pipeline.regressor_.named_steps["pca"]
    print(
        f"PCA selected {fitted_pca.n_components_} components "
        f"({fitted_pca.explained_variance_ratio_.sum():.2%} of the variance)."
    )

    y_pred = pca_pipeline.predict(Xr_test)

    mae = mean_absolute_error(yr_test, y_pred)
    rmse = np.sqrt(mean_squared_error(yr_test, y_pred))
    r2 = r2_score(yr_test, y_pred)

    print("\n--- PCA Tuned Random Forest Test-Set Performance ---")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}  (RMSE/MAE = {rmse / mae:.2f})")
    print(f"R²   : {r2:.4f}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = ARTIFACTS_DIR / "rf_regression_pca_tuned.pkl"

    joblib.dump(pca_pipeline, artifact_path)
    print(f"\nPCA tuned model artifact saved successfully to {artifact_path}")
    print(f"Finished in {(time.time() - start) / 60:.1f} min\n")


if __name__ == "__main__":
    baseline_random_forest()
    pca_random_forest_baseline()
    best_tuned_params = tuned_random_forest()
    pca_random_forest_pretrained(best_tuned_params)