"""Untuned five-neighbor baseline for predicting average daily rate."""

from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import FunctionTransformer
import numpy as np

from src.preprocessing import get_regression_split, load_clean_data, make_regression_pipeline


def run_knn_baseline():
    X_train, _, y_train, _ = get_regression_split(load_clean_data())
    model = make_regression_pipeline(
        KNeighborsRegressor(n_neighbors=5, weights="uniform", algorithm="brute")
    )
    model.regressor.steps.insert(-1, ("contiguous", FunctionTransformer(np.ascontiguousarray)))
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    metrics = {
        "mae": "neg_mean_absolute_error",
        "mse": "neg_mean_squared_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }
    cv_scores = cross_validate(model, X_train, y_train, cv=cv, scoring=metrics, error_score="raise")
    scores = {
        metric: float(cv_scores[f"test_{metric}"].mean()) * (-1 if scorer.startswith("neg_") else 1)
        for metric, scorer in metrics.items()
    }
    return model.fit(X_train, y_train), scores
