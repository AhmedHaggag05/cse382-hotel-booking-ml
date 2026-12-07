"""Untuned Gaussian Naive Bayes baseline for predicting cancellations."""

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB

from src.preprocessing import get_classification_split, load_clean_data, make_classification_pipeline


def run_gaussian_nb_baseline():
    X_train, _, y_train, _ = get_classification_split(load_clean_data())
    X_train = X_train.drop(columns=["ADR", "DepositType"])
    model = make_classification_pipeline(
        GaussianNB(), include_adr=False, include_deposit_type=False
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    metrics = ("accuracy", "precision", "recall", "f1", "roc_auc")
    cv_scores = cross_validate(model, X_train, y_train, cv=cv, scoring=metrics, error_score="raise")
    scores = {metric: float(cv_scores[f"test_{metric}"].mean()) for metric in metrics}
    return model.fit(X_train, y_train), scores
