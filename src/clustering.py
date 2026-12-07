"""Fixed three-component Gaussian mixture baseline for historical bookings."""

import numpy as np
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split

from src.preprocessing import get_clustering_data, load_clean_data, make_clustering_pipeline


def run_gmm_baseline():
    bookings = get_clustering_data(load_clean_data())
    training, _ = train_test_split(bookings, test_size=0.2, random_state=42)
    development, validation = train_test_split(training, test_size=0.25, random_state=42)
    model = make_clustering_pipeline(GaussianMixture(
        n_components=3, covariance_type="diag", reg_covar=1e-3,
        n_init=2, max_iter=200, random_state=42,
    ))
    model.fit(development)
    validation_features = model[:-1].transform(validation)
    labels = model.named_steps["model"].predict(validation_features)
    sample = np.random.default_rng(42).choice(
        len(labels), min(2000, len(labels)), replace=False
    )
    scores = {
        "silhouette": float(silhouette_score(validation_features[sample], labels[sample])),
        "davies_bouldin": float(davies_bouldin_score(validation_features, labels)),
    }
    return model.fit(training), scores
