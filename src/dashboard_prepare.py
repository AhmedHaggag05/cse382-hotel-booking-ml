"""Prepare the preprocessing plots and the dashboard Gaussian mixture pair."""

import argparse
from importlib import import_module

import joblib
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from src.dashboard_results import ensure_diagrams, save_atomic
from src.preprocessing import ROOT, get_clustering_data, load_clean_data, make_clustering_pipeline


def prepare_gmm():
    gmm = import_module("src.Clustering Models.Gaussian mixtures")
    gmm.train_gmm_clustering()

    # Match the reported comparison by learning the ADR cap from training data.
    bookings = get_clustering_data(load_clean_data(), cap_adr=False)
    training, _ = train_test_split(
        bookings, test_size=gmm.HOLDOUT_FRACTION, random_state=gmm.RANDOM_SEED,
    )
    with threadpool_limits(limits=2):
        baseline = make_clustering_pipeline(
            gmm._make_mixture(*gmm.BASELINE), cap_adr=True,
        ).fit(training)
    artifact = ROOT / "artifacts" / "dashboard_gmm_before.joblib"
    save_atomic(artifact, lambda file: joblib.dump(baseline, file))
    print("Saved the Gaussian mixture baseline pipeline.")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    ensure_diagrams()
    prepare_gmm()
