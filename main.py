"""Command-line entry point for the CSE382 project."""

import argparse
import json
from importlib import import_module


BASELINES = {
    "gaussian-nb": ("src.Classification Models.Gaussian Naive Bayes", "run_gaussian_nb_baseline"),
    "random-forest": ("src.Classification Models.Random Forest", "run_random_forest_baseline"),
    "knn": ("src.Regression Models.K-nearest-neighbors", "run_knn_baseline"),
    "gmm": ("src.Clustering Models.Gaussian mixtures", "run_gmm_baseline"),
}


def main():
    parser = argparse.ArgumentParser(
        description="CSE382 City Hotel booking ML project."
    )
    commands = parser.add_subparsers(dest="command")
    baseline = commands.add_parser("baseline", help="Train an untuned model.")
    baseline.add_argument("model", choices=BASELINES)
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return

    import joblib
    from threadpoolctl import threadpool_limits
    from src.preprocessing import ROOT

    module_name, function_name = BASELINES[args.model]
    run_baseline = getattr(import_module(module_name), function_name)
    with threadpool_limits(limits=2):
        model, validation_scores = run_baseline()

    filename = f"{args.model.replace('-', '_')}_baseline.joblib"
    path = ROOT / "artifacts" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(json.dumps({"validation": validation_scores, "artifact": str(path)}, indent=2))


if __name__ == "__main__":
    main()
