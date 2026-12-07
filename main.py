"""Command-line entry point for the CSE382 project."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(
        description="CSE382 City Hotel booking ML project."
    )
    commands = parser.add_subparsers(dest="command")
    baseline = commands.add_parser("baseline", help="Train an untuned model.")
    baseline.add_argument("model", choices=("gaussian-nb", "knn", "gmm"))
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return

    import joblib
    from threadpoolctl import threadpool_limits
    from src.classification import run_gaussian_nb_baseline
    from src.clustering import run_gmm_baseline
    from src.preprocessing import ROOT
    from src.regression import run_knn_baseline

    runners = {
        "gaussian-nb": run_gaussian_nb_baseline,
        "knn": run_knn_baseline,
        "gmm": run_gmm_baseline,
    }
    with threadpool_limits(limits=2):
        model, validation_scores = runners[args.model]()

    filename = f"{args.model.replace('-', '_')}_baseline.joblib"
    path = ROOT / "artifacts" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(json.dumps({"validation": validation_scores, "artifact": str(path)}, indent=2))


if __name__ == "__main__":
    main()
