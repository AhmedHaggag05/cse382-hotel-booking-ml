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


TUNED = {
    "classification": "src.Classification Models.GaussianNaive-tuned0",
    "regression": "src.Regression Models.regression-tuned0",
}


def positive_integer(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return count


def main():
    parser = argparse.ArgumentParser(
        description="CSE382 City Hotel booking ML project."
    )
    commands = parser.add_subparsers(dest="command")
    baseline = commands.add_parser("baseline", help="Train an untuned model.")
    baseline.add_argument("model", choices=BASELINES)
    tuned = commands.add_parser("tuned", help="Compare tuned models on H2.")
    tuned.add_argument("task", choices=(*TUNED, "classification-fit", "clustering"))
    tuned.add_argument("--n-iter", type=positive_integer, help="Limit search candidates per supervised model.")
    tuned.add_argument("--jobs", type=positive_integer, help="Parallel workers for supervised searches (default: 2).")
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return

    if args.command == "tuned":
        if args.task == "clustering":
            if args.n_iter is not None or args.jobs is not None:
                tuned.error("clustering uses a fixed grid and does not accept --n-iter or --jobs")
            module = import_module(BASELINES["gmm"][0])
            module.train_gmm_clustering()
            return

        if args.task == "classification-fit":
            if args.n_iter is not None:
                tuned.error("classification-fit uses a fixed grid and does not accept --n-iter")
            module = import_module("src.Classification Models.XGBoost fit-tuned")
            module.run_fit_tuning(n_jobs=args.jobs or 2)
            return

        from joblib import parallel_config
        from threadpoolctl import threadpool_limits

        module = import_module(TUNED[args.task])
        with parallel_config(backend="loky", n_jobs=args.jobs or 2, inner_max_num_threads=1):
            with threadpool_limits(limits=1):
                module.run_tuned(n_iter=args.n_iter)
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
