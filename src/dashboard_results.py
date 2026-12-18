"""Load observed experiment metrics and the existing H2 preprocessing plots."""

import csv
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.dashboard_roster import MODEL_SPECS

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"

DIAGRAMS = (
    ("01_canceled_vs_not_canceled.png", "Cancellation outcomes", "Number of canceled and non-canceled bookings."),
    ("02_adr_distribution.png", "ADR distribution", "Distribution of recorded average daily rates."),
    ("03_numeric_histograms.png", "Numeric feature distributions", "Histograms of the numeric columns after shared cleaning."),
    ("04_outliers.png", "Outlier checks", "Box plots for ADR, lead time, and weeknight stays."),
    ("05_cancellation_rate_by_deposit_type.png", "Cancellations by deposit type", "Share of bookings canceled within each deposit category."),
    ("06_average_adr_by_month.png", "Average ADR by month", "Average daily rate by arrival month."),
    ("07_cancellation_rate_by_month.png", "Cancellations by month", "Share of bookings canceled by arrival month."),
    ("08_lead_time_vs_cancellation.png", "Lead time by cancellation status", "Comparison of days booked in advance by outcome."),
    ("09_top_10_countries.png", "Most common booking countries", "Booking counts for the ten most common countries."),
    ("10_correlation_heatmap.png", "Numeric correlations", "Pairwise correlations between numeric columns in the cleaned dataset."),
)

CLASSIFICATION_METRICS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "ROC AUC",
    "average_precision": "Average precision",
}
REGRESSION_METRICS = {"mae": "MAE", "mse": "MSE", "rmse": "RMSE", "r2": "R²"}
CLUSTERING_METRICS = {
    "silhouette": "Silhouette",
    "davies_bouldin": "Davies–Bouldin",
    "mean_log_likelihood": "Mean log likelihood",
    "min_cluster_share": "Smallest cluster share",
}


def save_atomic(path, write_file):
    """Publish a generated file after its contents have been written successfully."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temporary:
            write_file(temporary)
        Path(temporary.name).replace(path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def _load_json(filename, default):
    try:
        with (TABLES_DIR / filename).open(encoding="utf-8") as report:
            return json.load(report)
    except FileNotFoundError:
        return default


def _metrics(row, labels, prefix="", suffix=""):
    metrics = {}
    for key, label in labels.items():
        value = row.get(f"{prefix}{key}{suffix}")
        if value in (None, ""):
            continue
        value = float(value)
        if isfinite(value):
            metrics[label] = value
    return metrics


def _gmm():
    summary = _load_json("gmm_clustering_summary.json", {})
    baseline = summary.get("baseline", {})
    selected = summary.get("selected", {})
    after_label = ""
    if selected:
        covariance = selected["covariance_type"]
        covariance_name = "diagonal" if covariance == "diag" else covariance
        after_label = f"{selected['n_components']} components · {covariance_name} covariance"
        if "reg_covar" in selected:
            after_label += f" · regularization {selected['reg_covar']:g}"
    return {
        "id": "gmm",
        "name": "Gaussian Mixture Model",
        "task": "Clustering",
        "evaluation": "Development validation split, with silhouette measured on a fixed 2,000-booking sample",
        "before_label": "3 components · diagonal covariance · regularization 0.001",
        "after_label": after_label,
        "search_configurations": summary.get("search_configurations"),
        "before": _metrics(baseline, CLUSTERING_METRICS, "validation_"),
        "after": _metrics(selected, CLUSTERING_METRICS, "validation_"),
        "holdout": _metrics(summary.get("holdout_metrics", {}), CLUSTERING_METRICS),
    }


def _dbscan():
    """Use the team's existing DBSCAN comparison export when available."""
    path = TABLES_DIR / "clustering_dbscan_baseline_vs_optimized.csv"
    if not path.is_file():
        return {
            "evaluation": "Awaiting the team's exported DBSCAN results and fitted prediction artifacts.",
            "before": {},
            "after": {},
        }

    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = {row["Stage"]: row for row in csv.DictReader(source)}

    def metrics(row):
        values = _metrics(row, {
            "silhouette": "Silhouette",
            "davies_bouldin": "Davies–Bouldin",
            "noise_pct": "Noise share",
            "n_clusters": "Number of clusters",
            "largest_cluster_pct": "Largest cluster share",
        })
        for share in ("Noise share", "Largest cluster share"):
            if share in values:
                values[share] /= 100
        return values

    def settings(row):
        if not row:
            return ""
        return f"eps={row['eps']} · min_samples={row['min_samples']} · {row['Metric']}"

    baseline = rows.get("baseline", {})
    optimized = rows.get("optimized", {})
    return {
        "evaluation": (
            "Team's cleaned-H2 comparison. Silhouette excludes noise and uses the selected "
            "distance metric for each variant. Largest cluster share is among assigned bookings."
        ),
        "before_label": settings(baseline),
        "after_label": settings(optimized),
        "before": metrics(baseline),
        "after": metrics(optimized),
    }


def load_comparisons():
    """Read one comparison per roster entry without importing fitted models."""
    existing = {row["id"]: row for row in _load_json("dashboard_forest_comparisons.json", [])}
    existing["gmm"] = _gmm()
    existing["dbscan"] = _dbscan()
    comparisons = []
    for model_id, name, task, _, _ in MODEL_SPECS:
        report = _load_json(f"dashboard_roster_{model_id}.json", None)
        if not isinstance(report, dict) or report.get("id") != model_id:
            report = existing.get(model_id, {})
        comparisons.append({
            "before": {},
            "after": {},
            "evaluation": "",
            **report,
            "id": model_id,
            "name": name,
            "task": task,
        })
    return comparisons


def load_diagrams():
    """Return the preprocessing plot metadata and paths for files that exist."""
    return [
        {"title": title, "path": path, "description": description}
        for filename, title, description in DIAGRAMS
        if (path := FIGURES_DIR / filename).is_file()
    ]


def ensure_diagrams():
    """Generate the project's H2 plots when one or more files are absent."""
    available = load_diagrams()
    if len(available) == len(DIAGRAMS):
        return available

    from src.preprocessing import load_clean_data, run_eda

    run_eda(load_clean_data())
    return load_diagrams()
