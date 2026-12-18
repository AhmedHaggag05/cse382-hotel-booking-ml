# CSE382 - City Hotel Booking Machine Learning

Python coursework project using H2.csv for ADR regression, cancellation classification, and booking clustering.

**Status:** The local dashboard covers the nine booking models with paired baseline and tuned results.

## Setup

Use Python 3.11 or newer.

```bash
git clone https://github.com/AhmedHaggag05/cse382-hotel-booking-ml.git
cd cse382-hotel-booking-ml
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --help
python main.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.
Dependencies are initial suggestions; verify and pin versions during development.

## Booking model dashboard

From the project root, with the Python environment activated, run:

```bash
python -m src.dashboard
```

Open [City Hotel Model Lab](http://127.0.0.1:8765). **Model results** shows one
baseline and one tuned comparison for each of the nine project models.

| Task | Models |
|---|---|
| Classification | Decision Tree, Gaussian Naive Bayes, Random Forest |
| Regression | K-Nearest Neighbors, Linear Regression / ElasticNet, Random Forest |
| Clustering | Gaussian Mixture, K-Means, DBSCAN |

**Preprocessing** displays the ten H2 charts. **Try a booking** runs the 18
fitted variants on the example booking or on your edited values. KNN with PCA
is the tuned KNN variant. The linear pair follows the team branch's ordinary
least squares baseline and tuned ElasticNet model.

On a fresh checkout, add `data/raw/H2.csv` and run the preparation commands
before launching the GUI. The commands fit and save the pipelines offline.

```bash
python -m src.dashboard_prepare
python -m src.dashboard_branch_models --jobs 3
python -m src.dashboard_roster_supervised
python -m src.dashboard_forest --n-iter 2 --jobs 4
python -m src.dashboard_kmeans --jobs 4
python -m src.dashboard_dbscan
```

You can limit the branch and roster-supervised commands to individual pairs
with `--model`. The merged Decision Tree and ElasticNet workflows use their
full 60- and 30-configuration searches by default. DBSCAN uses a bounded
version of its team's search and reports its actual candidate count.

Classification and regression metrics are shown with their evaluation split.
Clustering uses internal quality metrics. Existing DBSCAN results can be
imported by placing the team's `clustering_dbscan_baseline_vs_optimized.csv`
in `outputs/tables/`. DBSCAN predictions require the two fitted dashboard
artifacts, which assign bookings to the nearest fitted core point within
its radius or report noise. Until those files are supplied, the dashboard
marks the relevant results or predictions as unavailable.

## Untuned baselines

Place `H2.csv` in `data/raw/` and run:

```bash
python main.py baseline gaussian-nb
python main.py baseline knn
python main.py baseline gmm
```

Gaussian Naive Bayes uses the original preprocessed features, default variance
smoothing and default predictions. Its input omits recorded ADR and DepositType.
KNN uses five uniformly weighted neighbors and the shared ADR regression pipeline.
GMM uses three Gaussian components with diagonal covariance for historical booking
segments.

Each command prints training-validation metrics and saves its fitted baseline in
`artifacts/`. Supervised metrics use five-fold cross-validation. The GMM metrics
use a separate validation split within its training set. The 20% holdouts stay
reserved for final comparisons.

## Tuned models

With the same H2 dataset and dependencies installed, run:

```bash
python main.py tuned classification
python main.py tuned regression
python main.py tuned clustering
```

Classification compares LDA, XGBoost, and an LDA/XGBoost stack. Regression
compares PCA with KNN, histogram gradient boosting, and PCA with histogram
gradient boosting. Each command prints cross-validation results for all
candidates and held-out metrics for the selected winner.

For classification and regression, use `--n-iter 1` to try one search
configuration per candidate and `--jobs` to set the worker count.

Clustering compares 144 Gaussian mixture configurations across 2–10 components,
four covariance types, and four covariance regularization values. It selects
by validation silhouette among converged candidates with at least 1% of bookings
in each cluster, then evaluates the winner on held-out bookings. Use `--jobs`
to set the worker count (default 4). This command updates the fitted GMM and
the metrics displayed by the dashboard, and writes comparison and profile
tables and a PCA plot under `outputs/`.

## Structure

```text
.
├── README.md
├── requirements.txt
├── config.yaml
├── main.py
├── data/
│   └── raw/
├── src/
│   ├── data.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── Regression Models/
│   │   └── K-nearest-neighbors.py
│   ├── Classification Models/
│   │   └── Gaussian Naive Bayes.py
│   ├── Clustering Models/
│   │   └── Gaussian mixtures.py
│   └── evaluation.py
├── reports/
├── outputs/
│   ├── figures/
│   └── tables/
├── artifacts/
└── tests/
```

A .gitignore protects local data, environments, secrets, and fitted artifacts.
Empty directories contain .gitkeep files so they appear on GitHub.

## File responsibilities

| File | Intended responsibility |
|---|---|
| config.yaml | Shared paths, seed, target names, and future experiment settings |
| main.py | Application entry point |
| src/data.py | Dataset loading, schema checks, and reproducible splitting |
| src/preprocessing.py | Training-fitted imputation, encoding, and scaling pipelines |
| src/features.py | Task-specific feature selection and justified derived features |
| `src/Regression Models/K-nearest-neighbors.py` | KNN training and ADR evaluation |
| `src/Classification Models/Gaussian Naive Bayes.py` | Gaussian Naive Bayes training and cancellation evaluation |
| `src/Clustering Models/Gaussian mixtures.py` | Gaussian mixture training and booking segmentation |
| src/evaluation.py | Metrics, comparison tables, and figures |

## Dataset

Place the unmodified City Hotel dataset at `data/raw/H2.csv`.
Use H2 only; do not merge H1 and H2.
Verify the expected 79,330 rows and 31 source variables.

- Course-provided mirror: https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv
- Authoritative variable definitions: https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/

## Milestones

- **November 5, 2026:** repository/setup, verified data and EDA, task-specific feature/leakage decisions, reproducible split and preprocessing, one untuned experiment per task, and progress report.
- **December 11, 2026:** complete models and tuning, PCA/LDA comparisons, final evaluation, saved inference pipelines, runnable application, and final report.

Keep the final supervised test set untouched during Milestone 1 and model selection.
Fit data-dependent supervised preprocessing on training data only.
Every member should use their own GitHub account, contribute meaningfully, and understand the full workflow.

## Submission

Repository: https://github.com/AhmedHaggag05/cse382-hotel-booking-ml

Submitted commit SHA: record the milestone submission version here at submission time.

Include source, configuration, dependencies, reports, tables, figures, and reproduction commands in the milestone ZIP.
Exclude fitted pipelines/model files from the ZIP. Keep the final saved artifacts locally for the discussion.
