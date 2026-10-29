# CSE382 - City Hotel Booking Machine Learning

Python coursework project using H2.csv for ADR regression, cancellation classification, and booking clustering.

**Status:** starter structure only. The data processing, models, evaluation, and final application still need implementation.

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
The entry point currently displays scaffold status only. Training and inference commands will be added as implemented.
Dependencies are initial suggestions; verify and pin versions during development.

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
│   ├── regression.py
│   ├── classification.py
│   ├── clustering.py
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
| src/regression.py | ADR regression training and model comparison |
| src/classification.py | IsCanceled classification training and model comparison |
| src/clustering.py | Unsupervised segmentation, parameter search, and interpretation |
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
