# CSE382 — City Hotel Booking Machine Learning

End-to-end Python machine learning project on the City Hotel booking demand dataset (`H2.csv`) covering **ADR regression**, **booking cancellation classification**, **unsupervised booking clustering**, and a local interactive web application (**City Hotel Model Lab**) that serves all nine models from saved pipelines.

**Course:** Introduction to Machine Learning (CSE382)  
**Repository:** https://github.com/AhmedHaggag05/cse382-hotel-booking-ml

---

## Project Overview

All tasks share a unified cleaning, feature engineering, and leakage-controlled preprocessing layer (`src/preprocessing.py`), paired baseline-vs-tuned experiments across nine models (18 fitted variants), and a local browser dashboard (`src/dashboard.py`) for comparing results, inspecting EDA charts, and running live booking predictions without retraining.

### Nine-Model Roster

| Task | Target / Goal | Models (Baseline vs. Tuned) |
|---|---|---|
| **Classification** | `IsCanceled` (binary) | Decision Tree, Gaussian Naive Bayes, Random Forest *(plus standalone LDA / XGBoost / Stacking comparison)* |
| **Regression** | `ADR` (Average Daily Rate) | K-Nearest Neighbors (tuned with PCA), Linear Regression / ElasticNet, Random Forest *(plus standalone HistGradientBoosting / PCA comparisons)* |
| **Clustering** | Unsupervised booking segments | Gaussian Mixture Model (GMM), K-Means, DBSCAN |

---

## Dataset & Preprocessing Summary

Place the unmodified City Hotel dataset at `data/raw/H2.csv` (use `H2.csv` only; do not merge with `H1.csv`).

- **Course-provided mirror:** https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv
- **Authoritative variable definitions:** António, de Almeida, and Nunes, *Data in Brief*, Vol. 22, 2019 — https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/

### Cleaning & Splits (`src/preprocessing.py`, `random_state=42`)

1. **Raw dataset:** 79,330 rows, 31 source columns.
2. **Cleaning (`load_clean_data`):** strips trailing whitespace in categorical columns, normalizes literal `'NULL'` tokens to `NaN`, parses `ReservationStatusDate`, drops exact duplicate rows (`25,902` removed → `53,428` rows), and removes zero-guest records where `Adults + Children + Babies == 0` (`154` removed → **`53,274` cleaned bookings**).
3. **Feature engineering & leakage control:** uses booking-time attributes only (excluding post-booking status/outcome fields). Derived features include `TotalNights`, `TotalGuests`, `ArrivalDayOfWeek`, `HasCompany`, and `HasKids`. All imputers, scalers, encoders, target transforms, and caps are fitted inside scikit-learn pipelines on training data only.
4. **Task-specific splits:**
   - **Classification (`IsCanceled`):** 80/20 stratified split (`42,619` train / `10,655` holdout; ~30.10% canceled). Gaussian Naive Bayes excludes `ADR` and `DepositType`.
   - **Regression (`ADR`):** filtered to `0 < ADR < 5,000` (`52,320` eligible bookings), 80/20 split (`41,856` train / `10,464` holdout), with `log1p`/`expm1` target transformation via `TransformedTargetRegressor`.
   - **Clustering:** `53,274` cleaned bookings without `IsCanceled`, `DepositType`, `Country`, or `Agent`, using 12 booking-time columns, 0.5-weighted one-hot categoricals, and a training-fitted 99.5th-percentile `ADR` cap (retaining zero-ADR bookings). Holdout is 20% (`10,655` rows), with model selection performed on a development/validation split within the remaining 80%.

---

## Setup

Requires **Python 3.11 or newer**.

```bash
git clone https://github.com/AhmedHaggag05/cse382-hotel-booking-ml.git
cd cse382-hotel-booking-ml
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

Place `H2.csv` at `data/raw/H2.csv` before running EDA, training, or dashboard preparation.

---

## Running the Project

### 1. Exploratory Data Analysis (EDA)

Generate the 10 preprocessing and EDA charts under `outputs/figures/`:

```bash
python -m src.preprocessing
```

*(Equivalent: `python -m src.dashboard --diagrams`.)*

### 2. City Hotel Model Lab (Web GUI)

On a fresh checkout (with `data/raw/H2.csv` in place), fit and save the dashboard pipelines and evaluation tables offline:

```bash
python -m src.dashboard_prepare
python -m src.dashboard_branch_models --jobs 3
python -m src.dashboard_roster_supervised
python -m src.dashboard_forest --n-iter 2 --jobs 4
python -m src.dashboard_kmeans --jobs 4
python -m src.dashboard_dbscan --jobs 4
```

Then launch the local web application:

```bash
python -m src.dashboard
```

Open **http://127.0.0.1:8765** in your browser (use `--port <PORT>` to change the port).

- **Model results:** displays paired baseline and tuned metrics (with their evaluation split) for all 9 models.
- **Preprocessing:** displays the 10 H2 EDA charts from `outputs/figures/`.
- **Try a booking:** loads an example booking, lets you edit all 23 booking-time fields, and runs inference across all 18 saved `.joblib` pipelines in `artifacts/` without retraining.

Optional flags for faster local runs or targeted updates:
- `python -m src.dashboard_branch_models --model decision-tree` or `--model linear-regression` (supports `--n-iter` and `--jobs`).
- `python -m src.dashboard_roster_supervised --model gaussian-nb` or `--model knn --n-iter 2`.
- Existing DBSCAN comparison tables can also be imported by placing `clustering_dbscan_baseline_vs_optimized.csv` in `outputs/tables/`.

### 3. CLI Entry Point (`main.py`) & Standalone Model Scripts

**Untuned baselines via `main.py`** (prints validation scores and saves `.joblib` pipelines to `artifacts/`):

```bash
python main.py baseline gaussian-nb
python main.py baseline random-forest
python main.py baseline knn
python main.py baseline gmm
```

**Expanded tuned GMM clustering via `main.py`** (144 configurations: `k = 2..10` × 4 covariance types × 4 `reg_covar` values; writes tables and PCA cluster plot under `outputs/` and saves `artifacts/gmm_clustering.joblib`):

```bash
python main.py tuned clustering --jobs 4
```

**Standalone model comparison scripts** (for full model-specific experiments, tuning, and PCA/LDA ablations):

```bash
# Classification
python -m "src.Classification Models.Random Forest"
python -m "src.Classification Models.GaussianNaive-tuned0"   # LDA, XGBoost, and Stacking comparison

# Regression
python -m "src.Regression Models.Random Forest"
python -m "src.Regression Models.K-nearest-neighbours-tuned" # PCA+KNN, HistGB, and PCA+HistGB comparison

# Clustering
python -m "src.Clustering Models.KMeans"
```

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── config.yaml
├── main.py
├── data/
│   └── raw/                                # Place H2.csv here (git-ignored)
├── src/
│   ├── preprocessing.py                    # Cleaning, EDA plots, splits, feature engineering, pipelines
│   ├── Classification Models/
│   │   ├── Decision Tree.py                # Baseline, tuned, PCA/LDA Decision Tree
│   │   ├── Gaussian Naive Bayes.py         # Baseline Gaussian Naive Bayes
│   │   ├── GaussianNaive-tuned0.py         # Tuned LDA, XGBoost, and Stacking comparison
│   │   └── Random Forest.py                # Baseline, tuned, PCA/LDA Random Forest Classifier
│   ├── Regression Models/
│   │   ├── K-nearest-neighbors.py          # Baseline KNN Regressor
│   │   ├── K-nearest-neighbours-tuned.py   # Tuned PCA+KNN, HistGradientBoosting, PCA+HistGB
│   │   ├── Linear Regression.py            # OLS baseline, LOF outlier audit, tuned ElasticNet, PCA
│   │   └── Random Forest.py                # Baseline, tuned, PCA Random Forest Regressor
│   ├── Clustering Models/
│   │   ├── DBSCAN.py                       # K-distance analysis, grid search, DBSCAN clustering
│   │   ├── Gaussian mixtures.py            # Baseline & 144-config tuned GMM + PCA visualization
│   │   └── KMeans.py                       # Baseline & tuned K-Means + PCA visualization
│   ├── dashboard.py                        # Local HTTP server for City Hotel Model Lab
│   ├── dashboard_inference.py              # Cached .joblib loading and live booking prediction
│   ├── dashboard_results.py                # Metrics/tables loader and EDA diagram generator
│   ├── dashboard_roster.py                 # 9-model / 18-variant dashboard specification
│   ├── dashboard_prepare.py                # Offline prep: EDA diagrams + GMM baseline/tuned
│   ├── dashboard_branch_models.py          # Offline prep: Decision Tree + Linear/ElasticNet pairs
│   ├── dashboard_roster_supervised.py      # Offline prep: Gaussian NB + KNN/PCA pairs
│   ├── dashboard_forest.py                 # Offline prep: Random Forest classifier & regressor pairs
│   ├── dashboard_kmeans.py                 # Offline prep: K-Means baseline/tuned pair
│   ├── dashboard_dbscan.py                 # Offline prep: bounded DBSCAN + NearestCoreDBSCAN
│   └── dashboard_web/
│       ├── index.html                      # Frontend layout
│       ├── dashboard.css                   # Styling
│       └── dashboard.js                    # Interactive UI logic
├── outputs/
│   ├── figures/                            # Generated EDA and model figures
│   └── tables/                             # Generated CSV/JSON comparison and profile tables
├── artifacts/                              # Saved .joblib pipelines (git-ignored; regenerated offline)
├── reports/                                # Project reports
└── tests/
```

`.gitignore` excludes local raw data (`data/raw/H2.csv`), virtual environments, secrets, fitted `.joblib`/`.pkl` artifacts, and `.zip` submission archives. Empty tracked directories retain `.gitkeep` files.

---

## Contributors

Active contributors on `main` (from GitHub commit history):

| GitHub Account | Primary Contributions |
|---|---|
| `AhmedHaggag05` | Data cleaning updates, untuned baselines (GNB, KNN, GMM), 144-config tuned GMM clustering, City Hotel Model Lab web GUI & inference backend, integration |
| `AliKhalil7` | Linear Regression / ElasticNet + LOF outlier analysis & PCA, DBSCAN clustering & grid search |
| `Mazenkandil` | Shared preprocessing & EDA (`src/preprocessing.py`), K-Means baseline & PCA |
| `Engmhassanien` | Tuned PCA+KNN, HistGradientBoosting, LDA, XGBoost, and Stacking workflows |
| `MaroAshraf22` | Random Forest Regressor & Classifier (baseline, tuning, PCA/LDA), tuned K-Means |
| `peterashraf1973-art` | Decision Tree Classifier (baseline, tuning, PCA/LDA) |

---

## Submission Details

- **Repository:** https://github.com/AhmedHaggag05/cse382-hotel-booking-ml
- **Branch:** `main`
- **Latest inspected commit SHA:** `4e1f1cd23f41f12ea3e5b004ff882cfe166ff942` *(update if final README/code commits are pushed before submission)*

### Packaging Checklist
- Include source code (`src/`, `main.py`), configuration (`config.yaml`), dependencies (`requirements.txt`), documentation (`README.md`), reports (`reports/`), tables (`outputs/tables/`), and figures (`outputs/figures/`) in the submission ZIP.
- Exclude raw data (`data/raw/H2.csv`), virtual environments (`.venv/`), and fitted `.joblib` pipelines from the submission ZIP; keep saved `artifacts/*.joblib` locally for the live demonstration/discussion and use the preparation commands above to regenerate them from scratch.
