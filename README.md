# Forecasting ICU Bed Demand via Patient Deterioration Modeling
IE7275 Group A project — *I See You, ICU*.
Authors: Ka Won Cho, Minh Tuong Le, Shanti Ram Pokhrel.

## 1. Problem Statement & Intended Users

### Problem Statement
Intensive Care Units (ICUs) face chronic bed capacity and staffing bottlenecks, particularly in healthcare systems strained by demographic aging. Unplanned transfers from general hospital wards into ICUs create severe, unpredictable surges in critical care demand. Conventional capacity planning relies heavily on historical rolling averages (e.g., historical bed utilization), which completely ignore the real-time physiological deterioration of currently admitted inpatients. Conversely, bedside early warning systems (e.g., NEWS2) offer very short lead times (4–12 hours), which is insufficient for forward operational planning.

This project develops a predictive model that scores each ward patient's short-term risk of unplanned ICU transfer, focused on frequently admitted inpatients. The project addresses the following research question:
> **For frequently admitted inpatients, can we predict the risk of unplanned ICU transfer within short-term windows (24 and 48 hours), and how much operational and clinical value does a clinical watchlist provide when it flags the 10% of cases with the highest predicted risk?**

### Intended Users
- **Rapid Response Teams & Ward Clinicians:** Utilize the patient-level risk watchlist to identify rapidly decompensating frequent admitters up to 24 hours prior to acute failure for timely bedside intervention.

---

## 2. Data Sources & Licensing

### Source Dataset
- **Database:** Medical Information Mart for Intensive Care IV (**MIMIC-IV v3.1**)
- **URL:** [https://physionet.org/content/mimiciv/3.1/](https://physionet.org/content/mimiciv/3.1/)
- **Provider:** PhysioNet / Massachusetts Institute of Technology (MIT) Computational Physiology Lab.
- **Download Date:** 2026-09-23
- **Institutional Origin:** Beth Israel Deaconess Medical Center (BIDMC), Boston, MA.

### Dataset Access & Acquisition
- **License:** [PhysioNet Credentialed Health Data License 1.5.0](https://physionet.org/content/mimiciv/view-license/3.1/) |
                under PhysioNet Restricted Data Use Agreement (DUA) / Creative Commons Attribution 4.0 International (CC BY 4.0).
    **The data are not included in this repository and must not be redistributed.** 
    The license above applies to the data only; the MIT license in [`LICENSE`](LICENSE) covers the code.
- **Access Requirements:** Access requires credentialing on PhysioNet, completion of the CITI "Data or Specimens Only Research" training, and signing the DUA.
- **Data Modules Used:**
  - `hosp.patients`, `hosp.admissions`, `hosp.transfers`, `hosp.labevents`, `hosp.prescriptions`, `hosp.diagnoses_icd`, `hosp.omr`, `hosp.services`
  - `icu.icustays`

### How to obtain the data
1. Create a PhysioNet account and complete credentialing.
2. Complete the CITI course *"Data or Specimens Only Research"* and upload the certificate.
3. Sign the data use agreement on the MIMIC-IV 3.1 project page.
4. Download the files and place them, unchanged (still gzipped), under `data/raw/`:

---

## 3. Installation

Requires **Python 3.12** (`pyproject.toml` pins `>=3.12,<3.13`). About 16 GB of RAM is
recommended; `labevents` (2.6 GB compressed) is streamed in blocks.

```bash
git clone https://github.com/alps4u/icu_forecast.git
cd icu_forecast

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt    # pinned versions; also installs this package (-e .)
pip install jupyter seaborn        # only needed for the notebooks
```

### Key Dependencies (`requirements.txt`)
```text
google-cloud-bigquery>=3.10.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
lightgbm>=4.0.0
xgboost>=1.7.0
scipy>=1.10.0
matplotlib>=3.7.0
seaborn>=0.12.0
streamlit>=1.25.0
pyyaml==6.0.1
joblib==1.4.2
pytest==8.3.3
-e .
```

---

## 4. Reproducing the Results

To reproduce all results and figures reported in the project study, follow the pipeline steps sequentially:

### Step 1: Data Access
Download dataset from Physionet site:

### Step 2: Clean Data and Extract Feature Matrix & Cohorts

```bash
pip install -r requirements.txt   
python -m icu_forecast.clean
python -m icu_forecast.split
python -m icu_forecast.features
python -m icu_forecast.prepare
python -m icu_forecast.export_csv
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_pca.ipynb

```

### Step 3: M4 Baseline Models (5-fold CV on train + val)

```bash
python -m icu_forecast.models.train                    # LightGBM
python -m icu_forecast.models.train --model logistic   # logistic regression
python -m icu_forecast.models.knn --cv --label y_24h   # k-NN
python -m icu_forecast.models.knn --cv --label y_48h
```

Folds are grouped by patient and stratified by transfer, so no patient appears in two folds.
The test split is never read. Per-fold tables are written to `reports/tables/`.

`models/knn.py` notes:

- By default it uses samples of about 20,000 training snapshots (whole patients,
  `models.knn.cv_train_n`). The held-out CV fold is always scored in full. `--full` uses every row.

### Step 4: M5 Hyperparameter Tuning (training split only)

```bash
python -m icu_forecast.models.tune --model lgbm
python -m icu_forecast.models.tune --model logistic
python -m icu_forecast.models.tune --model knn
```

Two-stage protocol, the same for all three models:

1. **Selection:** patient-grouped, transfer-stratified 5-fold CV on the **training split only**.
   Each setting is ranked by mean PR-AUC on `y_24h` (`select_by: pr_auc`).
2. **Check:** the M4 baseline setting and the selected setting are each fit once on the full
   training split and scored once on the **validation split**, for `y_24h` and `y_48h`, next to
   a reference model.

The test split is not read; it is locked until the final evaluation (M6). Outputs go to
`results/` (git-ignored): `m5_*comparison.csv`, `m5_*tuning_log.csv`,
`m5_*validation_curve.csv` and `m5_*val_predictions.csv`. The validation-curve figures go to
`reports/figures/`, and are used to check training vs CV scores for overfitting.

### Step 5: M5 Figures (validation split)

```bash
python -m icu_forecast.models.confusion --model lgbm
python -m icu_forecast.models.confusion --model logistic
python -m icu_forecast.models.confusion --model knn
python -m icu_forecast.models.confusion --model lgbm --threshold 0.5      # optional fixed-threshold version
python -m icu_forecast.models.curves                  # PR and ROC curves, all models
```

By default the confusion matrices use the operating point with the highest precision at recall ≥ 0.30.
`curves.py` needs all three `m5_*val_predictions.csv` files from Step 4.

### Step 6: Leakage Tests

```bash
pytest tests/test_no_leakage.py tests/test_app.py
```

`test_no_leakage.py` checks, among other things, that the train/val/test splits share no
patient and that the M5 tuning folds contain only training-split patients. `test_app.py`
(M6 Section 5.2) checks that `artifacts/final_pipeline.joblib` loads, that
`icu_forecast.predict`'s predictions for fixed test-split records match what Step 7's
`final_eval.py` recorded, and that an invalid input errors clearly instead of crashing; it is
skipped until Step 7 has been run at least once. Both need `data/processed/split.csv` and the
cohort parquet from Step 2. If pytest stops with an `INTERNALERROR` caused by the root `code/`
folder shadowing Python's standard `code` module, run
`pytest -p no:debugging tests/test_no_leakage.py tests/test_app.py`.

### Step 7: Final evaluation (M6) -- the one run that reads the test set

```bash
python -m icu_forecast.models.final_eval
```

`models/final_eval.py` refits the M5-frozen LightGBM, logistic regression (strongest
alternative) and reference, on train+val, and evaluates all three **once** on the locked test
split -- M6's final evaluation protocol. Nothing is tuned here; the hyperparameters are
whatever is already fixed in `config.yaml` (`models.lgbm`, `models.logistic`), and the
watchlist thresholds are carried forward unchanged from the original M5 validation-based run
(`artifacts/lgbm/<label>/threshold.json`). It writes:
- `results/m6_test_results.csv` -- the comparison table (reference / logistic / LightGBM,
  validation and test metrics, both horizons); **committed**, aggregate metrics only
- `results/m6_test_predictions.csv` -- every test-split snapshot's predicted risk from all
  three models, for the report's confusion matrix / error-analysis figures; git-ignored, since
  it is per-patient data -- this repository commits no patient-level data (Section 6)
- `artifacts/final_pipeline.joblib` -- **the single file the dashboard and `icu_forecast.predict`
  load** (git-ignored; rebuild it with this command, or download it from a GitHub release --
  see the repository link in Section 8)
- `artifacts/lgbm/val_predictions.parquet` -- validation-split snapshots scored by that same
  final pipeline, for the Watchlist page (in-sample for val, since the pipeline was refit on
  train+val; noted as a limitation in the report, not used in the comparison table above)

Git tags: `m6-freeze` marks the commit where the model, its settings and every comparison were
frozen, **before** this command was run against the test set; `m6` marks the submitted version.

### Step 8: Dashboard (watchlist, patient detail, recommendation chatbot)

A Streamlit dashboard (`dashboard/app/`) over `artifacts/final_pipeline.joblib`: a morning
watchlist, a per-patient risk trajectory and driver view, and a chatbot (Gemini) that explains
a hand-entered patient's score. It only reads that one saved pipeline, through
`src/icu_forecast/predict.py` -- it never trains, and never rebuilds its own copy of the
feature-prep/inference logic.

**Prerequisite: processed data and the final pipeline.** The dashboard reads
`data/processed/*.parquet` and `artifacts/final_pipeline.joblib`, not the raw MIMIC-IV files
directly. **If `data/processed` is empty**, run Step 2 first; **if `artifacts/final_pipeline.joblib`
is missing**, run Step 7 above.

```bash
pip install -r requirements.txt
pip install -r dashboard/requirements.txt   # streamlit, plotly, google-genai

cd dashboard
streamlit run app/dashboard.py
```

**Gemini API key (optional, only for the Recommendation page's chat).** The risk score itself
always comes from the LightGBM models, never from Gemini -- the rest of the dashboard
(Watchlist, Patient detail, and scoring on the Recommendation page) works without this.

1. Get a free API key at [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)
   (sign in with a Google account, click "Create API key").
2. Copy the template: `cp dashboard/.streamlit/secrets.toml.example dashboard/.streamlit/secrets.toml`
   (Windows: `copy dashboard\.streamlit\secrets.toml.example dashboard\.streamlit\secrets.toml` instead).
3. Open `dashboard/.streamlit/secrets.toml` and paste the key:
   ```toml
   GEMINI_API_KEY = "your-api-key-here"
   ```
4. (Optional) pick a different Gemini model than the default by uncommenting and editing:
   ```toml
   GEMINI_MODEL = "gemini-3.5-flash-lite"   # this is the current default (app/recommend.py)
   ```
   Change this if Google retires the default model again (the Gemini API returns a 404 naming
   its replacement when that happens) or if you want a different one.
5. Restart `streamlit run app/dashboard.py` (or accept its "Source file changed" rerun prompt).

`secrets.toml` is git-ignored -- never commit a real key. Vertex AI is also supported as an
alternative to an API key; see the commented-out option in `secrets.toml.example`.

Whatever is entered on the Recommendation page is sent to Google's Gemini API -- do not enter
real MIMIC-IV patient data there unless your Gemini setup is covered by the PhysioNet data use
agreement.

The **Patient detail** page's admission-history view also reads raw `hosp/admissions.csv.gz`
and `hosp/d_icd_diagnoses.csv.gz` (for admission/discharge detail and diagnosis titles), so it
needs the full raw MIMIC-IV download under `data/raw/`, not only the processed outputs. Without
it, that one page errors; Watchlist and Recommendation don't need the raw files.

Per the MIMIC-IV data use agreement, run this dashboard locally only -- never deploy it to a
public host.

---

## 5. Repository structure

```
.
├── README.md                 # this file
├── LICENSE                   # MIT license for the code
├── config.yaml               # all paths, seed, split ratios, cohort, feature and model settings
├── pyproject.toml            # package metadata (installs src/icu_forecast)
├── requirements.txt          # pinned dependencies
│
├── src/icu_forecast/         # pipeline package (run with python -m icu_forecast.<module>)
│   ├── config.py             # loads config.yaml, resolves paths from the repo root
│   ├── clean.py              # cleans raw MIMIC-IV tables, builds the cohort
│   ├── split.py              # patient-level stratified train/val/test split
│   ├── features.py           # 08:00 snapshots, 24 h / 48 h labels, 96 features
│   ├── prepare.py            # imputation, scaling, encoding fitted on train only
│   ├── export_csv.py         # exports processed parquet files to CSV
│   ├── predict.py            # M6: the only module that scores through the saved pipeline;
│   │                         # the dashboard and tests/test_app.py both call this, not a model file directly
│   └── models/
│       ├── train.py          # M4: 5-fold patient-grouped CV for LightGBM / logistic regression
│       ├── knn.py            # M4: k-NN classifier (knn.ipynb steps on the pipeline) and its CV
│       ├── lgbm.py           # LightGBM fit/plot helpers
│       ├── logistic.py       # logistic regression fit and preprocessing helpers
│       ├── evaluate.py       # shared discrimination/watchlist metrics
│       ├── tune.py           # M5: training-only CV tuning + one validation check (lgbm/logistic/knn)
│       ├── confusion.py      # M5: confusion matrices on the validation split
│       ├── curves.py         # M5: PR and ROC curves on the validation split
│       └── final_eval.py     # M6: refits the frozen model on train+val, evaluates ONCE on the
│                             # test split, writes artifacts/final_pipeline.joblib for the dashboard
│
├── dashboard/                 # Streamlit app: watchlist, patient detail, recommendation chatbot
│   ├── requirements.txt      # streamlit, plotly, google-genai (on top of requirements.txt)
│   ├── .streamlit/
│   │   └── secrets.toml.example   # copy to secrets.toml and add a Gemini API key (git-ignored)
│   ├── assets/                # logo images
│   └── app/
│       ├── dashboard.py      # entry point: streamlit run app/dashboard.py (from dashboard/)
│       ├── common.py         # shared loaders, labels; scores through icu_forecast.predict
│       ├── recommend.py      # scores a hand-entered patient (icu_forecast.predict), calls the Gemini API
│       └── pages/
│           ├── watchlist.py        # ranked morning census, flagged by watchlist threshold
│           ├── patient_detail.py   # risk trajectory, drivers, lab trends for one admission
│           └── recommendation.py   # patient form + Gemini chat
│
├── tests/
│   ├── test_no_leakage.py    # patient-overlap checks for the splits and the CV / tuning folds
│   └── test_app.py           # M6: saved pipeline loads; dashboard predictions match final_eval.py's;
│                             # invalid input errors clearly
│
├── code/                     # earlier copy of the pipeline scripts (superseded by src/)
│
├── notebooks/
│   ├── 01_eda.ipynb          # exploratory data analysis
│   ├── 02_pca.ipynb          # PCA on the routine lab panel
│   ├── 03_logres.ipynb       # logistic regression model
│   ├── 03_logres_tuning_v1.ipynb   # logistic regression tuning experiments
│   └── 03_logres_tuning_v2.ipynb
│
├── sql/
│   └── 01_pipeline_validation.sql   # SQL cross-check of the cohort definition
│
├── reports/
│   ├── IE7275_GroupA_Project_Proposal_M*.pdf   # milestone reports (.doc sources alongside)
│   ├── data_pipeline.md      # before/after counts for every pipeline step
│   ├── m5_results_summary.md # M5 tuning, overfitting, confusion matrix and curve results
│   ├── tables/               # committed result tables (small CSVs)
│   │   ├── lgbm_5fold_cv.csv              # per-fold and mean +/- std metrics from models/train.py
│   │   └── knn_fold_metrics_<label>.csv   # per-fold k-NN CV metrics from models/knn.py --cv
│   └── figures/              # figures used in the reports
│
├── results/                  # not tracked by Git (except one small file below); M5 tuning
│   │                         # logs/comparisons and M6's per-patient predictions regenerate
│   │                         # from a single command -- never commit patient-level data
│   └── m6_test_results.csv       # committed: the test-set comparison table, aggregate metrics
│                                 # only (no patient-level data) -- see Step 7
├── artifacts/                # not tracked by Git; trained models and preprocessors (.joblib, .json)
│   ├── final_pipeline.joblib # M6: the single file icu_forecast.predict / the dashboard load
│   └── knn/<label>/          # knn.py results for y_24h / y_48h
│
└── data/                     # not tracked by Git; created locally
    ├── raw/                  # original MIMIC-IV files (read-only)
    ├── processed/            # parquet outputs of the pipeline and split.csv
    └── processed_csv/        # CSV export (Step 2, export_csv.py)
```

## 6. License

- **Code:** MIT License — see [`LICENSE`](LICENSE).
- **Data:** MIMIC-IV v3.1 is distributed by PhysioNet under the PhysioNet Credentialed Health
  Data License 1.5.0. No patient-level data is stored in this repository.

## 7. Citation

Johnson, A., Bulgarelli, L., Pollard, T., Gow, B., Moody, B., Horng, S., Celi, L. A., & Mark, R.
(2024). *MIMIC-IV* (version 3.1). PhysioNet. https://doi.org/10.13026/kpb9-mt58
