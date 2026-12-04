"""Shared loaders, labels, and model helpers for the Streamlit dashboard.

Everything here reads the outputs of `python -m icu_forecast.models.score`
(artifacts/lgbm/) plus the processed feature table; the dashboard never trains.
"""

import json
import sys
from pathlib import Path

# Import icu_forecast from this repository's src/, not from whichever copy is pip-installed
# (an editable install pointing at another folder would resolve artifacts/ and data/ there).
# parents[2]: dashboard/app/common.py -> dashboard/app -> dashboard -> repository root.
_SRC = str(Path(__file__).resolve().parents[2] / "src")
if _SRC not in sys.path[:1]:
    sys.path.insert(0, _SRC)

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from icu_forecast.config import load_config
from icu_forecast.prepare import LABELS, load_features, to_tree_frame

CFG = load_config()
ART = CFG["paths"]["artifacts"] / "lgbm"
HORIZONS = {"24 h": "y_24h", "48 h": "y_48h"}

# reference palette (dataviz skill): categorical slots 1-2, diverging poles, status critical
SERIES = {"y_24h": "#2a78d6", "y_48h": "#eb6834"}
RAISES, LOWERS = "#e34948", "#2a78d6"
MUTED = "#898781"

LABS = {  # name: (display, unit, typical adult reference range)
    "lactate": ("Lactate", "mmol/L", (0.5, 2.0)),
    "creatinine": ("Creatinine", "mg/dL", (0.5, 1.2)),
    "bun": ("BUN", "mg/dL", (6, 20)),
    "wbc": ("WBC", "K/µL", (4, 11)),
    "hemoglobin": ("Hemoglobin", "g/dL", (12, 17.5)),
    "platelets": ("Platelets", "K/µL", (150, 400)),
    "sodium": ("Sodium", "mEq/L", (135, 145)),
    "potassium": ("Potassium", "mEq/L", (3.5, 5.0)),
    "chloride": ("Chloride", "mEq/L", (96, 108)),
    "bicarbonate": ("Bicarbonate", "mEq/L", (22, 32)),
    "anion_gap": ("Anion gap", "mEq/L", (8, 20)),
    "glucose": ("Glucose", "mg/dL", (70, 140)),
    "magnesium": ("Magnesium", "mg/dL", (1.6, 2.6)),
    "calcium": ("Calcium", "mg/dL", (8.4, 10.3)),
    "inr": ("INR", "", (0.9, 1.1)),
    "bilirubin": ("Bilirubin", "mg/dL", (0.0, 1.5)),
    "albumin": ("Albumin", "g/dL", (3.5, 5.2)),
    "troponin_t": ("Troponin T", "ng/mL", (0.0, 0.01)),
    "ph": ("pH", "", (7.35, 7.45)),
    "po2": ("pO₂", "mmHg", (80, 105)),
    "pco2": ("pCO₂", "mmHg", (35, 45)),
}
COMORBIDITIES = {"chf": "CHF", "copd": "COPD", "ckd": "CKD", "diabetes": "Diabetes",
                 "cancer": "Cancer", "liver": "Liver disease", "sepsis": "Sepsis"}
DRUG_CLASSES = ["antibiotic", "antibiotic_iv", "vasopressor", "diuretic", "opioid", "insulin", "anticoagulant", "acei"]
NAMES = {
    "age": "Age", "gender_male": "Male sex", "hours_since_admit": "Hours since admission",
    "days_since_prev_disch": "Days since previous discharge", "n_prior_adm_total": "Prior admissions (all)",
    "n_prior_adm_365d": "Prior admissions (365 d)", "prior_icu_any": "Any prior ICU stay",
    "prev_los_days": "Previous stay length (days)", "omr_bmi": "Outpatient BMI", "omr_dbp": "Outpatient DBP",
    "omr_sbp": "Outpatient SBP", "omr_weight_lbs": "Outpatient weight (lbs)",
    "rx_new_24h": "New prescriptions (24 h)", "rx_iv_new_24h": "New IV prescriptions (24 h)",
    "rx_antibiotic_iv_24h": "New IV antibiotics (24 h)", "admission_type": "Admission type",
    "admission_location": "Admission source", "careunit": "Ward", "curr_service": "Service",
}
BINARY = {"gender_male", "prior_icu_any", *(f"hx_{k}" for k in COMORBIDITIES)}


def pretty(feature: str) -> str:
    if feature in NAMES:
        return NAMES[feature]
    if feature.startswith("hx_"):
        return f"History: {COMORBIDITIES.get(feature[3:], feature[3:])}"
    if feature.startswith("rx_") and feature.endswith("_24h"):
        return f"New {feature[3:-4].replace('_', ' ')} orders (24 h)"
    for suffix, fmt in (("_last", "{} (latest)"), ("_delta", "{} (change)"), ("_count24h", "{} draws (24 h)")):
        if feature.endswith(suffix):
            lab = feature[: -len(suffix)]
            return fmt.format(LABS.get(lab, (lab,))[0])
    return feature


def fmt_value(feature: str, value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return "not measured" if feature.endswith(("_last", "_delta")) else "missing"
    if feature in BINARY:
        return "yes" if value else "no"
    if isinstance(value, str):
        return value
    if feature.endswith("_delta"):
        return f"{value:+.3g}"
    return f"{value:.3g}"


def require_artifacts() -> None:
    needed = [ART / "val_predictions.parquet", ART / "categories.json",
              *(ART / label / f for label in LABELS for f in ("model.joblib", "threshold.json"))]
    missing = [p for p in needed if not p.exists()]
    if missing:
        st.error("Model outputs not found. Run this first, from the repository root:\n\n"
                 "`python -m icu_forecast.models.score`")
        st.stop()


@st.cache_data(show_spinner="Loading validation snapshots…")
def load_val() -> pd.DataFrame:
    df = load_features(CFG)
    df = df[df.split == "val"]
    preds = pd.read_parquet(ART / "val_predictions.parquet").drop(columns=["subject_id", "careunit", "curr_service", *LABELS])
    df = df.merge(preds, on=["hadm_id", "snapshot_time"], how="inner", validate="one_to_one")
    cohort = pd.read_parquet(CFG["paths"]["processed"] / "cohort.parquet",
                             columns=["hadm_id", "admittime", "dischtime", "deathtime", "first_icu_time"])
    df = df.merge(cohort, on="hadm_id", how="left", validate="many_to_one")
    df["day_of_stay"] = df.hours_since_admit / 24
    return df.reset_index(drop=True)


@st.cache_data(show_spinner="Loading admission history…")
def load_admissions() -> pd.DataFrame:
    """Every admission of every patient (not only cohort ones), with type and discharge details."""
    adm = pd.read_parquet(CFG["paths"]["processed"] / "admissions_all.parquet")
    raw = pd.read_csv(CFG["paths"]["raw"] / "hosp" / "admissions.csv.gz",
                      usecols=["hadm_id", "admission_type", "admission_location", "discharge_location",
                               "hospital_expire_flag"])
    adm = adm.merge(raw, on="hadm_id", how="left", validate="one_to_one")
    cohort = pd.read_parquet(CFG["paths"]["processed"] / "cohort.parquet", columns=["hadm_id"])
    adm["in_cohort"] = adm.hadm_id.isin(cohort.hadm_id)
    adm["los_days"] = (adm.dischtime - adm.admittime) / pd.Timedelta(days=1)
    return adm


@st.cache_data(show_spinner=False)
def admission_rows(table: str, hadm_id: int) -> pd.DataFrame:
    """Rows of one processed table (labs, transfers, prescriptions, diagnoses) for one admission.

    labs/transfers/prescriptions only cover cohort admissions; diagnoses cover all of a cohort patient's admissions.
    """
    return pd.read_parquet(CFG["paths"]["processed"] / f"{table}.parquet", filters=[("hadm_id", "==", hadm_id)])


@st.cache_data(show_spinner=False)
def icd_titles() -> pd.Series:
    d = pd.read_csv(CFG["paths"]["raw"] / "hosp" / "d_icd_diagnoses.csv.gz", dtype={"icd_code": str})
    return d.drop_duplicates("icd_code").set_index("icd_code").long_title


@st.cache_resource
def load_models() -> dict:
    return {label: joblib.load(ART / label / "model.joblib") for label in LABELS}


@st.cache_data
def load_thresholds() -> dict:
    return {label: json.loads((ART / label / "threshold.json").read_text(encoding="utf-8")) for label in LABELS}


@st.cache_data
def load_spec() -> dict:
    return json.loads((ART / "categories.json").read_text(encoding="utf-8"))


def contributions(label: str, rows: pd.DataFrame) -> pd.DataFrame:
    """Per-feature contributions (log-odds, LightGBM pred_contrib) for each row; the bias term is dropped."""
    spec = load_spec()
    X = to_tree_frame(rows, spec["numeric"], spec["categories"])
    contrib = load_models()[label].predict(X, pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], columns=X.columns, index=rows.index)


def drivers_text(contrib: pd.Series, values: pd.Series, n: int = 3) -> str:
    top = contrib[contrib > 0].nlargest(n)
    if top.empty:
        return "—"
    return " · ".join(f"{pretty(f)} {fmt_value(f, values[f])}" for f in top.index)
