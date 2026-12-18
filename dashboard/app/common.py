"""Shared loaders, labels, and model helpers for the Streamlit dashboard.

Validation scores are read from tune.py's results/m5_val_predictions.csv and test scores from
final_eval.py's results/m6_test_predictions.csv, plus the processed feature table; the dashboard never trains.
(artifacts/lgbm/ from `icu_forecast.models.score` only serves the Recommendation page.)
"""

import json
import sys
from pathlib import Path

# Import icu_forecast from this repository's src/, not from whichever copy is pip-installed
# (an editable install pointing at another folder would resolve artifacts/ and data/ there).
_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path[:1]:
    sys.path.insert(0, _SRC)

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.metrics import average_precision_score, roc_auc_score

from icu_forecast.config import ROOT, load_config
from icu_forecast.prepare import LABELS, load_features, to_tree_frame

CFG = load_config()
ART = CFG["paths"]["artifacts"] / "lgbm"
HORIZONS = {"24 h": "y_24h", "48 h": "y_48h"}

# Cho: data-split switch. Validation stays the default.
#   Validation scores come from tune.py  (results/m5_val_predictions.csv, M5 tuned LightGBM, fit on train only).
#   Test scores come from final_eval.py  (results/m6_test_predictions.csv, final train+val refit, scored once).
# Cutoffs are fixed on the validation scores and applied unchanged to test.
SPLITS = {"Validation": "val", "Test": "test"}
SPLIT_NAMES = {"val": "validation", "test": "test"}
RESULTS = ROOT / "results"
VAL_PREDICTIONS = RESULTS / "m5_val_predictions.csv"  # tune.py
TEST_PREDICTIONS = RESULTS / "m6_test_predictions.csv"  # final_eval.py
TEST_RESULTS = RESULTS / "m6_test_results.csv"  # final_eval.py: aggregate test metrics
# score column of each horizon inside the two prediction files
SCORE_COLS = {"val": {"y_24h": "p_lgbm_m5_tuned_y_24h", "y_48h": "p_lgbm_m5_tuned_y_48h"},
              "test": {"y_24h": "p_lgbm_y_24h", "y_48h": "p_lgbm_y_48h"}}
PREDICTION_FILES = {"val": VAL_PREDICTIONS, "test": TEST_PREDICTIONS}
WATCHLIST_FRAC = 0.10  # the default watchlist is the top 10% of validation risk scores


def active_split() -> str:
    """'val' or 'test', from the sidebar switch in dashboard.py (default: validation)."""
    return SPLITS.get(st.session_state.get("data_split", "Validation"), "val")


def split_name() -> str:
    """Display name of the active split (for page text)."""
    return SPLIT_NAMES[active_split()]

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
SERVICE_NAMES = {  # MIMIC-IV hosp/services.curr_service codes
    "CMED": "Cardiac medical (CCU, heart failure, cardiology)", "CSURG": "Cardiac surgery",
    "DENT": "Dental", "ENT": "Ear, nose and throat", "EYE": "Eye (ophthalmology)",
    "GU": "Genitourinary (urology)", "GYN": "Gynecological", "MED": "General medical",
    "NMED": "Neurologic medical", "NSURG": "Neurologic surgical", "OBS": "Obstetrics",
    "OMED": "Oncologic medical", "ORTHO": "Orthopaedic", "PSURG": "Plastic surgery",
    "PSYCH": "Psychiatric", "SURG": "General surgical", "TRAUM": "Trauma",
    "TSURG": "Thoracic surgical", "VSURG": "Vascular surgical",
}
CAREUNIT_NAMES = {  # MIMIC-IV hosp/transfers.careunit ward names (non-ICU units)
    "Medicine": "General medicine ward",
    "Hematology/Oncology": "Blood disorders and cancer ward",
    "Hematology/Oncology Intermediate": "Blood disorders and cancer, intermediate (step-down) care",
    "Oncology": "Cancer ward",
    "Transplant": "Organ transplant ward",
    "Med/Surg": "Mixed medical and surgical ward",
    "Med/Surg/GYN": "Medical, surgical and gynecology ward",
    "Med/Surg/Trauma": "Medical, surgical and trauma ward",
    "Medical/Surgical (Gynecology)": "Medical and surgical ward for gynecology patients",
    "Medicine/Cardiology": "Medicine and cardiology ward",
    "Medicine/Cardiology Intermediate": "Medicine and cardiology, intermediate (step-down) care",
    "Cardiology": "Cardiology ward",
    "Cardiology Surgery Intermediate": "Cardiac surgery recovery, intermediate (step-down) care",
    "Cardiac Surgery": "Cardiac surgery ward",
    "Vascular": "Vascular (blood vessel) ward",
    "Surgery": "General surgery ward",
    "Surgery/Trauma": "Surgery and trauma ward",
    "Surgery/Vascular/Intermediate": "Surgery and vascular, intermediate (step-down) care",
    "Surgery/Pancreatic/Biliary/Bariatric": "Pancreatic, biliary and bariatric surgery ward",
    "Surgical Intermediate": "Surgical intermediate (step-down) care",
    "Thoracic Surgery": "Chest (thoracic) surgery ward",
    "Neurology": "Neurology ward",
    "Neuro Intermediate": "Neurology, intermediate (step-down) care",
    "Neuro Stepdown": "Neurology step-down unit",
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
    """Human-readable label for a model feature name (lab, history, drug-order and other patterns)."""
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
    """Format a feature value for display: missing, yes/no for binaries, signed for deltas, else 3 significant digits."""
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
    """Check the model/score files for the active split exist; stop the page with instructions if not."""
    # Cho: validation scores come from tune.py, test scores from final_eval.py. Cutoffs need the validation
    # scores, so test mode needs both files. categories.json / model.joblib / threshold.json (score.py) only
    # serve the Recommendation page's hand-entered patient.
    needed = [VAL_PREDICTIONS, ART / "categories.json",
              *(ART / label / f for label in LABELS for f in ("model.joblib", "threshold.json"))]
    if active_split() == "test":
        needed += [TEST_PREDICTIONS, TEST_RESULTS]
    missing = [p for p in needed if not p.exists()]
    if missing:
        st.error("Model outputs not found: " + ", ".join(f"`{p.name}`" for p in missing) + "\n\n"
                 "Validation scores: `python -m icu_forecast.models.tune`. "
                 "Test scores and the final pipeline: `python -m icu_forecast.models.final_eval`. "
                 "Recommendation-page models: `python -m icu_forecast.models.score`.")
        st.stop()


@st.cache_data(show_spinner="Loading snapshots…")
def load_data(split: str) -> pd.DataFrame:
    """Scored snapshots of one split ('val' or 'test'); the cache key includes the split."""  # Cho
    df = load_features(CFG)
    df = df[df.split == split]
    preds = _read_scores(split)
    n_split = len(df)
    df = df.merge(preds, on=["hadm_id", "snapshot_time"], how="inner", validate="one_to_one")
    if len(df) != n_split:
        raise ValueError(f"{PREDICTION_FILES[split].name} covers {len(df):,} of the {n_split:,} {split} snapshots")
    cohort = pd.read_parquet(CFG["paths"]["processed"] / "cohort.parquet",
                             columns=["hadm_id", "admittime", "dischtime", "deathtime", "first_icu_time"])
    df = df.merge(cohort, on="hadm_id", how="left", validate="many_to_one")
    df["day_of_stay"] = df.hours_since_admit / 24
    df["age_band"] = pd.cut(df.age, AGE_BINS, labels=AGE_LABELS, right=False)
    df["hours_to_icu"] = (df.first_icu_time - df.snapshot_time).dt.total_seconds() / 3600
    # Cho: flag with the cutoff fixed on the validation scores (top 10%), for both splits, so every page and
    # operating_points() use one cutoff and test never sets its own.
    frozen = val_summary()
    for label in LABELS:
        df[f"flag_{label}"] = (df[f"p_{label}"] >= frozen[label]["threshold"]).astype("int8")
    return df.reset_index(drop=True)


def _read_scores(split: str) -> pd.DataFrame:
    """hadm_id, snapshot_time and p_<label> for one split, read from tune.py's (val) or final_eval.py's (test) CSV."""
    raw = pd.read_csv(PREDICTION_FILES[split], parse_dates=["snapshot_time"])
    out = raw[["hadm_id", "snapshot_time"]].copy()
    for label, col in SCORE_COLS[split].items():
        out[f"p_{label}"] = raw[col]
    return out


@st.cache_data
def val_summary() -> dict:
    """Per horizon, from tune.py's validation scores: the watchlist cutoff (top 10%), n, prevalence, ROC-AUC, PR-AUC.

    Same cutoff rule as models/score.py (the k-th highest score), but on the M5 tuned model's scores.
    These cutoffs are the ones applied unchanged to the test split."""
    preds = pd.read_csv(VAL_PREDICTIONS)
    out = {}
    for label in LABELS:
        p, y = preds[SCORE_COLS["val"][label]].to_numpy(), preds[label].to_numpy()
        k = int(np.ceil(WATCHLIST_FRAC * len(p)))
        out[label] = {"threshold": float(np.sort(p)[::-1][k - 1]), "n": len(p), "prevalence": float(y.mean()),
                      "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p))}
    return out


def load_val() -> pd.DataFrame:
    """Scored snapshots of the split selected in the sidebar. (Name kept so the pages need no change.)"""  # Cho
    return load_data(active_split())


def drivers_available() -> bool:
    """Cho: risk drivers would come from artifacts/lgbm/*/model.joblib (score.py's train-only fit). Neither the
    validation scores (tune.py's M5 tuned model, not saved) nor the test scores (final_eval.py's train+val
    refit, not saved) come from that model, so drivers would not match the scores shown. Hidden on both splits."""
    return False


@st.cache_data
def test_results(label: str) -> dict:
    """Cho: the final model's row of results/m6_test_results.csv (aggregate test metrics) for one horizon."""
    r = pd.read_csv(TEST_RESULTS)
    return r[(r.horizon == label) & r.model.str.contains("LightGBM")].iloc[0].to_dict()


def split_info(label: str) -> dict:
    """Cho: n, prevalence, ROC-AUC and PR-AUC of the ACTIVE split, for the base rate and the reliability text.
    Validation: val_summary() (tune.py scores). Test: n and prevalence from the scored snapshots, AUCs from m6_test_results.csv."""
    if active_split() == "val":
        t = val_summary()[label]
        return {k: t[k] for k in ("n", "prevalence", "roc_auc", "pr_auc")}
    df, res = load_data("test"), test_results(label)
    return {"n": len(df), "prevalence": float(df[label].mean()),
            "roc_auc": res["roc_auc_test"], "pr_auc": res["pr_auc_test"]}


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
    """ICD code -> long diagnosis title lookup from the raw dictionary table."""
    d = pd.read_csv(CFG["paths"]["raw"] / "hosp" / "d_icd_diagnoses.csv.gz", dtype={"icd_code": str})
    return d.drop_duplicates("icd_code").set_index("icd_code").long_title


@st.cache_resource
def load_models() -> dict:
    """Load the saved LightGBM model per horizon (cached across reruns)."""
    return {label: joblib.load(ART / label / "model.joblib") for label in LABELS}


@st.cache_data
def load_thresholds() -> dict:
    """Load each horizon's watchlist threshold and validation metrics from threshold.json."""
    return {label: json.loads((ART / label / "threshold.json").read_text(encoding="utf-8")) for label in LABELS}


OPERATING_FRACS = [0.01, 0.02, 0.04, 0.10]

# same groupings and small-group rule as icu_forecast/models/error_analysis.py
AGE_BINS = [0, 40, 55, 65, 75, 200]
AGE_LABELS = ["<40", "40-54", "55-64", "65-74", "75+"]
TIME_BINS = [0, 6, 12, 24, 48]  # hours from the snapshot to the ICU transfer
MIN_GROUP_N, MIN_POSITIVES = 200, 20


def operating_points(label: str) -> pd.DataFrame:
    """Alert-volume vs. recall trade-off table for the active split (see _operating_points)."""
    return _operating_points(label, active_split())  # Cho: split is part of the cache key


@st.cache_data
def _operating_points(label: str, split: str) -> pd.DataFrame:
    """Alert-volume vs. missed-transfer trade-off: watchlist = top X% of risk scores.

    Cutoffs are the top-X% quantiles of the validation scores (tune.py's m5_val_predictions.csv), for both splits;
    on test they are applied unchanged and only the metrics (recall, precision, alerts) come from the
    test scores (final_eval.py's m6_test_predictions.csv)."""  # Cho
    df = load_data(split)
    p, y = df[f"p_{label}"].to_numpy(), df[label].to_numpy().astype(bool)
    p_val = pd.read_csv(VAL_PREDICTIONS, usecols=[SCORE_COLS["val"][label]]).iloc[:, 0].to_numpy()
    rows = []
    for frac in OPERATING_FRACS:
        k = int(np.ceil(frac * len(p_val)))
        thr = float(np.sort(p_val)[::-1][k - 1])  # same cutoff rule as models/score.py, never recomputed on test
        flag = p >= thr
        tp = int((y & flag).sum())
        rows.append({"top_frac": frac, "threshold": thr, "recall": tp / y.sum(), "precision": tp / flag.sum(),
                     "missed_share": 1 - tp / y.sum(), "alerts_per_100": 100 * flag.mean()})
    return pd.DataFrame(rows)


@st.cache_data
def load_spec() -> dict:
    """Load categories.json: the numeric feature list and categorical levels the models expect."""
    return json.loads((ART / "categories.json").read_text(encoding="utf-8"))


def contributions(label: str, rows: pd.DataFrame) -> pd.DataFrame:
    """Per-feature contributions (log-odds, LightGBM pred_contrib) for each row; the bias term is dropped."""
    spec = load_spec()
    X = to_tree_frame(rows, spec["numeric"], spec["categories"])
    contrib = load_models()[label].predict(X, pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], columns=X.columns, index=rows.index)


def drivers_text(contrib: pd.Series, values: pd.Series, n: int = 3) -> str:
    """Text listing the top n features pushing risk up, each with its value."""
    top = contrib[contrib > 0].nlargest(n)
    if top.empty:
        return "—"
    return " · ".join(f"{pretty(f)} {fmt_value(f, values[f])}" for f in top.index)


def group_stats(label: str, threshold: float, by: tuple[str, ...]) -> pd.DataFrame:
    """Per-group flag rate, recall and precision on the active split (see _group_stats)."""
    return _group_stats(label, threshold, by, active_split())  # Cho: split is part of the cache key


@st.cache_data
def _group_stats(label: str, threshold: float, by: tuple[str, ...], split: str) -> pd.DataFrame:
    """Flag rate, recall and precision per group (one or two grouping columns) on the active split.

    A snapshot is flagged when its risk is at or above `threshold`. `small` marks groups with
    fewer than MIN_GROUP_N snapshots or MIN_POSITIVES transfers, whose rates are noisy.
    """
    df = load_data(split)
    keys = [df[c] if isinstance(df[c].dtype, pd.CategoricalDtype) else df[c].fillna("missing") for c in by]
    d = pd.DataFrame({"y": df[label].astype(bool), "f": df[f"p_{label}"] >= threshold})
    d["tp"] = d.y & d.f
    out = d.groupby(keys, observed=True).agg(n=("y", "size"), positives=("y", "sum"),
                                              flagged=("f", "sum"), caught=("tp", "sum")).reset_index()
    out.columns = [*by, *out.columns[len(by):]]
    out["flag_rate"] = out.flagged / out.n
    out["recall"] = out.caught / out.positives.where(out.positives > 0)
    out["precision"] = out.caught / out.flagged.where(out.flagged > 0)
    out["small"] = (out.n < MIN_GROUP_N) | (out.positives < MIN_POSITIVES)
    return out


def time_recall(label: str, threshold: float) -> pd.DataFrame:
    """Recall by time-to-transfer on the active split (see _time_recall)."""
    return _time_recall(label, threshold, active_split())  # Cho: split is part of the cache key


@st.cache_data
def _time_recall(label: str, threshold: float, split: str) -> pd.DataFrame:
    """Recall among transferred patients by how soon the transfer happens after the snapshot."""
    df = load_data(split)
    horizon = int(label[2:-1])
    pos = df[df[label].astype(bool)]
    band = pd.cut(pos.hours_to_icu, [b for b in TIME_BINS if b <= horizon] or [0, horizon], include_lowest=True)
    t = (pos[f"p_{label}"] >= threshold).groupby(band, observed=True).agg(["size", "sum"])
    return pd.DataFrame({"band": [f"{int(i.left)}-{int(i.right)} h" if i.left > 0 else f"0-{int(i.right)} h"
                                  for i in t.index], "positives": t["size"].values, "caught": t["sum"].values,
                         "recall": (t["sum"] / t["size"]).values, "small": t["size"].values < MIN_POSITIVES})
