"""Loads the frozen final pipeline (artifacts/final_pipeline.joblib) and scores patient rows.

This is the only code that calls the saved LightGBM models directly. Every part of the
dashboard that needs a risk score -- the watchlist, the patient-detail page, the recommendation
form -- goes through load_pipeline()/predict()/contributions() here, so what the user sees
always matches the single pipeline icu_forecast.models.final_eval evaluated on the test set
(M6 Section 5.2: no training-serving skew between what was tested and what is served).

The pipeline file bundles, for each label in icu_forecast.prepare.LABELS:
    numeric, categories   the to_tree_frame schema (training-split feature list and categorical
                           levels) the models were fit with
    models[label]          the fitted LightGBM model, refit on train+val by final_eval.py
    thresholds[label]      the watchlist threshold and its validation-split metrics, frozen at
                           M5 (icu_forecast.models.score's original run) and carried forward
                           unchanged -- never recomputed after refitting on more data
"""

import joblib
import pandas as pd

from icu_forecast.config import load_config
from icu_forecast.prepare import LABELS, to_tree_frame

_CFG = load_config()
PIPELINE_PATH = _CFG["paths"]["artifacts"] / "final_pipeline.joblib"


def load_pipeline() -> dict:
    if not PIPELINE_PATH.exists():
        raise FileNotFoundError(
            f"{PIPELINE_PATH} not found. Run `python -m icu_forecast.models.final_eval` first, "
            "or download it from a GitHub release of this repository (see README)."
        )
    return joblib.load(PIPELINE_PATH)


def predict(rows: pd.DataFrame, pipeline: dict | None = None) -> dict[str, pd.DataFrame]:
    """Risk, watchlist threshold and flag for each horizon, one row per row of `rows`."""
    pipeline = pipeline or load_pipeline()
    X = to_tree_frame(rows, pipeline["numeric"], pipeline["categories"])
    out = {}
    for label in LABELS:
        model = pipeline["models"][label]
        thr = pipeline["thresholds"][label]["threshold"]
        p = model.predict_proba(X)[:, 1]
        out[label] = pd.DataFrame({"risk": p, "threshold": thr, "flagged": p >= thr}, index=rows.index)
    return out


def contributions(label: str, rows: pd.DataFrame, pipeline: dict | None = None) -> pd.DataFrame:
    """Per-feature LightGBM contributions (log-odds, pred_contrib), bias term dropped."""
    pipeline = pipeline or load_pipeline()
    X = to_tree_frame(rows, pipeline["numeric"], pipeline["categories"])
    model = pipeline["models"][label]
    contrib = model.predict(X, pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], columns=X.columns, index=rows.index)
