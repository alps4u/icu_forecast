"""Recommendation chatbot helpers: score a hand-entered patient with the LightGBM models, then ask Gemini.

The risk numbers and drivers come from icu_forecast.predict, the same frozen pipeline
(artifacts/final_pipeline.joblib) the Watchlist page and tests/test_app.py use;
Gemini only explains them and suggests next steps -- it never produces the risk score itself.

Gemini settings are read from `.streamlit/secrets.toml` (see `.streamlit/secrets.toml.example`) or
from environment variables of the same name:
    GEMINI_API_KEY   API key from Google AI Studio (Gemini Developer API)
    GEMINI_MODEL     model name (default below)
    GEMINI_USE_VERTEX, GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION
                     use Gemini on Vertex AI (Google Cloud credentials) instead of an API key
"""

import os
from collections.abc import Iterator

import numpy as np
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

from common import COMORBIDITIES, DRUG_CLASSES, LABELS, contributions, fmt_value, load_spec, load_thresholds, pretty
from icu_forecast import predict

DEFAULT_MODEL = "gemini-3.5-flash-lite"  # gemini-2.5-flash is retired for new API keys (Gemini API 404)
# labs offered in the form: the common ward panel plus the ones the model leans on most
FORM_LABS = ["lactate", "creatinine", "bun", "wbc", "hemoglobin", "platelets", "sodium", "potassium",
             "bicarbonate", "glucose", "albumin", "inr", "troponin_t", "ph"]

SYSTEM_PROMPT = """You are acting as the treating physician reviewing this ward patient, inside a research \
prototype that predicts unplanned ward-to-ICU transfer within 24 and 48 hours (LightGBM trained on \
MIMIC-IV, IE7275 Group A).

You receive one hospital ward patient: the values a clinician entered, the model's predicted transfer risk, \
the watchlist threshold, and the features that push the risk up or down (LightGBM contributions).

How to answer:
- Speak like a physician giving their read of the case: a direct clinical assessment and a clear \
recommendation, not a wall of disclaimers. Interpret what the risk score means for this patient -- \
reassuring, concerning, borderline -- rather than just restating the number; weigh that interpretation \
against the model's known precision/recall at this operating point (below).
- Whenever you discuss risk (for either horizon), explicitly state the predicted risk, the watchlist \
threshold, and whether that puts the patient above or below it (flagged or not) -- do not report the risk \
number alone and leave the threshold comparison implicit.
- Ground every statement in the patient data and model output given below when it covers the question. \
For anything outside that data (diet, lifestyle, general medication or food interactions, and the like), \
answer with general clinical knowledge instead of refusing -- relate it to the patient's known conditions \
and orders where relevant (e.g. comorbidities, new prescriptions), and say plainly that it is general \
guidance, not something this patient's data or the model showed.
- Recommendations = what to watch, reassess or escalate: monitoring frequency, labs or vitals worth \
repeating, early-warning / rapid-response triggers, which risk drivers could be acted on, when to re-score, \
plus relevant general guidance (diet, activity, interactions) tied to the patient's conditions and orders. \
Do not give drug doses or definitive diagnoses.
- The model is a screening aid with low precision (only about 4-6 of every 100 flagged snapshots actually \
transfer) and moderate recall (it catches roughly 40-46% of transfers) -- factor that into your read, but \
state your assessment plainly rather than hedging every sentence.
- Values marked "not measured" are missing, not normal; say so where it matters.
- Be concise: short headings and bullet points. Reply in the language the user writes in.
- This is a research prototype, not for clinical use. Mention that once in your first reply."""


# ---------------------------------------------------------------------------------------------- Gemini client
def _setting(name: str, default: str | None = None) -> str | None:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except FileNotFoundError:  # no secrets.toml at all
        pass
    except Exception:  # secrets file present but unreadable -> fall back to env
        pass
    return os.environ.get(name, default)


def gemini_settings() -> dict:
    use_vertex = (_setting("GEMINI_USE_VERTEX", "false") or "").lower() in ("1", "true", "yes")
    return {
        "use_vertex": use_vertex,
        "api_key": _setting("GEMINI_API_KEY") or _setting("GOOGLE_API_KEY"),
        "project": _setting("GOOGLE_CLOUD_PROJECT"),
        "location": _setting("GOOGLE_CLOUD_LOCATION", "us-central1"),
        "model": _setting("GEMINI_MODEL", DEFAULT_MODEL),
    }


def gemini_ready(settings: dict) -> bool:
    return bool(settings["project"]) if settings["use_vertex"] else bool(settings["api_key"])


@st.cache_resource(show_spinner=False)
def gemini_client(use_vertex: bool, api_key: str | None, project: str | None, location: str | None) -> genai.Client:
    if use_vertex:
        return genai.Client(vertexai=True, project=project, location=location)
    return genai.Client(api_key=api_key)


def stream_reply(settings: dict, patient_context: str, history: list[dict]) -> Iterator[str]:
    """Stream Gemini's answer to the last user message; `history` = [{"role": "user"|"assistant", "content"}]."""
    client = gemini_client(settings["use_vertex"], settings["api_key"], settings["project"], settings["location"])
    contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                              parts=[types.Part(text=m["content"])]) for m in history]
    config = types.GenerateContentConfig(
        system_instruction=f"{SYSTEM_PROMPT}\n\n=== Patient and model output ===\n{patient_context}",
        temperature=0.3,
    )
    for chunk in client.models.generate_content_stream(model=settings["model"], contents=contents, config=config):
        if chunk.text:
            yield chunk.text


# ---------------------------------------------------------------------------------------------- patient scoring
def build_patient_row(entry: dict) -> pd.DataFrame:
    """One feature row in the models' schema; anything the form did not ask for stays missing (NaN)."""
    spec = load_spec()
    row: dict = {c: np.nan for c in spec["numeric"]}
    row.update({c: None for c in spec["categories"]})

    row["age"] = entry["age"]
    row["gender_male"] = 1 if entry["sex"] == "Male" else 0
    row["hours_since_admit"] = entry["days_since_admit"] * 24
    row["n_prior_adm_total"] = entry["n_adm_total"]
    row["n_prior_adm_365d"] = entry["n_adm_365d"]
    row["prior_icu_any"] = int(entry["prior_icu"])
    for key in COMORBIDITIES:
        row[f"hx_{key}"] = int(key in entry["comorbidities"])

    row["rx_new_24h"] = entry["rx_new"]
    row["rx_iv_new_24h"] = entry["rx_iv_new"]
    for cls in ("antibiotic", "antibiotic_iv", "vasopressor", "diuretic", "opioid", "insulin", "anticoagulant", "acei"):
        row[f"rx_{cls}_24h"] = int(cls in entry["drug_classes"])
    if row["rx_antibiotic_iv_24h"]:  # an IV antibiotic is also an antibiotic
        row["rx_antibiotic_24h"] = 1

    for lab in FORM_LABS:
        value = entry["labs"].get(lab)
        row[f"{lab}_last"] = np.nan if value is None else value
        row[f"{lab}_count24h"] = 0 if value is None else 1  # one draw entered = one draw in the last 24 h

    for col in spec["categories"]:
        row[col] = entry[col]
    return pd.DataFrame([row])


def entry_from_row(row: pd.Series) -> dict:
    """build_patient_row's inverse: map one common.load_val() feature row to the patient-information
    form's entry schema, so a dataset patient (e.g. picked from the Watchlist) can prefill and score
    the Recommendation page without the user retyping it."""
    return {
        "age": int(row.age), "sex": "Male" if row.gender_male else "Female",
        "careunit": row.careunit, "curr_service": row.curr_service,
        "days_since_admit": float(row.hours_since_admit) / 24,
        "admission_type": row.admission_type, "admission_location": row.admission_location,
        "n_adm_365d": int(row.n_prior_adm_365d), "n_adm_total": int(row.n_prior_adm_total),
        "prior_icu": bool(row.prior_icu_any),
        "comorbidities": [k for k in COMORBIDITIES if row[f"hx_{k}"]],
        "rx_new": int(row.rx_new_24h), "rx_iv_new": int(row.rx_iv_new_24h),
        "drug_classes": [c for c in DRUG_CLASSES if row[f"rx_{c}_24h"]],
        "labs": {lab: (None if pd.isna(row[f"{lab}_last"]) else float(row[f"{lab}_last"])) for lab in FORM_LABS},
        "notes": "",
    }


def score_patient(entry: dict) -> dict:
    """Predicted risk, watchlist flag and top drivers for both horizons.

    Scores through icu_forecast.predict, the same module the Watchlist page and
    tests/test_app.py use, so a hand-entered patient is scored by exactly the pipeline
    icu_forecast.models.final_eval evaluated -- not a second copy of the inference logic.
    """
    rows = build_patient_row(entry)
    preds = predict.predict(rows)
    thresholds = load_thresholds()
    out = {}
    for label in LABELS:
        p = float(preds[label].risk.iloc[0])
        contrib = contributions(label, rows).iloc[0]
        out[label] = {
            "risk": p,
            "threshold": float(preds[label].threshold.iloc[0]),
            "flagged": bool(preds[label].flagged.iloc[0]),
            "prevalence": thresholds[label]["prevalence"],
            "raises": [(f, float(contrib[f])) for f in contrib[contrib > 0].nlargest(5).index],
            "lowers": [(f, float(contrib[f])) for f in contrib[contrib < 0].nsmallest(3).index],
        }
    out["row"] = rows.iloc[0]
    return out


def patient_context(entry: dict, scores: dict) -> str:
    """Plain-text summary handed to Gemini as part of the system instruction."""
    row = scores["row"]
    lines = [
        f"Age {entry['age']}, {entry['sex'].lower()}; ward {entry['careunit']}, service {entry['curr_service']}; "
        f"admission type {entry['admission_type']} from {entry['admission_location']}; "
        f"day {entry['days_since_admit']:.1f} of the stay.",
        f"Admissions in the past 365 days (incl. this one): {entry['n_adm_365d']}; all-time: {entry['n_adm_total']}; "
        f"any prior ICU stay: {'yes' if entry['prior_icu'] else 'no'}.",
        "Comorbidities: " + (", ".join(COMORBIDITIES[k] for k in entry["comorbidities"]) or "none recorded") + ".",
        f"New orders in the last 24 h: {entry['rx_new']} (IV: {entry['rx_iv_new']}); classes: "
        + (", ".join(c.replace("_", " ") for c in entry["drug_classes"]) or "none") + ".",
        "Latest labs: " + "; ".join(f"{pretty(f'{lab}_last')} {fmt_value(f'{lab}_last', row[f'{lab}_last'])}"
                                    for lab in FORM_LABS) + ".",
    ]
    if entry["notes"].strip():
        lines.append(f"Clinician notes: {entry['notes'].strip()}")
    for label, name in (("y_24h", "24 h"), ("y_48h", "48 h")):
        s = scores[label]
        lines.append(
            f"Model, {name} transfer risk: {s['risk']:.1%} (base rate {s['prevalence']:.1%}, "
            f"{s['risk'] / s['prevalence']:.1f}x base rate); watchlist threshold {s['threshold']:.1%} "
            f"(top 10% of validation risk) -> {'ON the watchlist' if s['flagged'] else 'not on the watchlist'}.")
        lines.append("  Pushes risk up: " + "; ".join(
            f"{pretty(f)} = {fmt_value(f, row[f])}" for f, _ in s["raises"]) if s["raises"] else "  Pushes risk up: none")
        lines.append("  Pushes risk down: " + "; ".join(
            f"{pretty(f)} = {fmt_value(f, row[f])}" for f, _ in s["lowers"]) if s["lowers"] else "  Pushes risk down: none")
    return "\n".join(lines)
