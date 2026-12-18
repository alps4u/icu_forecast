"""Recommendation: enter a ward patient, see the model's ICU-transfer risk, and chat with Gemini about next steps.

The LightGBM models score the entered values (same models and thresholds as the Watchlist page);
Gemini explains the score and suggests what to monitor or escalate. Gemini settings: app/recommend.py.
"""

import streamlit as st
from google.genai import errors as genai_errors

from common import COMORBIDITIES, DRUG_CLASSES, LABS, load_spec, pretty, require_artifacts
from recommend import FORM_LABS, gemini_ready, gemini_settings, patient_context, score_patient, stream_reply


def _pick(options: list[str], preferred, fallback: str) -> int:
    """Index of `preferred` in `options` if it's there, else of `fallback`, else 0."""
    if preferred in options:
        return options.index(preferred)
    return options.index(fallback) if fallback in options else 0


# ---- Setup: feature schema, Gemini settings and session state ----
require_artifacts()
spec = load_spec()
settings = gemini_settings()

st.session_state.setdefault("rec_entry", None)
st.session_state.setdefault("rec_scores", None)
st.session_state.setdefault("rec_messages", [])

# A patient picked from the Watchlist (its "ICU within ..." column) lands here already scored --
# see pages/watchlist.py and recommend.entry_from_row -- so there is something to show and chat
# about immediately, before the user types or edits anything.
prefill = st.session_state.pop("rec_prefill", None)
if prefill is not None:
    st.session_state.rec_entry = prefill
    st.session_state.rec_scores = score_patient(prefill)
    st.session_state.rec_messages = []
    st.session_state.pop("rec_suggestion", None)
    for lab in FORM_LABS:
        st.session_state.pop(f"rec_lab_{lab}", None)  # keyed lab widgets: drop any previously typed values
# Form defaults come from the last entered or prefilled patient
defaults = st.session_state.rec_entry or {}

# Canned questions offered as chips in the chat
SUGGESTIONS = {  # id: (chip label, prompt sent)
    "summary": (":material/summarize: Summarize risk and recommendations",
                "Summarize this patient's ICU-transfer risk for both horizons -- stating the predicted risk, "
                "the watchlist threshold, and whether they are flagged (above/below threshold) for each -- "
                "then give your main recommendations."),
    "monitoring": (":material/monitor_heart: Monitoring plan for the next 24 h",
                   "What should be monitored or reassessed for this patient over the next 24 hours, "
                   "and what would trigger escalation?"),
    "drivers": (":material/query_stats: Why is the risk at this level?",
                "Explain which factors drive this patient's predicted risk and which of them could be acted on."),
}

# ---- Page header and data-privacy warning ----
st.title("Recommendation")
st.caption("Enter a ward patient's current data. The LightGBM models score it, and Gemini suggests next steps "
           "based on that score. Research prototype, not for clinical use.")
st.warning(
    "Whatever you enter here, including the notes, is sent to Google's Gemini API. Do not enter MIMIC-IV records "
    "or other identifiable patient data unless your Gemini setup is allowed under the PhysioNet data use "
    "agreement (for example, Vertex AI with data retention turned off).",
    title="Data leaves this machine", icon=":material/cloud_upload:")

# Layout: patient form (left), risk and chat (right)
form_col, chat_col = st.columns([2, 3], gap="large")

# ------------------------------------------------------------------------------------------- patient form
with form_col:
    with st.form("rec_patient_form", border=True):
        st.subheader("Patient information")
        c1, c2 = st.columns(2)
        age = c1.number_input("Age (years)", min_value=18, max_value=110, value=int(defaults.get("age", 65)), step=1)
        sex = c2.segmented_control("Sex", ["Female", "Male"], default=defaults.get("sex", "Female"), required=True)
        careunit = st.selectbox("Ward", spec["categories"]["careunit"],
                                index=_pick(spec["categories"]["careunit"], defaults.get("careunit"), "Medicine"))
        c1, c2 = st.columns(2)
        curr_service = c1.selectbox("Service", spec["categories"]["curr_service"],
                                    index=_pick(spec["categories"]["curr_service"],
                                               defaults.get("curr_service"), "MED"))
        days_since_admit = c2.number_input("Day of stay", min_value=0.0, max_value=200.0,
                                           value=float(defaults.get("days_since_admit", 2.0)), step=0.5,
                                           help="Days since hospital admission at the time of this snapshot.")
        c1, c2 = st.columns(2)
        admission_type = c1.selectbox("Admission type", spec["categories"]["admission_type"],
                                      index=_pick(spec["categories"]["admission_type"],
                                                 defaults.get("admission_type"), "EW EMER."))
        admission_location = c2.selectbox("Admission source", spec["categories"]["admission_location"],
                                          index=_pick(spec["categories"]["admission_location"],
                                                     defaults.get("admission_location"), "EMERGENCY ROOM"))

        st.markdown("**History**")
        c1, c2 = st.columns(2)
        n_adm_365d = c1.number_input("Admissions, past 365 days", min_value=1, max_value=100,
                                     value=int(defaults.get("n_adm_365d", 1)), step=1,
                                     help="Including this admission.")
        n_adm_total = c2.number_input("Admissions, all time", min_value=1, max_value=300,
                                      value=int(defaults.get("n_adm_total", 1)), step=1,
                                      help="Including this admission.")
        prior_icu = st.checkbox("Any prior ICU stay", value=bool(defaults.get("prior_icu", False)))
        comorbidities = st.pills("Comorbidities", list(COMORBIDITIES), selection_mode="multi",
                                 default=defaults.get("comorbidities", []), format_func=lambda k: COMORBIDITIES[k])

        st.markdown("**New orders, last 24 h**")
        c1, c2 = st.columns(2)
        rx_new = c1.number_input("New prescriptions", min_value=0, max_value=100,
                                 value=int(defaults.get("rx_new", 4)), step=1)
        rx_iv_new = c2.number_input("New IV prescriptions", min_value=0, max_value=60,
                                    value=int(defaults.get("rx_iv_new", 1)), step=1)
        drug_classes = st.pills("Drug classes ordered", DRUG_CLASSES, selection_mode="multi",
                                default=defaults.get("drug_classes", []),
                                format_func=lambda c: c.replace("_", " ").replace("acei", "ACE inhibitor")
                                .replace("antibiotic iv", "IV antibiotic"))

        st.markdown("**Latest labs** (leave blank if not measured)")
        labs = {}
        lab_cols = st.columns(2)
        default_labs = defaults.get("labs", {})
        for i, lab in enumerate(FORM_LABS):
            name, unit, _ = LABS[lab]
            labs[lab] = lab_cols[i % 2].number_input(f"{name} ({unit})" if unit else name,
                                                    value=default_labs.get(lab),
                                                    format="%.2f", key=f"rec_lab_{lab}")

        notes = st.text_area("Clinical notes (optional, sent to Gemini only)", value=defaults.get("notes", ""),
                             height=80, placeholder="e.g. new oxygen requirement since last night, RR 24")
        submitted = st.form_submit_button("Score patient", icon=":material/calculate:", type="primary",
                                          width="stretch")

    if submitted:
        entry = {
            "age": int(age), "sex": sex, "careunit": careunit, "curr_service": curr_service,
            "days_since_admit": float(days_since_admit), "admission_type": admission_type,
            "admission_location": admission_location, "n_adm_365d": int(n_adm_365d), "n_adm_total": int(n_adm_total),
            "prior_icu": prior_icu, "comorbidities": comorbidities or [], "rx_new": int(rx_new),
            "rx_iv_new": int(rx_iv_new), "drug_classes": drug_classes or [], "labs": labs, "notes": notes,
        }
        st.session_state.rec_entry = entry
        st.session_state.rec_scores = score_patient(entry)
        st.session_state.rec_messages = []  # a new patient starts a new conversation
        st.session_state.pop("rec_suggestion", None)  # and must not re-send the last suggestion picked

# ------------------------------------------------------------------------------------------- risk + chat
with chat_col:
    entry, scores = st.session_state.rec_entry, st.session_state.rec_scores
    if scores is None:
        st.info("Fill in the patient information and select **Score patient** to start.",
                icon=":material/arrow_back:")
        st.stop()

    with st.container(horizontal=True):
        for label, name in (("y_24h", "24 h"), ("y_48h", "48 h")):
            s = scores[label]
            st.metric(f"{name} transfer risk", f"{s['risk']:.1%}", border=True,
                      delta=f"{s['risk'] / s['prevalence']:.1f}× base rate", delta_color="off",
                      help=f"Watchlist threshold {s['threshold']:.1%} (top 10% of validation risk); "
                           f"base rate {s['prevalence']:.1%}.")
    flagged = [name for label, name in (("y_24h", "24 h"), ("y_48h", "48 h")) if scores[label]["flagged"]]
    if flagged:
        st.error(f"On the watchlist ({' and '.join(flagged)}).", icon=":material/flag:")
    else:
        st.success("Below the watchlist threshold at both horizons.", icon=":material/check_circle:")
    raises = scores["y_24h"]["raises"]
    if raises:
        st.caption("Raises 24 h risk most: " + " · ".join(pretty(f) for f, _ in raises[:3]))

    st.subheader("Ask about this patient")
    st.markdown(":red[The answers below are recommendations from Gemini to review further monitoring and "
                "medication changes, based on this project's prediction (the risk scores above). If you ask to "
                "predict a patient's risk, its answer is based on the foundation model, "
                "so it may differ from this project's analysis.]")
    if not gemini_ready(settings):
        st.info(
            "Add your Gemini API key to `.streamlit/secrets.toml` (copy `.streamlit/secrets.toml.example`), "
            "or set the `GEMINI_API_KEY` environment variable, then reload the page.",
            title="Gemini is not configured", icon=":material/key:")
        st.stop()

    context = patient_context(entry, scores)
    messages = st.session_state.rec_messages
    chat_box = st.container(height=520, border=True)
    with chat_box:
        for m in messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

    prompt = st.chat_input("Ask about this patient's risk or next steps", key="rec_chat", submit_mode="disable")
    if not messages:
        suggestions = st.empty()
        picked = suggestions.pills("Suggested questions", list(SUGGESTIONS), label_visibility="collapsed",
                                   format_func=lambda k: SUGGESTIONS[k][0], key="rec_suggestion")
        if not prompt:
            # Nothing typed or picked yet: open with a summary automatically instead of waiting on
            # the user to ask the first question.
            prompt = SUGGESTIONS[picked][1] if picked else SUGGESTIONS["summary"][1]
        suggestions.empty()

    if prompt:
        messages.append({"role": "user", "content": prompt})
        with chat_box:
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                try:
                    reply = st.write_stream(stream_reply(settings, context, messages))
                except genai_errors.APIError as e:
                    reply = None
                    messages.pop()  # drop the unanswered question so the user can retry it
                    st.error(f"Gemini request failed ({e.code}): {e.message}", icon=":material/error:")
        if reply is not None:
            messages.append({"role": "assistant", "content": reply if isinstance(reply, str) else "".join(reply)})

    with st.expander("What is sent to Gemini", icon=":material/visibility:"):
        st.caption(f"Model: `{settings['model']}` via {'Vertex AI' if settings['use_vertex'] else 'Gemini API'}")
        st.code(context, language=None, wrap_lines=True)
    def clear_conversation() -> None:
        st.session_state.rec_messages = []
        st.session_state.pop("rec_suggestion", None)

    if messages:
        st.button("Clear conversation", icon=":material/delete_sweep:", on_click=clear_conversation)
