"""Patient detail: admission history, risk trajectory over a scored admission, what drives the score, lab trends.

Any of the patient's admissions can be opened. Admissions with 08:00 ward-day snapshots in
the study cohort get the full risk view; the others (e.g. a first or planned admission, or a
direct ICU admission) have no risk score and are shown as recorded history only.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import (COMORBIDITIES, DRUG_CLASSES, HORIZONS, LABS, LOWERS, MUTED, RAISES, SERIES, admission_rows,
                    active_split, contributions, drivers_available, fmt_value, icd_titles, load_admissions, load_data, load_val, val_summary, pretty,
                    require_artifacts)

require_artifacts()
# ---- Load scored snapshots, thresholds and the full admission history ----
df = load_val()
thresholds = val_summary()
admissions_all = load_admissions()
DAY = pd.Timedelta(days=1)


@st.cache_data(show_spinner=False)
def patient_index(split: str) -> pd.DataFrame:  # Cho: split is part of the cache key
    """One row per patient, highest peak 24 h risk first, for the patient picker."""
    g = load_data(split).groupby("subject_id").agg(
        peak24=("p_y_24h", "max"), flag24=("flag_y_24h", "max"), flag48=("flag_y_48h", "max"))
    g["ever_flagged"] = (g.flag24 == 1) | (g.flag48 == 1)
    return g.sort_values("peak24", ascending=False)


def lab_figure(series: dict[str, pd.DataFrame], icu_day: float | None, mode: str) -> go.Figure:
    """Small multiples, one per lab; each frame has columns x (day of stay) and y (value)."""
    ncols = 2
    nrows = int(np.ceil(len(series) / ncols))
    fig = make_subplots(rows=nrows, cols=ncols, vertical_spacing=0.16 if nrows > 1 else 0.1,
                        subplot_titles=[f"{LABS[k][0]} ({LABS[k][1]})" if LABS[k][1] else LABS[k][0] for k in series])
    for i, (k, s) in enumerate(series.items()):
        r, c = i // ncols + 1, i % ncols + 1
        lo, hi = LABS[k][2]
        fig.add_hrect(y0=lo, y1=hi, fillcolor=MUTED, opacity=0.15, line_width=0, row=r, col=c)
        fig.add_trace(go.Scatter(
            x=s.x, y=s.y, mode=mode, connectgaps=True, showlegend=False,
            line=dict(color=SERIES["y_24h"], width=2), marker=dict(size=8),
            hovertemplate=f"{LABS[k][0]} %{{y:.3g}}<br>day %{{x:.1f}}<extra></extra>",
        ), row=r, col=c)
        if icu_day is not None:
            fig.add_vline(x=icu_day, line=dict(color=MUTED, width=1, dash="dot"), row=r, col=c)
    fig.update_xaxes(title_text="Day of stay", row=nrows)
    fig.update_layout(height=260 * nrows, margin=dict(l=0, r=10, t=40, b=40))
    return fig


def info_cards(items: list[tuple[str, str] | tuple[str, str, str]]) -> None:
    """A row of bordered label/value cards; unlike st.metric, long values (ward names) wrap instead of truncating."""
    for col, (label, value, *sub) in zip(st.columns(len(items)), items):
        with col.container(border=True, height="stretch"):
            st.caption(label)
            st.markdown(f"**{value}**")
            if sub:
                st.caption(sub[0])


def diagnoses_table(hadm_id: int) -> pd.DataFrame:
    """ICD codes with readable titles for one admission."""
    dx = admission_rows("diagnoses", hadm_id)
    titles = icd_titles()
    return pd.DataFrame({"ICD code": dx.icd_code.values,
                         "Diagnosis": dx.icd_code.map(titles).fillna("—").values})


# ---- sidebar: patient and admission --------------------------------------------------
# The two pickers are keyed widgets (pd_subject, pd_hadm) so a user's choice is never reset by a
# changing default. The watchlist hands over its pick via nav_subject / nav_hadm; selected_* remember
# the last choice across page switches (Streamlit drops a keyed widget's state when its page isn't shown).
for k in ("subject", "hadm"):
    if (v := st.session_state.pop(f"nav_{k}", None)) is not None:
        st.session_state[f"pd_{k}"] = v

with st.sidebar:
    st.header("Patient")
    ever_flagged = st.toggle("Only patients ever flagged", value=True)
    idx = patient_index(active_split())
    if st.session_state.get("pd_subject") not in idx.index:
        remembered = st.session_state.get("selected_subject")
        st.session_state.pd_subject = remembered if remembered in idx.index else int(idx.index[0])
    current = st.session_state.pd_subject
    keep = idx.ever_flagged | (idx.index == current) if ever_flagged else slice(None)
    subject = st.selectbox(
        "Patient (subject_id)", idx[keep].index.tolist(), key="pd_subject",
        format_func=lambda s: f"{s}  ·  peak 24 h risk {idx.at[s, 'peak24']:.1%}",
    )
    if subject != st.session_state.get("selected_subject"):
        st.session_state.selected_subject = subject
        st.session_state.pop("selected_hadm", None)
        st.session_state.pop("selected_snapshot", None)

    history = admissions_all[admissions_all.subject_id == subject].sort_values("admittime", ascending=False)
    scored = set(df.loc[df.subject_id == subject, "hadm_id"])
    hadm_options = history.hadm_id.tolist()
    by_id = history.set_index("hadm_id")
    order = {h: len(hadm_options) - i for i, h in enumerate(hadm_options)}  # 1 = first admission
    if st.session_state.get("pd_hadm") not in hadm_options:
        remembered = st.session_state.get("selected_hadm")  # else the most recent admission with a risk score
        st.session_state.pd_hadm = remembered if remembered in hadm_options else next(
            h for h in hadm_options if h in scored)
    hadm = st.selectbox(
        f"Admission (hadm_id) · {len(hadm_options)} on record", hadm_options, key="pd_hadm",
        format_func=lambda h: (f"#{order[h]} · {h} · {by_id.at[h, 'admittime']:%Y-%m-%d} · "
                               f"{'risk scored' if h in scored else 'history only'}"),
        help="Newest first. 'History only' admissions have no 08:00 ward snapshot in the study cohort, "
             "so there is no risk score for them.",
    )
    if hadm != st.session_state.get("selected_hadm"):
        st.session_state.selected_hadm = hadm
        st.session_state.pop("selected_snapshot", None)
    show_outcome = st.toggle("Show actual outcome (retrospective)", value=True)

# ---- Page header for the selected patient ----
adm = by_id.loc[hadm]
patient_rows = df[df.subject_id == subject]
sex = "M" if patient_rows.gender_male.iloc[0] else "F"

st.title(f"Patient Information ({subject})")
st.caption(f"Sex {sex} · admission #{order[hadm]} of {len(hadm_options)} on record · "
           f"{sum(h in scored for h in hadm_options)} with a risk score")

# fixed key: the expander keeps its identity (and the user's open/closed state) when the admission changes,
# instead of being re-mounted, which briefly showed a stale second copy of the table
# ---- Admission history table (click a row to switch admission) ----
with st.expander(f"Admission history ({len(hadm_options)})", icon=":material/history:", expanded=True,
                 key="history_expander"):
    hist_table = pd.DataFrame({
        "#": [order[h] for h in history.hadm_id],
        "Admission": history.hadm_id.astype(str).values,
        "Admitted": history.admittime.dt.strftime("%Y-%m-%d").values,
        "Length of stay (d)": history.los_days.round(1).values,
        "Type": history.admission_type.values,
        "Discharged to": history.discharge_location.fillna("—").values,
        "ICU stay": np.where(history.has_icu, "Yes", "No"),
        "Risk score": np.where(history.hadm_id.isin(scored), "Yes", "—"),
    })
    current_row = hadm_options.index(hadm)
    styled = hist_table.style.apply(
        lambda r: ["background-color: rgba(42, 120, 214, 0.18); font-weight: 600" if r.name == current_row else ""
                   for _ in r], axis=1)
    def open_clicked_admission(row_ids: list[int] = hadm_options) -> None:
        """on_select callback: runs before the rerun, so it can set the sidebar picker directly.

        Cell selection means no checkbox column and a click on any cell of a row opens it. The table
        key is fixed and there is no extra st.rerun(): a key that changed with the admission made
        every click mount a new table, and a double-click stacked stale copies until the reruns ended.
        """
        cells = st.session_state.history_table.selection.cells
        if cells and row_ids[cells[0][0]] != st.session_state.get("pd_hadm"):
            st.session_state.pd_hadm = row_ids[cells[0][0]]

    st.dataframe(styled, hide_index=True, width="stretch", on_select=open_clicked_admission,
                 selection_mode="single-cell", key="history_table",
                 column_config={"Discharged to": st.column_config.TextColumn(width="medium"),
                                "Length of stay (d)": st.column_config.NumberColumn(format="%.1f")})
    st.caption("Click anywhere in a row to open that admission; the highlighted row is the one shown below. Dates are "
               "MIMIC-IV shifted dates: consistent within a patient, not real calendar dates.")


# ---- history-only admission ----------------------------------------------------------
def render_history_only() -> None:
    """Page body for an admission with no scored snapshots: show its history and why it was not scored."""
    if adm.in_cohort:
        reason = "it is in the study cohort but the patient was never on a ward at an 08:00 snapshot"
    else:
        reason = ("it is not in the study cohort (for example a first admission, a planned admission, "
                  "or a direct ICU admission)")
    st.info(f"Admission {hadm} has no risk score because {reason}. Showing its recorded history.",
            icon=":material/history:")

    info_cards([
        ("Admitted", f"{adm.admittime:%Y-%m-%d}"),
        ("Length of stay", f"{adm.los_days:.1f} d"),
        ("Admission type", adm.admission_type if pd.notna(adm.admission_type) else "—"),
        ("ICU stay", "Yes" if adm.has_icu else "No"),
        ("Discharged to", adm.discharge_location if pd.notna(adm.discharge_location) else "—"),
    ])
    if pd.notna(adm.admission_location):
        st.caption(f"Admitted via {adm.admission_location}"
                   + (" · died in hospital" if adm.hospital_expire_flag == 1 else ""))

    if adm.in_cohort:
        transfers = admission_rows("transfers", hadm).sort_values("intime")
        if not transfers.empty:
            st.subheader("Units during the stay")
            st.dataframe(pd.DataFrame({
                "Unit": transfers.careunit.values,
                "From day": ((transfers.intime - adm.admittime) / DAY).round(1).values,
                "To day": ((transfers.outtime - adm.admittime) / DAY).round(1).values,
                "Kind": np.select([transfers.is_icu, transfers.is_ward], ["ICU", "Ward"], "Other"),
            }), hide_index=True, width="stretch", column_config={"Unit": st.column_config.TextColumn(width="large")})

        labs = admission_rows("labs", hadm)
        if not labs.empty:
            st.subheader("Lab trends")
            labs = labs.assign(x=(labs.charttime - adm.admittime) / DAY, y=labs.valuenum).sort_values("x")
            available = [k for k in LABS if (labs.lab == k).any()]
            default = [k for k in ("lactate", "creatinine", "wbc", "hemoglobin") if k in available] or available[:4]
            picked = st.multiselect("Labs", available, default=default, format_func=lambda k: LABS[k][0],
                                    key="history_labs")
            if picked:
                st.plotly_chart(lab_figure({k: labs[labs.lab == k] for k in picked}, None, "lines+markers"),
                                width="stretch")
                st.caption("Every recorded result. Shaded band: typical adult reference range.")

        rx = admission_rows("prescriptions", hadm)
        if not rx.empty:
            with st.expander("Medication orders by class", icon=":material/medication:"):
                classes = ["antibiotic", "vasopressor", "diuretic", "opioid", "insulin", "anticoagulant", "acei"]
                counts = rx[classes].sum().astype(int)
                counts.index = [k.replace("_", " ").capitalize() for k in counts.index]
                counts["All orders"] = len(rx)
                counts["IV orders"] = int(rx.iv.sum())
                st.dataframe(counts.rename("Orders").to_frame(), width="stretch")
    else:
        st.caption("Unit transfers, labs, and medication orders were only extracted for study-cohort admissions.")

    dx = diagnoses_table(hadm)
    st.subheader(f"Diagnoses coded at discharge ({len(dx)})")
    if dx.empty:
        st.caption("No diagnoses on record for this admission.")
    else:
        st.dataframe(dx, hide_index=True, width="stretch")


# ---- scored admission ----------------------------------------------------------------
def render_scored() -> None:
    """Page body for a scored admission: risk over time, flags, drivers, labs and clinical record."""
    pt = df[df.hadm_id == hadm].sort_values("snapshot_time").reset_index(drop=True)
    last = pt.iloc[-1]
    st.caption(f"Admission {hadm} · {last.admission_type} via {last.admission_location} · "
               f"{len(pt)} ward-day snapshot{'s' if len(pt) != 1 else ''} at 08:00")

    info_cards([
        ("Age / sex", f"{last.age} / {sex}"),
        ("Ward (latest)", last.careunit),
        ("Service", last.curr_service or "—"),
        ("Prior admissions (365 d)", f"{int(last.n_prior_adm_365d)}", f"{int(last.n_prior_adm_total)} in total"),
        ("Prior ICU stay", "Yes" if last.prior_icu_any else "No"),
    ])
    hx = [name for key, name in COMORBIDITIES.items() if last[f"hx_{key}"]]
    st.markdown("**History from earlier admissions:** " + (", ".join(hx) if hx else "none recorded"))

    icu_day = None
    if pd.notna(last.first_icu_time):
        icu_day = (last.first_icu_time - last.admittime) / DAY
    if show_outcome:
        if icu_day is not None:
            st.warning(f"Transferred to the ICU on day {icu_day:.1f} of the stay.", icon=":material/emergency:")
        elif pd.notna(last.deathtime):
            st.error("Died on the ward without an ICU transfer.", icon=":material/info:")
        else:
            st.success("Discharged without an ICU transfer.", icon=":material/check_circle:")
    marker_day = icu_day if show_outcome else None

    # risk trajectory
    st.subheader("Risk over the stay")
    m = st.columns(2)
    for col, (name, label) in zip(m, HORIZONS.items()):
        p = pt[f"p_{label}"]
        prev = p.iloc[-2] if len(p) > 1 else None
        status = "🔴 Watch" if pt[f"flag_{label}"].iloc[-1] else "Below threshold"
        col.metric(f"{name} risk, latest snapshot · {status}", f"{p.iloc[-1]:.1%}",
                   f"{(p.iloc[-1] - prev) * 100:+.1f} pts vs previous day" if prev is not None else None,
                   delta_color="inverse")

    fig = go.Figure()
    # Cho: the two horizons have nearby risks and thresholds, so separate them: the 24 h threshold label goes
    # below its line and the 48 h label above its own, and the markers use different shapes and sizes
    # (a hollow diamond for 48 h) so that points at the same x do not hide each other.
    style = {"y_24h": dict(pos="bottom left", symbol="circle", size=9, fill=SERIES["y_24h"]),
             "y_48h": dict(pos="top left", symbol="diamond-open", size=11, fill=SERIES["y_48h"])}
    for name, label in HORIZONS.items():
        thr = thresholds[label]["threshold"]
        fig.add_hline(y=thr * 100, line=dict(color=SERIES[label], width=1, dash="dash"), opacity=0.7,
                      annotation_text=f"{name} watch threshold {thr:.1%}", annotation_position=style[label]["pos"],
                      annotation_font_color=SERIES[label])  # Cho: label in its series colour, not grey
        fig.add_trace(go.Scatter(
            x=pt.day_of_stay, y=pt[f"p_{label}"] * 100, name=f"{name} risk", mode="lines+markers",
            line=dict(color=SERIES[label], width=2),
            marker=dict(size=style[label]["size"], symbol=style[label]["symbol"],
                        line=dict(width=2, color=SERIES[label]), color=style[label]["fill"]),
            customdata=pt.careunit,
            hovertemplate=f"{name} risk %{{y:.1f}}%<br>day %{{x:.1f}} · %{{customdata}}<extra></extra>",
        ))
    if marker_day is not None:
        fig.add_vline(x=marker_day, line=dict(color=MUTED, width=1.5, dash="dot"),
                      annotation_text="ICU transfer", annotation_position="top right")
    fig.update_layout(height=340, margin=dict(l=0, r=10, t=30, b=40), hovermode="x unified",
                      xaxis_title="Day of stay", yaxis_title="Predicted risk (%)",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_yaxes(rangemode="tozero")
    st.plotly_chart(fig, width="stretch")

    # drivers
    st.subheader("What drives the score")
    day_labels = [f"Day {d:.1f}" for d in pt.day_of_stay]  # Cho: also used by the medication table below
    if not drivers_available():  # Cho: neither tune.py's tuned model nor final_eval's refit is saved as a file
        st.info("Risk drivers are not shown: the validation scores (tune.py) and test scores (final_eval.py) "
                "come from models that are not saved, so drivers from the saved train-only model "
                "would not match the scores.")
    else:
        default_i = len(pt) - 1
        if (snap := st.session_state.get("selected_snapshot")) is not None and (pt.snapshot_time == snap).any():
            default_i = int(np.flatnonzero(pt.snapshot_time == snap)[0])
        d1, d2 = st.columns([3, 1])
        pick = d1.select_slider("Snapshot", options=range(len(pt)), value=default_i,
                                format_func=lambda i: day_labels[i], disabled=len(pt) == 1)
        h = d2.radio("Horizon", list(HORIZONS), horizontal=True, key="detail_horizon")
        label = HORIZONS[h]
        row = pt.iloc[[pick]]
        contrib = contributions(label, row).iloc[0]
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:12])[::-1]
        values = [fmt_value(f, row.iloc[0][f]) for f in top.index]
        st.caption(f"{day_labels[pick]} · {h} risk **{row.iloc[0][f'p_{label}']:.1%}**. Bars show how much each "
                   "feature pushes this patient's score up (red) or down (blue) relative to the average ward patient, "
                   "in log-odds. Twelve largest shown.")
        fig = go.Figure(go.Bar(
            x=top.values, y=[f"{pretty(f)} = {v}" for f, v in zip(top.index, values)], orientation="h",
            marker_color=[RAISES if v > 0 else LOWERS for v in top.values],
            hovertemplate="%{y}<br>contribution %{x:+.3f} log-odds<extra></extra>",
        ))
        fig.add_vline(x=0, line=dict(color=MUTED, width=1))
        fig.update_layout(height=40 * len(top) + 60, margin=dict(l=0, r=10, t=10, b=40), bargap=0.35,
                          xaxis_title="Contribution to risk (log-odds)  ← lowers · raises →", yaxis_title=None)
        st.plotly_chart(fig, width="stretch")

    # labs
    st.subheader("Lab trends")
    available = [k for k in LABS if pt[f"{k}_last"].notna().any()]
    default = [k for k in ("lactate", "creatinine", "wbc", "hemoglobin") if k in available] or available[:4]
    picked = st.multiselect("Labs", available, default=default, format_func=lambda k: LABS[k][0], key="scored_labs")
    if picked:
        series = {k: pd.DataFrame({"x": pt.day_of_stay, "y": pt[f"{k}_last"]}) for k in picked}
        st.plotly_chart(lab_figure(series, marker_day, "lines+markers"), width="stretch")
        st.caption("Latest value before each 08:00 snapshot. Shaded band: typical adult reference range.")

    with st.expander("New medication orders in the 24 h before each snapshot", icon=":material/medication:"):
        meds = pt[[f"rx_{c}_24h" for c in DRUG_CLASSES] + ["rx_new_24h", "rx_iv_new_24h"]].copy()
        meds.columns = [pretty(c).replace(" (24 h)", "") for c in meds.columns]
        meds.index = day_labels
        st.dataframe(meds.T.astype("Int64"), width="stretch")

    if show_outcome:
        with st.expander("Diagnoses coded at discharge", icon=":material/description:"):
            st.caption("Coded after discharge, so not available to the model at 08:00.")
            st.dataframe(diagnoses_table(hadm), hide_index=True, width="stretch")


# ---- Dispatch: scored admission -> risk view, otherwise history only ----
if hadm in scored:
    render_scored()
else:
    render_history_only()
