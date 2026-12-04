"""Watchlist: this morning's ward patients ranked by predicted risk of unplanned ICU transfer."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import HORIZONS, SERIES, contributions, drivers_text, load_thresholds, load_val, require_artifacts
from recommend import entry_from_row

require_artifacts()
df = load_val()
thresholds = load_thresholds()


@st.cache_data(show_spinner=False)
def draw_census(n: int, seed: int) -> pd.Index:
    """A simulated 08:00 ward census: n distinct patients, one ward-day snapshot each.

    MIMIC-IV shifts every patient's dates independently, so real calendar days cannot be
    reconstructed across patients; sampling snapshots stands in for 'who is on the ward today'.
    """
    data = load_val()
    rng = np.random.default_rng(seed)
    subjects = rng.choice(data.subject_id.unique(), size=n, replace=False)
    rows = data[data.subject_id.isin(subjects)]
    return rows.groupby("subject_id").sample(n=1, random_state=seed).index


with st.sidebar:
    st.header("Census")
    horizon = st.radio("Prediction horizon", list(HORIZONS), horizontal=True, key="horizon")
    n_census = st.slider("Patients on the wards", 50, 1000, 300, step=50)
    if "census_seed" not in st.session_state:
        st.session_state.census_seed = 7275
    if st.button("Draw a new morning census", icon=":material/refresh:", width="stretch"):
        st.session_state.census_seed = int(np.random.default_rng().integers(1_000_000))
    wards = st.multiselect("Ward", sorted(df.careunit.dropna().unique()), placeholder="All wards")
    flagged_only = st.toggle("Flagged patients only", value=True)
    retro = st.toggle("Show actual outcome (retrospective)", value=True,
                      help="The validation split is historical, so the real outcome is known. "
                           "Turn this off to see the list as it would look at 08:00.")

label = HORIZONS[horizon]
p_col, flag_col = f"p_{label}", f"flag_{label}"
info = thresholds[label]
threshold = info["threshold"]

census = df.loc[draw_census(n_census, st.session_state.census_seed)]
if wards:
    census = census[census.careunit.isin(wards)]
census = census.sort_values(p_col, ascending=False)
flagged = census[census[flag_col] == 1]

st.title("ICU transfer watchlist")
st.caption(f"Ward patients at the 08:00 snapshot, ranked by predicted risk of an unplanned ICU transfer "
           f"within **{horizon}**. A patient is flagged when the risk is at or above **{threshold:.1%}**, "
           f"the top 10% of risk scores on the validation split.")

cols = st.columns(4 if retro else 3)
cols[0].metric("Patients on census", f"{len(census):,}")
cols[1].metric("Flagged for review", f"{len(flagged):,}",
               f"{len(flagged) / max(len(census), 1):.0%} of census", delta_color="off")
cols[2].metric(f"Expected ICU transfers ({horizon})", f"{census[p_col].sum():.1f}",
               "sum of predicted risks", delta_color="off",
               help="Sum of the predicted probabilities: an estimate of near-term ICU bed demand from this census.")
if retro:
    actual = int(census[label].sum())
    caught = int(flagged[label].sum())
    cols[3].metric(f"Actual ICU transfers ({horizon})", f"{actual}",
                   f"{caught} of {actual} were flagged" if actual else "none in this census", delta_color="off")

def reliability_note() -> None:
    """Shown at the bottom of the page."""
    with st.expander("How reliable is this watchlist?", icon=":material/info:"):
        lift = info["precision_top10"] / info["prevalence"]
        st.markdown(
            f"On all {info['n']:,} validation-split snapshots, flagging the top 10% catches "
            f"**{info['recall_top10']:.0%}** of the patients who were transferred to the ICU within {horizon}. "
            f"About **1 in {1 / info['precision_top10']:.0f}** flagged patients is transferred: "
            f"**{lift:.1f}×** the base rate of {info['prevalence']:.2%}. "
            f"ROC-AUC {info['roc_auc']:.3f}, PR-AUC {info['pr_auc']:.3f}.\n\n"
            "Most flagged patients will **not** be transferred. Use the list to prioritize bedside "
            "review, not as a diagnosis."
        )


shown = flagged if flagged_only else census
if shown.empty:
    st.info("No patients match the current filters.")
    reliability_note()
    st.stop()

contrib = contributions(label, shown)
table = pd.DataFrame({
    "Rank": np.arange(1, len(shown) + 1),
    "Patient": shown.subject_id.astype(str),
    "Admission": shown.hadm_id.astype(str),
    "Status": np.where(shown[flag_col] == 1, "🔴 Watch", "—"),  # dropped below when only flagged rows are shown
    "Risk": shown[p_col] * 100,
    "× base rate": shown[p_col] / info["prevalence"],
    "Ward": shown.careunit,
    "Service": shown.curr_service,
    "Day of stay": np.floor(shown.day_of_stay).astype(int) + 1,
    "Age": shown.age,
    "Sex": np.where(shown.gender_male == 1, "M", "F"),
    "Top risk drivers": [drivers_text(contrib.loc[i], shown.loc[i]) for i in shown.index],
})
if flagged_only:  # every row would read "Watch"
    table = table.drop(columns="Status")
if retro:
    table[f"ICU within {horizon}"] = np.where(shown[label] == 1, "✅ Yes", "No")

st.subheader(f"{'Flagged' if flagged_only else 'All'} patients ({len(shown):,})")
table_key = f"watchlist_{label}"
event = st.dataframe(
    table, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-cell",
    key=table_key,
    column_config={
        "Patient": st.column_config.TextColumn("Patient ↗", help="Click to open this patient's detail view."),
        "Admission": st.column_config.TextColumn("Admission ↗", help="Click to open this admission's detail view."),
        "Ward": st.column_config.TextColumn(width=max(140, 8 * int(table.Ward.fillna("").str.len().max()))),
        "Risk": st.column_config.ProgressColumn(f"{horizon} risk", format="%.1f%%", min_value=0,
                                                max_value=float(max(table.Risk.max(), 1))),
        "× base rate": st.column_config.NumberColumn(format="%.1f×",
                                                     help="Predicted risk divided by the average risk on the wards."),
        "Top risk drivers": st.column_config.TextColumn(width="large",
                                                        help="Features that raise this patient's score the most."),
    },
)

outcome_col = f"ICU within {horizon}"
detail_clicked = [(r, col) for r, col in event.selection.cells if col in ("Patient", "Admission")]
recommend_clicked = [(r, col) for r, col in event.selection.cells if col == outcome_col]
if detail_clicked:
    pick = shown.iloc[detail_clicked[0][0]]
    st.session_state.selected_subject = int(pick.subject_id)
    st.session_state.selected_hadm = int(pick.hadm_id)
    st.session_state.selected_snapshot = pick.snapshot_time
    st.session_state.nav_subject = int(pick.subject_id)  # handed to the detail page's pickers
    st.session_state.nav_hadm = int(pick.hadm_id)
    st.session_state.pop(table_key, None)  # so coming back to the list doesn't navigate again
    st.switch_page("pages/patient_detail.py")
elif recommend_clicked:
    pick = shown.iloc[recommend_clicked[0][0]]
    st.session_state.rec_prefill = entry_from_row(pick)  # picked up by pages/recommendation.py
    st.session_state.pop(table_key, None)
    st.switch_page("pages/recommendation.py")
st.caption("Click a **Patient** or **Admission** ID to open the risk trajectory and drivers for that admission."
           + (f" Click the **{outcome_col}** column to open that patient in **Recommendation**, "
              "already filled in and scored." if retro else ""))

st.subheader("Flagged patients by ward")
by_ward = flagged.groupby("careunit").size().sort_values()
if by_ward.empty:
    st.caption("No flagged patients in this census.")
else:
    fig = go.Figure(go.Bar(
        x=by_ward.values, y=by_ward.index, orientation="h", marker_color=SERIES[label],
        text=by_ward.values, textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x} flagged<extra></extra>",
    ))
    fig.update_layout(height=max(220, 28 * len(by_ward) + 60), margin=dict(l=0, r=30, t=10, b=30),
                      xaxis_title="Flagged patients", yaxis_title=None, bargap=0.35)
    fig.update_xaxes(showgrid=True, dtick=1 if by_ward.max() <= 10 else None)
    st.plotly_chart(fig, width="stretch")

reliability_note()
