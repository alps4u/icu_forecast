"""Watchlist: this morning's ward patients ranked by predicted risk of unplanned ICU transfer."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (CAREUNIT_NAMES, HORIZONS, SERIES, SERVICE_NAMES, active_split, contributions, drivers_available,
                    drivers_text, load_data, load_val, operating_points, require_artifacts, split_info, split_name)

ACTUAL = "#2f9e63"  # actual ICU transfers (green), next to the model colour for flagged

require_artifacts()
df = load_val()  # Cho: follows the sidebar Data split (Validation / Test)


@st.cache_data(show_spinner=False)
def draw_census(n: int, seed: int, split: str) -> pd.Index:  # Cho: split is part of the cache key
    """A simulated 08:00 ward census: n distinct patients, one ward-day snapshot each.

    MIMIC-IV shifts every patient's dates independently, so real calendar days cannot be
    reconstructed across patients; sampling snapshots stands in for 'who is on the ward today'.
    """
    data = load_data(split)
    rng = np.random.default_rng(seed)
    subjects = rng.choice(data.subject_id.unique(), size=n, replace=False)
    rows = data[data.subject_id.isin(subjects)]
    return rows.groupby("subject_id").sample(n=1, random_state=seed).index


with st.sidebar:
    st.header("Census")
    horizon = st.radio("Prediction horizon", list(HORIZONS), horizontal=True, key="horizon",
                       help="How far ahead the model looks: the risk of an unplanned ICU transfer within the next "
                            "24 or 48 hours. The ranking, the flags and the charts all follow this choice.")
    n_census = st.slider("Patients on the wards", 50, 1000, 300, step=50,
                         help="Size of the simulated morning census: how many different patients are on the wards "
                              "today, one snapshot each, sampled from the " + split_name() + " split.")  # Cho
    if "census_seed" not in st.session_state:
        st.session_state.census_seed = 7275
    if st.button("Draw a new morning census", icon=":material/refresh:", width="stretch",
                 help="Samples a different set of patients. The list, the counts and the charts below change; "
                      "the model and the cutoffs do not."):
        st.session_state.census_seed = int(np.random.default_rng().integers(1_000_000))
    alert_pct = st.select_slider("Alert level (share of patients flagged)", options=[1, 2, 4, 10], value=10,
                                 format_func=lambda v: f"Top {v}%",
                                 help="A tighter level means fewer alerts but more missed transfers. "
                                      "Cutoffs are fixed on the validation split; see the table at the bottom.")
    wards = st.multiselect("Ward", sorted(df.careunit.dropna().unique()), placeholder="All wards",
                           help="Show only patients on the chosen wards. Leave empty to include every ward. "
                                "The cutoff for a flag stays the same: it is not recalculated per ward.")
    flagged_only = st.toggle("Flagged patients only", value=True,
                             help="On: the table lists only patients at or above the alert cutoff. "
                                  "Off: every patient on the census is listed, ranked by risk.")
    retro = st.toggle("Show actual outcome (retrospective)", value=True,
                      help=f"The {split_name()} split is historical, so the real outcome is known. "  # Cho
                           "Turn this off to see the list as it would look at 08:00.")

label = HORIZONS[horizon]
p_col, flag_col = f"p_{label}", f"flag_{label}"
info = split_info(label)  # Cho: n, prevalence and AUCs of the active split
ops = operating_points(label)
op = ops[np.isclose(ops.top_frac, alert_pct / 100)].iloc[0]
threshold = float(op.threshold)

census = df.loc[draw_census(n_census, st.session_state.census_seed, active_split())]
if wards:
    census = census[census.careunit.isin(wards)]
census = census.sort_values(p_col, ascending=False)
census = census.assign(**{flag_col: (census[p_col] >= threshold).astype(int)})  # flag at the chosen alert level
flagged = census[census[flag_col] == 1]

st.title("ICU transfer watchlist")
st.caption(f"Ward patients at the 08:00 snapshot, ranked by predicted risk of an unplanned ICU transfer "
           f"within **{horizon}**. A patient is flagged when the risk is at or above **{threshold:.1%}**, "
           f"the top {alert_pct}% of risk scores on the validation split.")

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
        lift = op.precision / info["prevalence"]
        st.markdown(
            f"On all {info['n']:,} {split_name()}-split snapshots, flagging the top {alert_pct}% catches "  # Cho
            f"**{op.recall:.0%}** of the patients who were transferred to the ICU within {horizon}. "
            f"About **1 in {1 / op.precision:.0f}** flagged patients is transferred: "
            f"**{lift:.1f}×** the base rate of {info['prevalence']:.2%}. "
            f"ROC-AUC {info['roc_auc']:.3f}, PR-AUC {info['pr_auc']:.3f}.\n\n"
            "Most flagged patients will **not** be transferred. Use the list to prioritize bedside "
            "review, not as a diagnosis."
        )
        if active_split() == "test":  # Cho: say where the cutoffs come from
            st.markdown("**Choosing an alert level** (test split; cutoffs fixed on the validation split, "
                        "not recomputed on test)")
        else:
            st.markdown("**Choosing an alert level** (validation split, same model)")
        st.dataframe(pd.DataFrame({
            "Alert level": [f"Top {f:.0%}" for f in ops.top_frac],
            "Alerts per 100 patients": ops.alerts_per_100.round(0).astype(int),
            "Transfers caught": ops.recall,
            "Transfers missed": ops.missed_share,
            "Flagged who are transferred": ops.precision,
        }), hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="percent") for c in
            ("Transfers caught", "Transfers missed", "Flagged who are transferred")})


shown = flagged if flagged_only else census
if shown.empty:
    st.info("No patients match the current filters.")
    reliability_note()
    st.stop()

contrib = contributions(label, shown) if drivers_available() else None  # Cho: no drivers on the test split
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
})
if drivers_available():  # Cho: added after the dict so the column order is unchanged
    table["Top risk drivers"] = [drivers_text(contrib.loc[i], shown.loc[i]) for i in shown.index]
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
        "Service": st.column_config.TextColumn(help="Clinical service in charge of the patient at this snapshot:\n\n" + "\n".join(
            f"- **{c}**: {SERVICE_NAMES.get(c, 'No description')}" for c in sorted(table.Service.dropna().unique()))),
        "Day of stay": st.column_config.NumberColumn(
            help="Hospital day at this snapshot. Day 1 is the day of admission (hours since admission ÷ 24, "
                 "rounded down, plus 1)."),
        "Ward": st.column_config.TextColumn(width=max(140, 8 * int(table.Ward.fillna("").str.len().max()))),
        "Risk": st.column_config.ProgressColumn(f"{horizon} risk", format="%.1f%%", min_value=0,
                                                max_value=float(max(table.Risk.max(), 1))),
        "× base rate": st.column_config.NumberColumn(format="%.1f×",
                                                     help="Predicted risk divided by the average risk on the wards."),
        "Top risk drivers": st.column_config.TextColumn(width="large",
                                                        help="Features that raise this patient's score the most."),
    },
)

clicked = [(r, col) for r, col in event.selection.cells if col in ("Patient", "Admission")]
if clicked:
    pick = shown.iloc[clicked[0][0]]
    st.session_state.selected_subject = int(pick.subject_id)
    st.session_state.selected_hadm = int(pick.hadm_id)
    st.session_state.selected_snapshot = pick.snapshot_time
    st.session_state.nav_subject = int(pick.subject_id)  # handed to the detail page's pickers
    st.session_state.nav_hadm = int(pick.hadm_id)
    st.session_state.pop(table_key, None)  # so coming back to the list doesn't navigate again
    st.switch_page("pages/patient_detail.py")
st.caption("Click a **Patient** or **Admission** ID to open the risk trajectory and drivers for that admission.")

st.subheader("Who is flagged")
st.caption("Breakdown of the current census. It changes when you draw a new census or change the filters. "
           "With a few hundred patients, small groups are noisy: read the counts next to the percentages. "
           f"Model accuracy by group, on the whole {split_name()} split, is on the **Group analysis** page.")  # Cho
if flagged.empty:
    st.caption("No flagged patients in this census.")
else:
    by = census.assign(
        sex=np.where(census.gender_male == 1, "Male", "Female"),
        stay_band=pd.cut(np.floor(census.day_of_stay) + 1, [0, 1, 2, 4, 7, 14, np.inf],
                         labels=["Day 1", "Day 2", "Day 3-4", "Day 5-7", "Day 8-14", "Day 15+"]))

    def flag_chart(col: str, ordered: bool = False, names: dict | None = None) -> None:
        """Census vs. flagged patients per group, with the flagged share of each group.

        `names` maps a group code to a description shown on hover."""
        g = (by.assign(actual=by[label], caught=by[label] * by[flag_col])
               .groupby(col, observed=True).agg(census=("subject_id", "size"), flagged=(flag_col, "sum"),
                                                 actual=("actual", "sum"), caught=("caught", "sum")))
        g = g[g.census > 0]
        g = g if ordered else g.sort_values(["flagged", "census"])
        fig = go.Figure()
        # actual outcomes are shown only in retrospective mode; a live 08:00 list would not know them yet
        outcome = [(f"<br>{a} actual ICU transfers: {k} of {a} flagged." if a != 1 else
                    f"<br>1 actual ICU transfer: {k} of 1 flagged.") if retro and a else
                   ("<br>0 actual ICU transfers" if retro else "") for a, k in zip(g.actual, g.caught)]
        pct = [f"{f / c:.0%}" for f, c in zip(g.flagged, g.census)]
        desc = [f"<br>{names.get(k, 'No description')}" if names else "" for k in g.index.astype(str)]
        hover = [f"<b>{k}</b>{d}<br>{f} flagged of {c}{o}"
                 for k, d, f, c, o in zip(g.index.astype(str), desc, g.flagged, g.census, outcome)]
        rows = g.index.astype(str)
        # Each row is split into two lanes on one shared patient axis: flagged (blue) on top, actual ICU
        # transfers (green) below it. The grey census bar spans both lanes. With ordered=True the y axis is
        # reversed, so the sign of the offsets flips to keep "blue on top".
        top, bottom = (-0.33, 0.03) if ordered else (0.03, -0.33)
        fig.add_bar(y=rows, x=g.census, orientation="h", name="On census", marker_color="#d9d7d2",
                    width=0.7, offset=-0.35,
                    text=[f"{f}/{c} ({p})" for f, c, p in zip(g.flagged, g.census, pct)],
                    textposition="outside", cliponaxis=False, customdata=hover,
                    hovertemplate="%{customdata}<extra></extra>")
        fig.add_bar(y=rows, x=g.flagged, orientation="h", name="Flagged", marker_color=SERIES[label],
                    width=0.3 if retro else 0.7, offset=top if retro else -0.35,  # full row height without the green lane
                    customdata=hover, hovertemplate="%{customdata}<extra></extra>")
        if retro:
            fig.add_bar(y=rows, x=g.actual, orientation="h", name="Actual ICU transfers", marker_color=ACTUAL,
                        width=0.3, offset=bottom, customdata=hover, hovertemplate="%{customdata}<extra></extra>")
        fig.update_layout(barmode="overlay", height=max(250, (38 if retro else 30) * len(g) + 110),
                          margin=dict(l=0, r=110, t=40, b=30), xaxis_title="Patients", yaxis_title=None,
                          legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0))
        if ordered:
            fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch")

    tab_ward, tab_age, tab_sex, tab_service, tab_stay = st.tabs(["Ward", "Age", "Sex", "Service", "Day of stay"])
    with tab_ward:
        flag_chart("careunit", names=CAREUNIT_NAMES)
    with tab_age:
        flag_chart("age_band", ordered=True)
    with tab_sex:
        flag_chart("sex")
    with tab_service:
        flag_chart("curr_service", names=SERVICE_NAMES)
    with tab_stay:
        flag_chart("stay_band", ordered=True)

reliability_note()
