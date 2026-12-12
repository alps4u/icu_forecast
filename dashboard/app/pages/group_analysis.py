"""Group analysis: where does the watchlist work well, and where does it miss transfers?

Everything here is computed on the whole selected split (validation or test; not on the Watchlist's sampled census),
so it does not change when a new census is drawn. Cutoffs follow the chosen alert level.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (AGE_LABELS, CAREUNIT_NAMES, HORIZONS, MIN_GROUP_N, MIN_POSITIVES, MUTED, SERIES, active_split,
                    group_stats, load_val, operating_points, require_artifacts, split_name, test_results,
                    time_recall)

require_artifacts()
df = load_val()

with st.sidebar:
    st.header("Analysis settings")
    horizon = st.radio("Prediction horizon", list(HORIZONS), horizontal=True, key="ga_horizon",
                       help="How far ahead the model looks: an ICU transfer within the next 24 or 48 hours. "
                            "Every chart on this page follows this choice.")
    alert_pct = st.select_slider("Alert level (share of patients flagged)", options=[1, 2, 4, 10], value=10,
                                 format_func=lambda v: f"Top {v}%", key="ga_alert",
                                 help="How many patients are flagged: the highest-risk 1, 2, 4 or 10% of all "
                                      "validation snapshots. A tighter level means fewer alerts but more missed "
                                      "transfers. It sets the cutoff behind recall, precision and flagged share. "
                                      "On the test split the validation cutoff is applied unchanged.")  # Cho

label = HORIZONS[horizon]
ops = operating_points(label)
op = ops[np.isclose(ops.top_frac, alert_pct / 100)].iloc[0]
threshold = float(op.threshold)
color = SERIES[label]

st.title("Group analysis")
st.caption(f"{split_name().capitalize()} split, {len(df):,} ward-day snapshots from {df.subject_id.nunique():,} patients. "  # Cho
           f"A snapshot is flagged at a risk of **{threshold:.1%}** or higher (top {alert_pct}%), "
           f"and the outcome is an ICU transfer within **{horizon}**. "
           f"Groups with fewer than {MIN_GROUP_N} snapshots or {MIN_POSITIVES} transfers are shown in grey: "
           "their rates are noisy.")

if active_split() == "test":  # Cho: aggregate results of the single final test run (results/m6_test_results.csv)
    res = test_results(label)
    met = res["meets_success_criterion"]
    st.info(f"**Final test evaluation, {horizon}** (m6_test_results.csv): ROC-AUC {res['roc_auc_test']:.3f}, "
            f"PR-AUC {res['pr_auc_test']:.3f} (95% CI {res['pr_auc_test_ci_lo']:.3f}-{res['pr_auc_test_ci_hi']:.3f}), "
            f"precision at recall 0.30: {res['precision_at_recall30_test']:.3f}. "
            + ("" if pd.isna(met) else
               f"M4 success criterion (precision >= 10% at recall >= 30%): **{'met' if bool(met) else 'not met'}**. ")
            + "The cutoffs below are the ones fixed on the validation split.", icon=":material/fact_check:")

cols = st.columns(3)
cols[0].metric("Transfers caught (recall)", f"{op.recall:.1%}")
cols[1].metric("Flagged who are transferred (precision)", f"{op.precision:.1%}")
cols[2].metric("Alerts per 100 snapshots", f"{op.alerts_per_100:.0f}")

# one definition for both tabs: option text -> (column in group_stats, axis title)
MEASURES = {"Recall (transfers caught)": ("recall", "Recall"),
            "Precision (flagged who are transferred)": ("precision", "Precision"),
            "Flagged share": ("flag_rate", "Share of snapshots flagged")}

tab_perf, tab_heat = st.tabs(["Performance by group", "Ward × age heatmap"])


ACTUAL = "#2f9e63"  # actual ICU transfer rate (green), below the chosen measure (blue)



def bar(g, name_col: str, value_col: str, title: str, height: int | None = None, ordered: bool = False,
        names: dict | None = None, show_actual: bool = False) -> None:
    """One row per group. With show_actual the chart also shows the actual ICU transfers:
    - recall: stacked counts of transfers caught (blue) and missed (grey), the same unit on both sides;
    - precision / flagged share: a green lane under the blue one with the base rate (share of snapshots
      followed by an ICU transfer), the same kind of share as the blue bar."""
    g = g.dropna(subset=[value_col])
    if not ordered:
        g = g.sort_values(value_col, ascending=False)
    rows = g[name_col].astype(str)
    desc = [f"<br>{names.get(k, 'No description')}" if names else "" for k in rows]
    base = (g.positives / g.n).to_numpy()
    stacked = show_actual and value_col == "recall"
    hover = []
    for k, d, v, n, p, c, r in zip(rows, desc, g[value_col], g.n, g.positives, g.caught, base):
        text = f"<b>{k}</b>{d}<br>{title}: {v:.1%} ({int(n):,} snapshots)"
        if stacked:
            text += f"<br>Actual ICU transfers: {int(p)}<br>Caught: {int(c)}, missed: {int(p - c)}"
        elif show_actual:
            text += f"<br>Actual ICU transfers: {int(p)} ({r:.1%} of snapshots)"
        hover.append(text)
    colors = [MUTED if s else color for s in g.small]
    fig = go.Figure()
    if stacked:
        fig.add_bar(y=rows, x=g.caught, orientation="h", name="Caught (flagged)", marker_color=colors,
                    customdata=hover, hovertemplate="%{customdata}<extra></extra>")
        fig.add_bar(y=rows, x=g.positives - g.caught, orientation="h", name="Missed (not flagged)",
                    marker_color="#d9d7d2", customdata=hover, hovertemplate="%{customdata}<extra></extra>")
        fig.add_scatter(y=rows, x=g.positives, mode="text", textposition="middle right", showlegend=False,
                        text=[f"  {v:.0%} caught ({int(c)} of {int(p)}), n={int(n):,}"
                              for v, c, p, n in zip(g[value_col], g.caught, g.positives, g.n)],
                        hoverinfo="skip")
        top = g.positives.max()
        xaxis = dict(title="Actual ICU transfers", range=[0, 1.05 * max(top, 1)])
    else:
        fig.add_bar(y=rows, x=g[value_col], orientation="h", name=title, marker_color=colors,
                    width=0.3 if show_actual else 0.7, offset=-0.33 if show_actual else -0.35,  # y axis is reversed
                    text=[f"{v:.0%}  (n={int(n):,})" if show_actual else f"{v:.0%}  (n={int(n):,}, {int(p)} transfers)"
                          for v, n, p in zip(g[value_col], g.n, g.positives)],
                    textposition="outside", cliponaxis=False, customdata=hover,
                    hovertemplate="%{customdata}<extra></extra>")
        top = g[value_col].max()
        if show_actual:
            fig.add_bar(y=rows, x=base, orientation="h", name="Actual ICU transfers (share of snapshots)",
                        marker_color=ACTUAL, width=0.3, offset=0.03,
                        text=[f"{r:.1%}  ({int(p)} transfers)" for r, p in zip(base, g.positives)],
                        textposition="outside", cliponaxis=False, customdata=hover,
                        hovertemplate="%{customdata}<extra></extra>")
            top = max(top, base.max())
        xaxis = dict(title=title, tickformat=".0%", range=[0, 1.05 * max(top, 0.01)])
    fig.update_layout(height=height or max(200, (46 if show_actual and not stacked else 30) * len(g) + 70),
                      margin=dict(l=0, r=150 if not stacked else 20, t=40 if show_actual else 10, b=30),
                      showlegend=show_actual,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0),
                      xaxis=xaxis, yaxis=dict(title=None, autorange="reversed"), bargap=0.3,
                      barmode="stack" if stacked else "overlay")
    st.plotly_chart(fig, width="stretch")


with tab_perf:
    metric = st.radio("Measure", list(MEASURES), horizontal=True)
    col, axis = MEASURES[metric]

    st.subheader("By ward")
    wards = group_stats(label, threshold, ("careunit",))
    show_all = st.toggle("Include small wards", value=False,
                         help=f"Wards with fewer than {MIN_GROUP_N} snapshots or {MIN_POSITIVES} transfers.")
    bar(wards if show_all else wards[~wards.small], "careunit", col, axis, names=CAREUNIT_NAMES, show_actual=True)

    st.subheader("By age band")
    bar(group_stats(label, threshold, ("age_band",)), "age_band", col, axis, ordered=True, show_actual=True)

    st.subheader("By time until the transfer")
    st.caption("Actual ICU transfers, by how soon the transfer happened after the snapshot, split into those "
               "the watchlist flagged (caught) and those it did not (missed). The label on top is the share caught "
               "(recall). Bands beyond the horizon are empty by construction.")
    t = time_recall(label, threshold)
    missed = (t.positives - t.caught).to_numpy()
    hover = [f"<b>{b}</b><br>Actual ICU transfers: {int(p)}<br>Caught: {int(c)} ({r:.1%})<br>Missed: {int(m)}"
             for b, p, c, r, m in zip(t.band, t.positives, t.caught, t.recall, missed)]
    fig = go.Figure()
    fig.add_bar(x=t.band, y=t.caught, name="Caught (flagged)", marker_color=color,
                text=t.caught, textposition="inside", customdata=hover, hovertemplate="%{customdata}<extra></extra>")
    fig.add_bar(x=t.band, y=missed, name="Missed (not flagged)", marker_color="#d9d7d2",
                text=missed, textposition="inside", customdata=hover, hovertemplate="%{customdata}<extra></extra>")
    fig.add_scatter(x=t.band, y=t.positives, mode="text", text=[f"{r:.0%} caught" for r in t.recall],
                    textposition="top center", showlegend=False, hoverinfo="skip")
    fig.update_layout(height=340, margin=dict(l=0, r=0, t=40, b=30), barmode="stack", bargap=0.4,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0),
                      yaxis=dict(title="Actual ICU transfers", range=[0, 1.15 * max(t.positives.max(), 1)]),
                      xaxis_title="Hours from snapshot to ICU transfer")
    st.plotly_chart(fig, width="stretch")

with tab_heat:
    hm_metric = st.radio("Measure", list(MEASURES), index=2, horizontal=True, key="hm_metric")
    hm_col, _ = MEASURES[hm_metric]
    hm_name = hm_metric.split(" (")[0]  # short name for the colour bar and hover
    min_n = st.slider("Hide cells with fewer snapshots than", 0, 1000, MIN_GROUP_N, step=50,
                      help="Cells below this size, or (for recall and precision) with fewer than "
                           f"{MIN_POSITIVES} transfers, are left blank.")
    cells = group_stats(label, threshold, ("careunit", "age_band"))
    ward_n = cells.groupby("careunit").n.sum()
    cells = cells[cells.careunit.isin(ward_n[ward_n >= MIN_GROUP_N].index)]
    ok = cells.n >= min_n
    if hm_col != "flag_rate":
        ok &= cells.positives >= MIN_POSITIVES
    cells = cells.assign(value=cells[hm_col].where(ok))
    z = cells.pivot(index="careunit", columns="age_band", values="value").reindex(columns=AGE_LABELS)
    n = cells.pivot(index="careunit", columns="age_band", values="n").reindex(columns=AGE_LABELS)
    z = z.loc[z.mean(axis=1).sort_values(ascending=False).index]  # wards with the highest values on top
    n = n.loc[z.index]
    if z.notna().sum().sum() == 0:
        st.info("No cell meets the size limits. Lower the minimum snapshots above.")
    else:
        fig = go.Figure(go.Heatmap(
            z=z.values, x=z.columns.astype(str), y=z.index,
            customdata=np.dstack([n.fillna(0).astype(int).map("{:,}".format).values, np.tile([CAREUNIT_NAMES.get(w, "No description") for w in z.index], (len(z.columns), 1)).T]),
            colorscale=[[0, "#eef3fb"], [1, color]], xgap=2, ygap=2,
            text=np.where(np.isnan(z.values.astype(float)), "", np.vectorize(lambda v: f"{v:.0%}")(np.nan_to_num(z.values.astype(float)))),
            texttemplate="%{text}", colorbar=dict(title=hm_name, tickformat=".0%"),
            hovertemplate="<b>%{y}</b><br>%{customdata[1]}<br>Age %{x}: " + hm_name
                          + " %{z:.1%}<br>%{customdata[0]} snapshots<extra></extra>"))
        fig.update_layout(height=max(300, 30 * len(z) + 100), margin=dict(l=0, r=0, t=10, b=30),
                          yaxis=dict(title=None, autorange="reversed"), xaxis_title="Age band")
        st.plotly_chart(fig, width="stretch")
        st.caption("Wards with fewer than "
                   f"{MIN_GROUP_N} snapshots in total are not listed. Blank cells are too small to read reliably.")

with st.expander("How to read the measures", icon=":material/info:"):
    st.markdown(f"""**The three measures, in order of importance** (current setting: {horizon}, top {alert_pct}%)

| | Measure | What it is | Overall now |
|---|---|---|---|
| 1 | **Recall** | Share of actual ICU transfers that were flagged. A low value means missed transfers. | {op.recall:.1%} |
| 2 | **Precision** | Share of flagged patients who were transferred. A low value means many false alarms. | {op.precision:.1%} |
| 3 | **Flagged share** | Share of snapshots that were flagged: where the alerts, and so the review workload, go. | {op.alerts_per_100:.0f}% |

**Why this order.** The watchlist exists so that deteriorating patients are not missed, so recall comes first. \
Precision limits the number of false alarms, which decides whether staff keep using the list. Flagged share is \
context, not a quality score: across all patients it equals the alert level, and the differences between groups \
are what is informative.

**Reading them together**
- **Low recall, low flagged share:** the model rates this group as low risk. It may be a weak spot of the model.
- **Low recall, high flagged share:** many alerts, but on the wrong patients in this group.
- **High precision, low recall:** the flagged patients are mostly right, but many transfers are missed. This is \
common where the base rate (green bar) is low.
- **Precision against the green bar:** the ratio of the two is how much better than chance the list is for this group.

**Charts**
- *Recall:* stacked counts of transfers caught (blue) and missed (grey).
- *Precision and flagged share:* the blue measure, with the group's base rate in green (the share of snapshots \
followed by an ICU transfer).
- *By time until the transfer:* caught and missed transfers by how soon the transfer happened.
- *Heatmap:* one measure per ward and age band. Blank cells are too small to read reliably.

**Small groups.** Groups with fewer than {MIN_GROUP_N} snapshots or {MIN_POSITIVES} transfers are shown in grey \
or left blank: their rates are noisy, so read the counts next to them.""")
