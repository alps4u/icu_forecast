"""Entry point for the ICU-transfer watchlist dashboard.

Run from the repository root (after `python -m icu_forecast.models.score`):
    streamlit run app/dashboard.py

MIMIC-IV data use agreement: this dashboard shows patient-level data. Run it locally
only -- never deploy it to a public host (e.g. Streamlit Community Cloud).
"""

from pathlib import Path

import streamlit as st

from common import SPLITS, active_split, split_name  # Cho: data-split switch

# Paths and page configuration
ASSETS = Path(__file__).resolve().parents[1] / "assets"

st.set_page_config(page_title="ICU Transfer Watchlist", page_icon=":material/monitor_heart:", layout="wide")

# logo_sidebar_trim.png = assets/logo_sidebar.png with its margins cropped and the background made transparent
st.logo(ASSETS / "logo_sidebar_trim.png", size="large", icon_image=ASSETS / "logo_icon.png")
# st.logo caps the image at ~32 px tall; stretch it to the sidebar's full width above the menu,
# and float the collapse button over its corner so it doesn't take width from the logo
st.html("""<style>
[data-testid="stSidebarHeader"] { height: auto !important; position: relative; padding: 0.5rem 0 0.25rem !important; }
[data-testid="stSidebarHeader"] > :first-child { flex: 1 1 auto; min-width: 0; width: 100%; }
[data-testid="stSidebarHeader"] img.stLogo { width: 100%; height: auto; max-width: 100%; max-height: none; }
[data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"] { position: absolute; top: 0.25rem; right: 0.25rem; }
/* minimal top whitespace: Streamlit pads the page 6rem under a 60px header bar; keep the bar's
   toolbar (Deploy, menu, sidebar-expand) but make it short and transparent so content can start near the top */
[data-testid="stHeader"] { height: 2.25rem !important; min-height: 0 !important; background: transparent !important; }
[data-testid="stMainBlockContainer"] { padding-top: 1rem !important; }
[data-testid="stMainBlockContainer"] h1 { padding-top: 0 !important; }
</style>""")

# Multipage navigation: Watchlist (default), Group analysis, Patient detail, Recommendation
pages = st.navigation([
    st.Page("pages/watchlist.py", title="Watchlist", icon=":material/format_list_numbered:", default=True),
    st.Page("pages/group_analysis.py", title="Group analysis", icon=":material/analytics:"),
    st.Page("pages/patient_detail.py", title="Patient detail", icon=":material/person:"),
    st.Page("pages/recommendation.py", title="Recommendation", icon=":material/smart_toy:"),
])
# Cho: data-split switch shared by every page (the widget lives in the entry point so it persists across pages)
# Sidebar: data-split switch and research-prototype disclaimer, shown on every page
st.sidebar.radio("Data split", list(SPLITS), key="data_split", horizontal=True,
                 help="Validation: the split used to choose settings and cutoffs "
                      "(scores from tune.py, results/m5_val_predictions.csv). "
                      "Test: the locked split, scored once by the final model "
                      "(scores from final_eval.py, results/m6_test_predictions.csv). "
                      "Cutoffs are always the ones fixed on validation.")
st.sidebar.caption(
    f"Research prototype (IE7275 Group A) on MIMIC-IV v3.1 {split_name()}-split patients. "  # Cho
    "Not for clinical use. Local use only, under the PhysioNet data use agreement."
)
# Banner reminding that the test split is read-only; then run the selected page
if active_split() == "test":  # Cho
    st.warning("**Test split (final evaluation).** Read-only: do not change any setting, cutoff or model in "
               "response to these numbers.", icon=":material/lock:")
pages.run()
