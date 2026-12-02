"""M5: PR curves and ROC curves for all five models (Reference, LightGBM M4 baseline, LightGBM
M5 tuned, Logistic M4 baseline, Logistic M5 tuned), for both y_24h and y_48h, on the held-out
validation split.

Reads results/m5_val_predictions.csv (LightGBM + Reference) and
results/m5_logistic_val_predictions.csv (logistic), merged on patient/snapshot identity.
Both files must already have both horizons' M4-baseline columns (p_*_m4_baseline and
p_*_m4_baseline_y_48h) -- see models/tune.py and the one-off patch scripts used to backfill
these if a run predates the fix.

Run: python -m icu_forecast.models.curves
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay

from icu_forecast.config import ROOT

ID_COLS = ["subject_id", "hadm_id", "snapshot_time"]

MODELS = [
    ("Reference: always no-transfer", "p_reference", "p_reference"),
    ("LightGBM, M4 baseline", "p_lgbm_m4_baseline", "p_lgbm_m4_baseline_y_48h"),
    ("LightGBM, M5 tuned", "p_lgbm_m5_tuned_y_24h", "p_lgbm_m5_tuned_y_48h"),
    ("Logistic, M4 baseline", "p_logistic_m4_baseline", "p_logistic_m4_baseline_y_48h"),
    ("Logistic, M5 tuned", "p_logistic_m5_tuned_y_24h", "p_logistic_m5_tuned_y_48h"),
]


def load_combined() -> pd.DataFrame:
    lgbm = pd.read_csv(ROOT / "results" / "m5_val_predictions.csv")
    logistic = pd.read_csv(ROOT / "results" / "m5_logistic_val_predictions.csv")
    logistic_only = [c for c in logistic.columns if c not in lgbm.columns or c in ID_COLS]
    df = lgbm.merge(logistic[logistic_only], on=ID_COLS, how="inner")
    missing = [col for _, c24, c48 in MODELS for col in (c24, c48) if col not in df.columns]
    if missing:
        raise SystemExit(f"missing columns: {sorted(set(missing))} -- backfill both horizons' "
                         f"M4-baseline predictions before running this")
    return df


def plot_curves(df: pd.DataFrame, kind: str, path) -> None:
    """kind: 'pr' or 'roc'."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (horizon, y_col, col_idx) in zip(axes, [("y_24h", "y_24h", 1), ("y_48h", "y_48h", 2)]):
        y = df[y_col]
        for name, col24, col48 in MODELS:
            col = col24 if col_idx == 1 else col48
            score = df[col]
            if kind == "pr":
                PrecisionRecallDisplay.from_predictions(y, score, name=name, ax=ax, plot_chance_level=False)
            else:
                RocCurveDisplay.from_predictions(y, score, name=name, ax=ax, plot_chance_level=(name.startswith("Reference")))
        ax.set_title(f"{horizon}: {'PR' if kind == 'pr' else 'ROC'} curve")
        ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    df = load_combined()
    fig_dir = ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_curves(df, "pr", fig_dir / "fig_m5_pr_curves.png")
    print(f"wrote {fig_dir / 'fig_m5_pr_curves.png'}")

    plot_curves(df, "roc", fig_dir / "fig_m5_roc_curves.png")
    print(f"wrote {fig_dir / 'fig_m5_roc_curves.png'}")


if __name__ == "__main__":
    main()
