"""M5: confusion matrices for Reference, M4 baseline, and M5 tuned, at the project's actual
operating point -- the max-precision threshold among recall >= 0.30 (the same point
evaluate.precision_at_recall reports a number for, here turned into an actual threshold so a
confusion matrix can be drawn). Deliberately not a naive 0.5 cutoff or a "flag the top 10%"
policy -- the latter is the metric M4's feedback flagged as structurally capped below the 0.10
success threshold at this project's prevalence (<2%), which is exactly why precision_at_recall30
replaced it; reusing that convention here would quietly reintroduce the same problem.

Reads results/m5_val_predictions.csv (--model lgbm), results/m5_logistic_val_predictions.csv
(--model logistic) or results/m5_knn_val_predictions.csv (--model knn), written by tune.py.
Requires the <model>_m4_baseline column for both horizons; rerun tune.py --model <model> first
if the secondary-horizon baseline column is missing.

Run: python -m icu_forecast.models.confusion [--model lgbm|logistic|knn]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve

from icu_forecast.config import ROOT

# Cho: tune.py's stage-2 prediction file per --model. A mapping, not "lgbm else logistic", so that
# Cho: --model knn reads its own file instead of falling through to the logistic one.
PREDICTIONS = {
    "lgbm": "m5_val_predictions.csv",
    "logistic": "m5_logistic_val_predictions.csv",
    "knn": "m5_knn_val_predictions.csv",
}
# Cho: names shown in the panel titles (args.model.upper() would print "KNN" instead of "k-NN").
DISPLAY = {"lgbm": "LGBM", "logistic": "LOGISTIC", "knn": "k-NN"}


def threshold_at_recall(y: np.ndarray, p: np.ndarray, recall_target: float = 0.30) -> float:
    """The actual probability cutoff behind evaluate.precision_at_recall: among thresholds whose
    recall is >= recall_target, the one with the highest precision. Returns +inf if no threshold
    reaches the target (nothing would ever be flagged)."""
    precision, recall, thresholds = precision_recall_curve(y, p)
    # precision_recall_curve returns one more precision/recall point than thresholds -- the extra
    # point (precision=1, recall=0) has no real cutoff behind it, so it's excluded here.
    meets_target = recall[:-1] >= recall_target
    if not meets_target.any():
        return float("inf")
    candidates = np.flatnonzero(meets_target)
    best = candidates[np.argmax(precision[candidates])]
    return float(thresholds[best])


def plot_confusion_grid(rows: list[dict], path, fixed_threshold: float | None = None) -> None:
    """fixed_threshold=None (default): each model's own recall>=0.30 operating point, found per
    row by threshold_at_recall. fixed_threshold=0.5 (or any other float): that same cutoff applied
    uniformly to every model instead -- useful to show why a naive 0.5 cutoff is uninformative
    under this project's <2% prevalence (nearly everything ends up predicted negative)."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    for ax, row in zip(axes.flat, rows):
        y, p = row["y"], row["p"]
        if fixed_threshold is not None:
            pred = (p >= fixed_threshold).astype(int)
        elif row.get("always_negative"):
            # The reference model is a fixed "always predict no-transfer" baseline -- it has no
            # score variation to search a threshold over, so it keeps its own natural prediction
            # (everyone negative) rather than being threshold-tuned to hit 30% recall, which would
            # degenerate into "flag everyone" and no longer match what "always no-transfer" means.
            pred = np.zeros_like(y)
        else:
            thresh = threshold_at_recall(y, p, 0.30)
            pred = (p >= thresh).astype(int) if np.isfinite(thresh) else np.zeros_like(y)
        cm = confusion_matrix(y, pred, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=11,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
        ax.set_title(row["title"], fontsize=10)
    title = (f"Confusion matrices at a fixed {fixed_threshold:.0%} threshold" if fixed_threshold is not None
             else "Confusion matrices at the recall >= 0.30 operating point (max precision there)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=list(PREDICTIONS), default="lgbm")  # Cho: lgbm | logistic | knn
    parser.add_argument("--threshold", type=float, default=None,
                        help="fixed cutoff (e.g. 0.5) instead of the recall>=0.30 operating point")
    args = parser.parse_args(argv)

    # Cho: column names are p_<model>_m4_baseline[_y_48h] / p_<model>_m5_tuned_<label> for every
    # Cho: model (tune._write_outputs), so the model name doubles as the column prefix, k-NN included.
    prefix = args.model
    preds_path = ROOT / "results" / PREDICTIONS[args.model]
    df = pd.read_csv(preds_path)
    name = DISPLAY[args.model]

    base_24h = f"p_{prefix}_m4_baseline"
    base_48h = f"p_{prefix}_m4_baseline_y_48h"
    tuned_24h = f"p_{prefix}_m5_tuned_y_24h"
    tuned_48h = f"p_{prefix}_m5_tuned_y_48h"
    required = ["p_reference", base_24h, base_48h, tuned_24h, tuned_48h]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"missing columns {missing} in {preds_path} -- rerun "
                         f"`python -m icu_forecast.models.tune --model {args.model}` first")

    rows = [
        {"title": "y_24h: Reference (always no-transfer)", "y": df.y_24h.to_numpy(),
         "p": df["p_reference"].to_numpy(), "always_negative": True},
        {"title": "y_48h: Reference (always no-transfer)", "y": df.y_48h.to_numpy(),
         "p": df["p_reference"].to_numpy(), "always_negative": True},
        {"title": f"y_24h: {name} M4 baseline", "y": df.y_24h.to_numpy(), "p": df[base_24h].to_numpy()},
        {"title": f"y_48h: {name} M4 baseline", "y": df.y_48h.to_numpy(), "p": df[base_48h].to_numpy()},
        {"title": f"y_24h: {name} M5 tuned", "y": df.y_24h.to_numpy(), "p": df[tuned_24h].to_numpy()},
        {"title": f"y_48h: {name} M5 tuned", "y": df.y_48h.to_numpy(), "p": df[tuned_48h].to_numpy()},
    ]
    suffix = "" if args.threshold is None else f"_t{int(round(args.threshold * 100)):03d}"
    fig_path = ROOT / "reports" / "figures" / f"fig_m5_{args.model}_confusion_matrices{suffix}.png"
    plot_confusion_grid(rows, fig_path, fixed_threshold=args.threshold)
    print(f"wrote {fig_path}")


if __name__ == "__main__":
    main()
