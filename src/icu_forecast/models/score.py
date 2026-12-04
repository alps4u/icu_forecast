"""Fit the final LightGBM models and write the artifacts the dashboard reads.

Fits one LightGBM model per horizon (y_24h, y_48h) once on the entire training split --
the same models.lgbm hyperparameters as the M4 baseline (models/train.py) -- and scores it
once on the held-out validation split, the same fit-once/score-once pattern models/tune.py
uses for its stage-2 comparison. The locked test split is never read here.

The watchlist threshold for each horizon is the top 10% of its own validation-split risk
scores, matching evaluate()'s recall_top10 / precision_top10.

Run from the repository root:
    python -m icu_forecast.models.score

Writes, under artifacts/lgbm/ (git-ignored, reproducible from src/ + data/):
    categories.json           numeric feature list + training-split categorical levels
                               (the to_tree_frame spec the dashboard scores new patients with)
    val_predictions.parquet   every validation-split snapshot with p_<label> and flag_<label>
                               for both horizons, plus the identifying/display columns the
                               dashboard merges them onto
    <label>/model.joblib      the fitted LightGBM model for that horizon
    <label>/threshold.json    watchlist threshold and its validation-split metrics
"""

import json

import joblib
import numpy as np

from icu_forecast.config import load_config
from icu_forecast.models.evaluate import evaluate
from icu_forecast.models.lgbm import fit_lgbm
from icu_forecast.prepare import CATEGORICAL, LABELS, feature_columns, load_features, to_tree_frame


def main() -> None:
    cfg = load_config()
    df = load_features(cfg)
    numeric, _ = feature_columns(df)
    train_rows, val_rows = df[df.split == "train"], df[df.split == "val"]
    print(f"train: {train_rows.subject_id.nunique():,} patients, {len(train_rows):,} snapshots")
    print(f"val:   {val_rows.subject_id.nunique():,} patients, {len(val_rows):,} snapshots")

    categories = {c: sorted(train_rows[c].dropna().unique().tolist()) for c in CATEGORICAL}
    X_train = to_tree_frame(train_rows, numeric, categories)
    X_val = to_tree_frame(val_rows, numeric, categories)

    art = cfg["paths"]["artifacts"] / "lgbm"
    art.mkdir(parents=True, exist_ok=True)
    with open(art / "categories.json", "w", encoding="utf-8") as f:
        json.dump({"numeric": numeric, "categories": categories}, f, indent=2)

    preds = val_rows[["subject_id", "hadm_id", "snapshot_time", "careunit", "curr_service", *LABELS]].copy()
    for label in LABELS:
        print(f"\n=== {label} ===")
        model = fit_lgbm(X_train, train_rows[label], train_rows.subject_id, cfg, metric="average_precision")
        p_val = model.predict_proba(X_val)[:, 1]
        m = evaluate(val_rows[label].to_numpy(), p_val, top_frac=0.10)
        k = int(np.ceil(0.10 * len(p_val)))
        threshold = float(np.sort(p_val)[::-1][k - 1])  # top-10% cutoff, matches evaluate()'s top_frac

        preds[f"p_{label}"] = p_val
        preds[f"flag_{label}"] = (p_val >= threshold).astype(int)

        label_dir = art / label
        label_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, label_dir / "model.joblib")
        info = {"threshold": threshold, "prevalence": m["prevalence"], "n": m["n"],
                "recall_top10": m["recall_top10"], "precision_top10": m["precision_top10"],
                "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"]}
        with open(label_dir / "threshold.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        print(f"roc_auc={m['roc_auc']:.4f} pr_auc={m['pr_auc']:.4f} threshold={threshold:.4f} "
              f"recall_top10={m['recall_top10']:.4f} precision_top10={m['precision_top10']:.4f}")
        print(f"wrote {label_dir / 'model.joblib'} and {label_dir / 'threshold.json'}")

    preds.to_parquet(art / "val_predictions.parquet", index=False)
    print(f"\nwrote {art / 'categories.json'} and {art / 'val_predictions.parquet'} "
          f"({len(preds):,} rows)")


if __name__ == "__main__":
    main()
