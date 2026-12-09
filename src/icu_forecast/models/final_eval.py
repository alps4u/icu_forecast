"""M6: refit the frozen final model, and the frozen reference and strongest alternative, then
run the single, final evaluation on the locked test split (M6 Section 4.3).

Every setting used here -- LightGBM's hyperparameters (config.yaml: models.lgbm), logistic
regression's (models.logistic), and the watchlist threshold for each horizon -- was already
fixed at M5. Nothing is tuned in this script; it only refits and evaluates once.

For each horizon it computes two things:
  - a validation check (fit on train only, score once on val): this reproduces the M5 stage-2
    numbers for the record, so the test score can be compared against them. It changes no
    decision -- the settings are already frozen -- so touching train/val again here is safe.
  - the final, one-shot test evaluation (fit on train+val, score once on test): this is the
    only code in the repository that reads data/processed/* filtered to split == "test"
    (verified by tests/test_no_leakage.py). Run it exactly once per freeze; never change a
    setting in response to what it prints -- see M6 Section 8's "common reasons M6 loses marks".

Run from the repository root:
    python -m icu_forecast.models.final_eval

Writes:
    results/m6_test_results.csv        reference, logistic (strongest M5 alternative) and
                                        LightGBM (final model) side by side: validation (M5) and
                                        test (M6) metrics, for both horizons, plus a bootstrap
                                        interval for the final model's test PR-AUC
    results/m6_test_predictions.csv    every test-split snapshot with p_<model>_<label> for all
                                        three models, for the report's confusion matrix / error
                                        analysis figures
    artifacts/final_pipeline.joblib    the single file icu_forecast.predict / the dashboard
                                        loads: both horizons' LightGBM models (train+val-refit),
                                        their to_tree_frame schema, and the M5-frozen thresholds
    artifacts/lgbm/val_predictions.parquet   validation-split snapshots scored by the SAME final
                                        pipeline, so every dashboard page serves one pipeline.
                                        These are in-sample for val (the model was fit on it) --
                                        a limitation to note in the report, not a result used in
                                        the comparison table above.
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score

from icu_forecast.config import ROOT, load_config
from icu_forecast.models.evaluate import evaluate
from icu_forecast.models.lgbm import fit_lgbm
from icu_forecast.models.logistic import fit_logistic
from icu_forecast.prepare import CATEGORICAL, LABELS, build_preprocessor, feature_columns, load_features, to_tree_frame

RESULTS = ROOT / "results"


def reference_predictions(train_pool: pd.DataFrame, score_pool: pd.DataFrame, label: str):
    model = DummyClassifier(strategy="prior").fit(np.zeros((len(train_pool), 1)), train_pool[label])
    return model, model.predict_proba(np.zeros((len(score_pool), 1)))[:, 1]


def logistic_predictions(train_pool: pd.DataFrame, score_pool: pd.DataFrame, label: str,
                          numeric: list[str], cfg: dict):
    pre = build_preprocessor(numeric, CATEGORICAL).fit(train_pool[numeric + CATEGORICAL])
    X_train = pre.transform(train_pool[numeric + CATEGORICAL])
    X_score = pre.transform(score_pool[numeric + CATEGORICAL])
    model = fit_logistic(X_train, train_pool[label], cfg)
    return model, model.predict_proba(X_score)[:, 1]


def lgbm_predictions(train_pool: pd.DataFrame, score_pool: pd.DataFrame, label: str,
                      numeric: list[str], cfg: dict):
    categories = {c: sorted(train_pool[c].dropna().unique().tolist()) for c in CATEGORICAL}
    X_train = to_tree_frame(train_pool, numeric, categories)
    X_score = to_tree_frame(score_pool, numeric, categories)
    model = fit_lgbm(X_train, train_pool[label], train_pool.subject_id, cfg, metric="average_precision")
    return model, categories, model.predict_proba(X_score)[:, 1]


def bootstrap_pr_auc_ci(test_pool: pd.DataFrame, p: np.ndarray, label: str,
                         n_boot: int = 300, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval for PR-AUC, resampling PATIENTS (not snapshots) with
    replacement, since snapshots from the same patient are not independent."""
    rng = np.random.default_rng(seed)
    y = test_pool[label].to_numpy()
    idx_by_patient = test_pool.reset_index(drop=True).groupby("subject_id").indices
    patients = np.array(list(idx_by_patient))
    stats = []
    for _ in range(n_boot):
        sample = rng.choice(patients, size=len(patients), replace=True)
        idx = np.concatenate([idx_by_patient[pid] for pid in sample])
        if y[idx].sum() == 0:
            continue
        stats.append(average_precision_score(y[idx], p[idx]))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def main() -> None:
    cfg = load_config()
    art = cfg["paths"]["artifacts"]
    df = load_features(cfg)
    numeric, _ = feature_columns(df)

    train = df[df.split == "train"]
    val = df[df.split == "val"]
    test = df[df.split == "test"]
    trainval = pd.concat([train, val], ignore_index=True)
    print(f"train: {train.subject_id.nunique():,} patients, {len(train):,} snapshots")
    print(f"val:   {val.subject_id.nunique():,} patients, {len(val):,} snapshots")
    print(f"test:  {test.subject_id.nunique():,} patients, {len(test):,} snapshots")

    thresholds = {label: json.loads((art / "lgbm" / label / "threshold.json").read_text(encoding="utf-8"))
                  for label in LABELS}

    rows = []
    test_preds = test[["subject_id", "hadm_id", "snapshot_time", "careunit", "curr_service", *LABELS]].copy()
    final_models, final_categories = {}, None

    for label in LABELS:
        print(f"\n=== {label} ===")

        # ---- M5 record: fit on train only, score once on val (settings already frozen) ----
        _, p_val_ref = reference_predictions(train, val, label)
        _, p_val_log = logistic_predictions(train, val, label, numeric, cfg)
        _, _, p_val_lgbm = lgbm_predictions(train, val, label, numeric, cfg)
        m_val = {
            "Reference: prior rate (\"never transfers\")": evaluate(val[label].to_numpy(), p_val_ref),
            "Strongest alternative: logistic regression": evaluate(val[label].to_numpy(), p_val_log),
            "Final model: LightGBM": evaluate(val[label].to_numpy(), p_val_lgbm),
        }

        # ---- M6: refit on train+val, evaluate ONCE on test ----
        _, p_test_ref = reference_predictions(trainval, test, label)
        _, p_test_log = logistic_predictions(trainval, test, label, numeric, cfg)
        lgbm_model, categories, p_test_lgbm = lgbm_predictions(trainval, test, label, numeric, cfg)
        m_test = {
            "Reference: prior rate (\"never transfers\")": evaluate(test[label].to_numpy(), p_test_ref),
            "Strongest alternative: logistic regression": evaluate(test[label].to_numpy(), p_test_log),
            "Final model: LightGBM": evaluate(test[label].to_numpy(), p_test_lgbm),
        }

        final_models[label] = lgbm_model
        final_categories = final_categories or categories

        test_preds[f"p_reference_{label}"] = p_test_ref
        test_preds[f"p_logistic_{label}"] = p_test_log
        test_preds[f"p_lgbm_{label}"] = p_test_lgbm
        test_preds[f"flag_lgbm_{label}"] = (p_test_lgbm >= thresholds[label]["threshold"]).astype(int)

        ci_lo, ci_hi = bootstrap_pr_auc_ci(test, p_test_lgbm, label, seed=cfg["seed"])
        print(f"final model test PR-AUC 95% bootstrap interval (patient resampling): [{ci_lo:.4f}, {ci_hi:.4f}]")

        for model_name in m_val:
            mv, mt = m_val[model_name], m_test[model_name]
            meets = mt["precision_at_recall30"] >= 0.10 if label == "y_24h" else None  # primary-label criterion only
            row = {
                "horizon": label, "model": model_name,
                "roc_auc_val": mv["roc_auc"], "pr_auc_val": mv["pr_auc"],
                "precision_at_recall30_val": mv["precision_at_recall30"],
                "roc_auc_test": mt["roc_auc"], "pr_auc_test": mt["pr_auc"],
                "precision_at_recall30_test": mt["precision_at_recall30"],
                "recall_top10_test": mt["recall_top10"], "precision_top10_test": mt["precision_top10"],
                "brier_test": mt["brier"], "meets_success_criterion": meets,
            }
            if model_name == "Final model: LightGBM":
                row["pr_auc_test_ci_lo"], row["pr_auc_test_ci_hi"] = ci_lo, ci_hi
            rows.append(row)
            print(f"{model_name}: val pr_auc={mv['pr_auc']:.4f} -> test pr_auc={mt['pr_auc']:.4f}, "
                  f"test precision_at_recall30={mt['precision_at_recall30']:.4f}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS / "m6_test_results.csv", index=False)
    test_preds.to_csv(RESULTS / "m6_test_predictions.csv", index=False)
    print(f"\nwrote {RESULTS / 'm6_test_results.csv'} and {RESULTS / 'm6_test_predictions.csv'}")

    art.mkdir(parents=True, exist_ok=True)
    pipeline = {"numeric": numeric, "categories": final_categories, "models": final_models,
                "thresholds": thresholds}
    joblib.dump(pipeline, art / "final_pipeline.joblib")
    print(f"wrote {art / 'final_pipeline.joblib'}")

    # Val-split predictions for the dashboard's watchlist, scored by the SAME served pipeline
    # (train+val-refit) so every page uses one pipeline; in-sample for val (see docstring above).
    val_out = val[["subject_id", "hadm_id", "snapshot_time", "careunit", "curr_service", *LABELS]].copy()
    X_val_final = to_tree_frame(val, numeric, final_categories)
    for label in LABELS:
        p = final_models[label].predict_proba(X_val_final)[:, 1]
        val_out[f"p_{label}"] = p
        val_out[f"flag_{label}"] = (p >= thresholds[label]["threshold"]).astype(int)
    val_dir = art / "lgbm"
    val_dir.mkdir(parents=True, exist_ok=True)
    val_out.to_parquet(val_dir / "val_predictions.parquet", index=False)
    print(f"wrote {val_dir / 'val_predictions.parquet'}")


if __name__ == "__main__":
    main()
