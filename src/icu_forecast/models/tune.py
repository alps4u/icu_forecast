"""M5: hyperparameter search for LightGBM (--model lgbm, default), logistic regression
(--model logistic) or k-NN (--model knn), following the two-stage protocol in M5 Section 4.3.

Stage 1 -- tune inside the training split only: candidate settings are scored by 5-fold,
patient-grouped, transfer-stratified cross-validation built ONLY from split=="train" patients
(train_only_fold_assignment in train.py). The validation split never enters this stage, so it
plays no part in choosing the winning setting. Settings are scored on the primary target only
(models.lgbm_tuning / models.logistic_tuning . primary_label), to keep the search affordable.

- LightGBM: a random sample of config.yaml's models.lgbm_tuning grid (learning_rate, num_leaves,
  min_child_samples, reg_lambda). Every other LightGBM setting stays fixed at its M4 value in
  models.lgbm.
- Logistic regression: every one of the 29 settings in models.logistic_tuning (L2/L1/Elastic Net
  x class weight), following M5_Logistic_Tuning_final.ipynb -- small enough to search in full, no
  random sampling needed.
- k-NN: every k x weights in models.knn_tuning (12 settings), fit on every training row by
  default (models.knn_tuning.fit_n), all derived from one neighbour search per fold for the
  largest k (knn_predict_all); training-row scores on a models.knn_tuning.train_score_n sample,
  since predicting the training rows is a neighbour search over all of them.

Stage 2 -- compare the finalists once, on the held-out validation split: the reference, the M4
baseline hyperparameters, and the winning tuned setting are each fit ONCE on the *entire* training
split (no folds) and scored ONCE on split=="val" -- data untouched by stage 1, so its score is an
honest, independent check (fit_once_score_once). Per the M5 instructions, this comparison happens
exactly once; settings are not revisited afterward. The winning setting is then also scored this
way on the secondary target, y_48h, without separate tuning.

The locked 20% test split is never read by this script (verified by tests/test_no_leakage.py); it
stays reserved for the single, final evaluation at M6.

Writes (lgbm / logistic names differ so neither run overwrites the other; k-NN writes the
m5_knn_* counterparts of the logistic files, and fig_m5_knn_validation_curve.png against k):
- results/m5_tuning_log.csv | m5_logistic_tuning_log.csv             every setting tried in stage
                                                                      1: mean +/- std CV score
- results/m5_comparison.csv | m5_logistic_comparison.csv             reference, M4 baseline, and
                                                                      M5 tuned finalist, stage 2
- results/m5_val_predictions.csv | m5_logistic_val_predictions.csv   stage-2 held-out validation
                                                                      predictions, for error analysis
- reports/figures/fig_m5_lgbm_validation_curve.png                  train vs. CV score (stage 1)
  reports/figures/fig_m5_logistic_validation_curve.png              against num_leaves (lgbm) or
                                                                      C (logistic), at the
                                                                      finalist's other hyperparameters

Run: python -m icu_forecast.models.tune [--model lgbm|logistic|knn] [--n-settings N] [--sample N]
"""

import argparse
import itertools
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import NearestNeighbors

from icu_forecast.config import ROOT, load_config
from icu_forecast.models.evaluate import evaluate
from icu_forecast.models.knn import fit_rows, proba_from_neighbors, sample_patients
from icu_forecast.models.lgbm import fit_lgbm
from icu_forecast.models.logistic import fit_logistic, to_linear_frame_local
from icu_forecast.models.train import to_tree_frame_local, train_only_fold_assignment
from icu_forecast.prepare import CATEGORICAL, LABELS, feature_columns, load_features

RESULTS = ROOT / "results"
CV_METRICS = ["roc_auc", "pr_auc", "precision_at_recall30", "recall_top10", "precision_top10", "brier"]


# --------------------------------------------------------------------------------------------
# Shared machinery (model-agnostic): both lgbm and logistic plug a `prepare_fn(train, val) ->
# (X_train, X_val)` and a `fit_fn(X, y, groups) -> model` into these.
# --------------------------------------------------------------------------------------------

def build_fold_frames(pool: pd.DataFrame, label: str, n_splits: int, prepare_fn) -> list[dict]:
    """Train/validation frames for each of the TRAINING-ONLY CV folds (stage 1), built once and
    reused across every setting tried."""
    frames = []
    for k in range(n_splits):
        train_fold = pool[pool.fold != k]
        val_fold = pool[pool.fold == k]
        X_train, X_val = prepare_fn(train_fold, val_fold)
        frames.append({
            "fold": k, "X_train": X_train, "y_train": train_fold[label],
            "groups_train": train_fold.subject_id, "X_val": X_val, "y_val": val_fold[label].to_numpy(),
        })
    return frames


def cv_fit_and_score(frames: list[dict], fit_one) -> pd.DataFrame:
    """Stage 1: fit `fit_one(X, y, groups) -> model` on every training-only fold, score train +
    held-out-fold validation. This is the cross-validated score used to pick hyperparameters --
    it never touches split=="val"."""
    rows = []
    for f in frames:
        model = fit_one(f["X_train"], f["y_train"], f["groups_train"])
        p_val, p_train = model.predict_proba(f["X_val"])[:, 1], model.predict_proba(f["X_train"])[:, 1]
        m_val, m_train = evaluate(f["y_val"], p_val), evaluate(f["y_train"], p_train)
        rows.append({"fold": f["fold"], **{f"val_{c}": m_val[c] for c in CV_METRICS},
                     **{f"train_{c}": m_train[c] for c in CV_METRICS}})
    return pd.DataFrame(rows)


def summarize_cv(fm: pd.DataFrame) -> dict:
    row = {}
    for metric in CV_METRICS:
        row[f"cv_train_{metric}_mean"] = fm[f"val_{metric}"].mean()
        row[f"cv_train_{metric}_std"] = fm[f"val_{metric}"].std()
    return row


def fit_once_score_once(df: pd.DataFrame, label: str, prepare_fn, fit_fn):
    """Stage 2 ("compare the finalists once"): fit ONCE on the *entire* training split (no folds),
    score ONCE on split=="val" -- data that played no part in stage 1. Returns (metrics dict,
    out-of-sample validation predictions)."""
    train_rows, val_rows = df[df.split == "train"], df[df.split == "val"]
    X_train, X_val = prepare_fn(train_rows, val_rows)

    model = fit_fn(X_train, train_rows[label], train_rows.subject_id)
    p_val, p_train = model.predict_proba(X_val)[:, 1], model.predict_proba(X_train)[:, 1]
    m_val, m_train = evaluate(val_rows[label].to_numpy(), p_val), evaluate(train_rows[label].to_numpy(), p_train)

    preds = val_rows[["subject_id", "hadm_id", "snapshot_time", "y_24h", "y_48h"]].copy()
    preds["p"] = p_val
    row = {f"val_{c}": m_val[c] for c in CV_METRICS}
    row.update({f"train_full_{c}": m_train[c] for c in CV_METRICS})
    return row, preds


# --------------------------------------------------------------------------------------------
# LightGBM
# --------------------------------------------------------------------------------------------

def sample_settings(grid: dict, n_settings: int, seed: int) -> list[dict]:
    """n_settings distinct combinations, drawn at random (without replacement) from the grid."""
    keys = ["learning_rate", "num_leaves", "min_child_samples", "reg_lambda"]
    all_combos = list(itertools.product(*(grid[k] for k in keys)))
    n = min(n_settings, len(all_combos))
    chosen = random.Random(seed).sample(all_combos, n)
    return [dict(zip(keys, combo)) for combo in chosen]


def _lgbm_run_cfg(cfg: dict, overrides: dict) -> dict:
    return {**cfg, "models": {**cfg["models"], "lgbm": {**cfg["models"]["lgbm"], **overrides}}}


def _lgbm_prepare(numeric: list[str]):
    def prepare_fn(train_fold: pd.DataFrame, val_fold: pd.DataFrame):
        categories = {c: sorted(train_fold[c].dropna().unique().tolist()) for c in CATEGORICAL}
        return (to_tree_frame_local(train_fold, numeric, categories),
                to_tree_frame_local(val_fold, numeric, categories))
    return prepare_fn


def run_lgbm_tuning(df: pd.DataFrame, numeric: list[str], cfg: dict, n_splits: int,
                     n_settings_override: int | None) -> None:
    tcfg = cfg["models"]["lgbm_tuning"]
    label = tcfg["primary_label"]
    select_by = tcfg["select_by"]
    seed = cfg["seed"]

    train_pool = df.merge(train_only_fold_assignment(cfg, n_splits), on="subject_id", how="inner")
    print(f"Stage 1 (tuning, training-only folds, lgbm): {train_pool.subject_id.nunique():,} patients, "
          f"{len(train_pool):,} snapshots, {n_splits} folds, tuning on {label}")

    prepare_fn = _lgbm_prepare(numeric)
    frames = build_fold_frames(train_pool, label, n_splits, prepare_fn)

    def lgbm_fitter(overrides: dict):
        run_cfg = _lgbm_run_cfg(cfg, overrides)
        return lambda X, y, groups: fit_lgbm(X, y, groups, run_cfg, metric="average_precision")

    n_settings = n_settings_override or tcfg["n_settings"]
    settings = sample_settings(tcfg, n_settings, seed)
    print(f"random search: {len(settings)} settings drawn from a "
          f"{len(tcfg['learning_rate'])}x{len(tcfg['num_leaves'])}x"
          f"{len(tcfg['min_child_samples'])}x{len(tcfg['reg_lambda'])} grid, selecting by {select_by}\n")

    log_rows = []
    for i, overrides in enumerate(settings):
        t0 = time.time()
        fm = cv_fit_and_score(frames, lgbm_fitter(overrides))
        row = {"setting_id": i, **overrides, **summarize_cv(fm), "seconds": time.time() - t0}
        log_rows.append(row)
        print(f"[{i + 1}/{len(settings)}] {overrides} -> CV(train-only) {select_by} "
              f"{row[f'cv_train_{select_by}_mean']:.4f} (+/- {row[f'cv_train_{select_by}_std']:.4f}) "
              f"[{row['seconds']:.0f}s]")

    log = pd.DataFrame(log_rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    log.to_csv(RESULTS / "m5_tuning_log.csv", index=False)
    print(f"\nwrote {RESULTS / 'm5_tuning_log.csv'} ({len(log)} settings)")

    best_row = log.loc[log[f"cv_train_{select_by}_mean"].idxmax()]
    best = {k: best_row[k] for k in ("learning_rate", "num_leaves", "min_child_samples", "reg_lambda")}
    best["num_leaves"], best["min_child_samples"] = int(best["num_leaves"]), int(best["min_child_samples"])
    print(f"\nbest setting (by mean training-only CV {select_by}): {best}")

    # --- validation curve: num_leaves against train/CV(train-only) score, other hyperparameters at `best` ---
    curve_rows = []
    for nl in tcfg["num_leaves"]:
        fm = cv_fit_and_score(frames, lgbm_fitter({**best, "num_leaves": nl}))
        curve_rows.append({"num_leaves": nl, f"cv_train_{select_by}_mean": fm[f"val_{select_by}"].mean(),
                           f"cv_train_{select_by}_std": fm[f"val_{select_by}"].std(),
                           f"train_{select_by}_mean": fm[f"train_{select_by}"].mean()})
    curve = pd.DataFrame(curve_rows).sort_values("num_leaves")
    curve.to_csv(RESULTS / "m5_lgbm_validation_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.errorbar(curve.num_leaves, curve[f"cv_train_{select_by}_mean"], yerr=curve[f"cv_train_{select_by}_std"],
               marker="s", capsize=4, label="cross-validated (training split only)")
    ax.plot(curve.num_leaves, curve[f"train_{select_by}_mean"], marker="o", label="training (in-fold)")
    ax.axvline(best["num_leaves"], color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel("num_leaves"); ax.set_ylabel(f"mean {select_by}")
    ax.set_title(f"LightGBM ({label}): {select_by} against num_leaves, training-only CV\n"
                f"(learning_rate={best['learning_rate']}, min_child_samples={best['min_child_samples']}, "
                f"reg_lambda={best['reg_lambda']})")
    ax.legend()
    fig.tight_layout()
    fig_dir = ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig_m5_lgbm_validation_curve.png", dpi=120)
    plt.close(fig)
    print(f"wrote {fig_dir / 'fig_m5_lgbm_validation_curve.png'}")

    # --- Stage 2: compare the finalists once, on split == "val" (untouched by stage 1) ---
    print(f"\nStage 2 (compare once, held-out validation split):")
    label2 = [l for l in LABELS if l != label][0]

    def once(name: str, overrides: dict, lbl: str):
        t0 = time.time()
        fit_fn = lambda X, y, groups: fit_lgbm(X, y, groups, _lgbm_run_cfg(cfg, overrides), metric="average_precision")
        row, preds = fit_once_score_once(df, lbl, prepare_fn, fit_fn)
        print(f"{name} ({lbl}): val {select_by} {row[f'val_{select_by}']:.4f} [{time.time() - t0:.0f}s]")
        return row, preds

    # Reference needs its own fit function (DummyClassifier, not LightGBM); X's actual values
    # don't matter to it, so the raw numeric columns are enough.
    train_rows, val_rows = df[df.split == "train"], df[df.split == "val"]
    ref_model = DummyClassifier(strategy="most_frequent").fit(train_rows[numeric], train_rows[label])
    ref_p_val = ref_model.predict_proba(val_rows[numeric])[:, 1]
    ref_m_val = evaluate(val_rows[label].to_numpy(), ref_p_val)
    ref_row = {f"val_{c}": ref_m_val[c] for c in CV_METRICS}
    ref_preds = val_rows[["subject_id", "hadm_id", "snapshot_time", "y_24h", "y_48h"]].copy()
    ref_preds["p"] = ref_p_val
    ref_fm = cv_fit_and_score(frames, lambda X, y, groups: DummyClassifier(strategy="most_frequent").fit(X, y))
    ref_row.update(summarize_cv(ref_fm))

    base_row, base_preds = once("LightGBM, M4 baseline (untuned)", {}, label)
    base_fm = cv_fit_and_score(frames, lgbm_fitter({}))
    base_row.update(summarize_cv(base_fm))

    tuned_row, tuned_preds = once("LightGBM, M5 tuned", best, label)
    tuned_row.update({f"cv_train_{m}_mean": best_row[f"cv_train_{m}_mean"] for m in CV_METRICS})
    tuned_row.update({f"cv_train_{m}_std": best_row[f"cv_train_{m}_std"] for m in CV_METRICS})

    # Secondary target (y_48h): the winning setting is checked here too, and -- for a complete
    # table -- so are the reference and M4-baseline rows, the same way as the primary target above.
    frames2 = build_fold_frames(train_pool, label2, n_splits, prepare_fn)

    ref_model2 = DummyClassifier(strategy="most_frequent").fit(train_rows[numeric], train_rows[label2])
    ref_p_val2 = ref_model2.predict_proba(val_rows[numeric])[:, 1]
    ref_row2 = {f"val_{c}": evaluate(val_rows[label2].to_numpy(), ref_p_val2)[c] for c in CV_METRICS}
    ref_row2.update(summarize_cv(
        cv_fit_and_score(frames2, lambda X, y, groups: DummyClassifier(strategy="most_frequent").fit(X, y))))

    base_row2, base_preds2 = once("LightGBM, M4 baseline (untuned)", {}, label2)
    base_row2.update(summarize_cv(cv_fit_and_score(frames2, lgbm_fitter({}))))

    tuned_row2, tuned_preds2 = once("LightGBM, M5 tuned", best, label2)
    tuned_row2.update(summarize_cv(cv_fit_and_score(frames2, lgbm_fitter(best))))

    comparison = pd.DataFrame([
        {"model": "Reference: always no-transfer", "horizon": label, **ref_row},
        {"model": "Reference: always no-transfer", "horizon": label2, **ref_row2},
        {"model": "LightGBM, M4 baseline (untuned)", "horizon": label, **base_row},
        {"model": "LightGBM, M4 baseline (untuned)", "horizon": label2, **base_row2},
        {"model": "LightGBM, M5 tuned", "horizon": label, **best, **tuned_row},
        {"model": "LightGBM, M5 tuned", "horizon": label2, **best, **tuned_row2},
    ])
    _write_outputs(comparison, ref_preds, base_preds, tuned_preds, tuned_preds2, label, label2,
                  select_by, "p_lgbm_m4_baseline", "p_lgbm_m5_tuned",
                  RESULTS / "m5_comparison.csv", RESULTS / "m5_val_predictions.csv",
                  base_preds2=base_preds2)


# --------------------------------------------------------------------------------------------
# Logistic regression
# --------------------------------------------------------------------------------------------

def logistic_candidates(cfg: dict) -> list[dict]:
    """Settings tried in stage 1. M5_Logistic_Tuning_final.ipynb's full design is L2 (5 C x 3
    weights), L1 (3 C x 2 weights), Elastic Net (2 C x 2 ratios x 2 weights) = 29 settings, and
    config.yaml's models.logistic_tuning still defines all three grids. In practice, at this
    project's full training-split scale (hundreds of thousands of snapshots), L1 (liblinear) and
    especially Elastic Net (saga) with weight="balanced" took 1000+ seconds per CV fold set and
    were still climbing with C -- impractical within the project's timeline. The search below is
    therefore limited to L2 (lbfgs), which stayed fast (well under 4 minutes per setting)
    throughout. This is a deliberate, disclosed scope reduction, not a silent one -- note it in
    the report rather than presenting the search as having covered L1/Elastic Net."""
    tcfg = cfg["models"]["logistic_tuning"]
    baseline = cfg["models"]["logistic"]
    candidates = []

    def add(penalty, c, weight, solver, ratio=None):
        is_baseline = (penalty == baseline["penalty"] and float(c) == baseline["C"]
                       and weight == baseline["weight"] and solver == baseline["solver"])
        candidates.append({
            "penalty": penalty, "C": float(c), "weight": weight, "solver": solver, "l1_ratio": ratio,
            "max_iter": int(baseline["max_iter"]) if is_baseline else int(tcfg["expanded_max_iter"]),
        })

    for c in tcfg["l2"]["C"]:
        for weight in tcfg["l2"]["weight"]:
            add("l2", c, weight, "lbfgs")
    # L1 and Elastic Net are defined in config.yaml (models.logistic_tuning.l1 / .elasticnet) but
    # not searched here -- see the docstring above. Re-enable by uncommenting if time allows:
    # for c in tcfg["l1"]["C"]:
    #     for weight in tcfg["l1"]["weight"]:
    #         add("l1", c, weight, "liblinear")
    # for c in tcfg["elasticnet"]["C"]:
    #     for ratio in tcfg["elasticnet"]["l1_ratio"]:
    #         for weight in tcfg["elasticnet"]["weight"]:
    #             add("elasticnet", c, weight, "saga", ratio)
    return candidates


def run_logistic_tuning(df: pd.DataFrame, numeric: list[str], cfg: dict, n_splits: int) -> None:
    tcfg = cfg["models"]["logistic_tuning"]
    label = tcfg["primary_label"]
    select_by = tcfg["select_by"]

    train_pool = df.merge(train_only_fold_assignment(cfg, n_splits), on="subject_id", how="inner")
    print(f"Stage 1 (tuning, training-only folds, logistic): {train_pool.subject_id.nunique():,} patients, "
          f"{len(train_pool):,} snapshots, {n_splits} folds, tuning on {label}")

    prepare_fn = lambda train_fold, val_fold: to_linear_frame_local(train_fold, val_fold, numeric, CATEGORICAL)
    frames = build_fold_frames(train_pool, label, n_splits, prepare_fn)

    candidates = logistic_candidates(cfg)
    print(f"logistic search: {len(candidates)} settings (L2 only -- L1/Elastic Net dropped for "
          f"compute time, see logistic_candidates() docstring), selecting by {select_by}\n")

    def logistic_fitter(overrides: dict):
        return lambda X, y, groups: fit_logistic(X, y, cfg, overrides)

    RESULTS.mkdir(parents=True, exist_ok=True)
    log_rows = []
    for i, overrides in enumerate(candidates):
        t0 = time.time()
        fm = cv_fit_and_score(frames, logistic_fitter(overrides))
        row = {"setting_id": i, **overrides, **summarize_cv(fm), "seconds": time.time() - t0}
        log_rows.append(row)
        print(f"[{i + 1}/{len(candidates)}] penalty={overrides['penalty']} C={overrides['C']:g} "
              f"weight={overrides['weight']} -> CV(train-only) {select_by} "
              f"{row[f'cv_train_{select_by}_mean']:.4f} (+/- {row[f'cv_train_{select_by}_std']:.4f}) "
              f"[{row['seconds']:.0f}s]")
        # Checkpoint after every setting, not just at the end -- so an interrupted run still
        # leaves the settings already tried on disk, instead of losing all of them.
        pd.DataFrame(log_rows).to_csv(RESULTS / "m5_logistic_tuning_log.csv", index=False)

    log = pd.DataFrame(log_rows)
    print(f"\nwrote {RESULTS / 'm5_logistic_tuning_log.csv'} ({len(log)} settings)")

    best_row = log.loc[log[f"cv_train_{select_by}_mean"].idxmax()]
    # Look the winner up in the original candidate list, not the logged DataFrame: a DataFrame
    # column mixing None (non-elasticnet rows) with floats (elasticnet ratios) silently turns
    # None into NaN, which would break the "same l1_ratio" match just below.
    best = dict(candidates[int(best_row["setting_id"])])
    print(f"\nbest setting (by mean training-only CV {select_by}): {best}")

    # --- validation curve: C against train/CV(train-only) score, within the winning penalty/weight family ---
    family = sorted((c for c in candidates if c["penalty"] == best["penalty"] and c["weight"] == best["weight"]
                     and c["solver"] == best["solver"] and c["l1_ratio"] == best["l1_ratio"]),
                    key=lambda c: c["C"])
    curve_rows = []
    for setting in family:
        fm = cv_fit_and_score(frames, logistic_fitter(setting))
        curve_rows.append({"C": setting["C"], f"cv_train_{select_by}_mean": fm[f"val_{select_by}"].mean(),
                           f"cv_train_{select_by}_std": fm[f"val_{select_by}"].std(),
                           f"train_{select_by}_mean": fm[f"train_{select_by}"].mean()})
    curve = pd.DataFrame(curve_rows)
    curve.to_csv(RESULTS / "m5_logistic_validation_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.errorbar(curve.C, curve[f"cv_train_{select_by}_mean"], yerr=curve[f"cv_train_{select_by}_std"],
               marker="s", capsize=4, label="cross-validated (training split only)")
    ax.plot(curve.C, curve[f"train_{select_by}_mean"], marker="o", label="training (in-fold)")
    ax.axvline(best["C"], color="grey", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("C (inverse regularization strength)"); ax.set_ylabel(f"mean {select_by}")
    ax.set_title(f"Logistic regression ({label}): {select_by} against C, training-only CV\n"
                f"(penalty={best['penalty']}, weight={best['weight']})")
    ax.legend()
    fig.tight_layout()
    fig_dir = ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig_m5_logistic_validation_curve.png", dpi=120)
    plt.close(fig)
    print(f"wrote {fig_dir / 'fig_m5_logistic_validation_curve.png'}")

    # --- Stage 2: compare the finalists once, on split == "val" (untouched by stage 1) ---
    print(f"\nStage 2 (compare once, held-out validation split):")
    label2 = [l for l in LABELS if l != label][0]

    def once(name: str, overrides: dict, lbl: str):
        t0 = time.time()
        fit_fn = lambda X, y, groups: fit_logistic(X, y, cfg, overrides)
        row, preds = fit_once_score_once(df, lbl, prepare_fn, fit_fn)
        print(f"{name} ({lbl}): val {select_by} {row[f'val_{select_by}']:.4f} [{time.time() - t0:.0f}s]")
        return row, preds

    train_rows, val_rows = df[df.split == "train"], df[df.split == "val"]
    ref_model = DummyClassifier(strategy="most_frequent").fit(train_rows[numeric], train_rows[label])
    ref_p_val = ref_model.predict_proba(val_rows[numeric])[:, 1]
    ref_m_val = evaluate(val_rows[label].to_numpy(), ref_p_val)
    ref_row = {f"val_{c}": ref_m_val[c] for c in CV_METRICS}
    ref_preds = val_rows[["subject_id", "hadm_id", "snapshot_time", "y_24h", "y_48h"]].copy()
    ref_preds["p"] = ref_p_val
    ref_fm = cv_fit_and_score(frames, lambda X, y, groups: DummyClassifier(strategy="most_frequent").fit(X, y))
    ref_row.update(summarize_cv(ref_fm))

    baseline_overrides = {**cfg["models"]["logistic"]}
    base_row, base_preds = once("Logistic, M4 baseline (untuned)", baseline_overrides, label)
    base_fm = cv_fit_and_score(frames, logistic_fitter(baseline_overrides))
    base_row.update(summarize_cv(base_fm))

    tuned_row, tuned_preds = once("Logistic, M5 tuned", best, label)
    tuned_row.update({f"cv_train_{m}_mean": best_row[f"cv_train_{m}_mean"] for m in CV_METRICS})
    tuned_row.update({f"cv_train_{m}_std": best_row[f"cv_train_{m}_std"] for m in CV_METRICS})

    tuned_row2, tuned_preds2 = once("Logistic, M5 tuned", best, label2)
    frames2 = build_fold_frames(train_pool, label2, n_splits, prepare_fn)
    tuned_row2.update(summarize_cv(cv_fit_and_score(frames2, logistic_fitter(best))))

    comparison = pd.DataFrame([
        {"model": "Reference: always no-transfer", "horizon": label, **ref_row},
        {"model": "Logistic, M4 baseline (untuned)", "horizon": label, **base_row},
        {"model": "Logistic, M5 tuned", "horizon": label, **best, **tuned_row},
        {"model": "Logistic, M5 tuned", "horizon": label2, **best, **tuned_row2},
    ])
    _write_outputs(comparison, ref_preds, base_preds, tuned_preds, tuned_preds2, label, label2,
                  select_by, "p_logistic_m4_baseline", "p_logistic_m5_tuned",
                  RESULTS / "m5_logistic_comparison.csv", RESULTS / "m5_logistic_val_predictions.csv")


# --------------------------------------------------------------------------------------------
# k-NN
# --------------------------------------------------------------------------------------------

def knn_predict_all(X_train, y_train: dict, groups, X_val, settings: list[dict], tcfg: dict,
                    metric: str, seed: int) -> dict:
    """Every setting x label from ONE neighbour search: NearestNeighbors(max k) is fit once on the
    training rows (about tcfg.fit_n of them, sampled by whole patients, if fit_n > 0), X_val and a
    tcfg.train_score_n sample of the training rows are each searched once, and each setting's
    probabilities come from the first k columns (knn.proba_from_neighbors) -- the same numbers as
    fitting KNeighborsClassifier(k, weights) for every setting, without repeating the search.
    y_train maps label -> training labels (same rows as X_train). Returns
    {(i, label): (p_val, training metrics)} for setting i of `settings`."""
    fit = fit_rows(groups, int(tcfg["fit_n"]), seed)
    X_fit = X_train if fit is None else X_train[fit]
    nn = NearestNeighbors(n_neighbors=max(s["k"] for s in settings), metric=metric, n_jobs=-1).fit(X_fit)
    dist_val, idx_val = nn.kneighbors(X_val)

    # Cho: training-row scores: 0 skips them (NaN); otherwise a random sample of train_score_n rows
    # Cho: (every row if there are fewer), as each one is a neighbour search over every training row
    score_n, n = int(tcfg["train_score_n"]), len(y_train[next(iter(y_train))])
    sample = None
    if score_n:
        sample = (np.random.default_rng(seed).choice(n, score_n, replace=False) if n > score_n
                  else np.arange(n))
        dist_tr, idx_tr = nn.kneighbors(X_train[sample])

    out = {}
    for lbl, y in y_train.items():
        y = np.asarray(y)
        y_fit = y if fit is None else y[fit]  # Cho: labels of the rows the search was fit on
        for i, s in enumerate(settings):
            p_val = proba_from_neighbors(dist_val, idx_val, y_fit, s["k"], s["weights"])
            if sample is None:
                m_train = dict.fromkeys(CV_METRICS, float("nan"))
            else:
                m_train = evaluate(y[sample], proba_from_neighbors(dist_tr, idx_tr, y_fit, s["k"], s["weights"]))
            out[i, lbl] = p_val, m_train
    return out


def run_knn_tuning(df: pd.DataFrame, numeric: list[str], cfg: dict, n_splits: int) -> None:
    """Same two-stage protocol as run_logistic_tuning, over every k x weights in
    models.knn_tuning. Features go through the same ColumnTransformer as logistic regression
    (to_linear_frame_local, refit on each fold's training patients only), which is what
    knn.knn_pipeline does. A k-NN's cost is its neighbour search, which does not depend on k or
    weights, so each fold (and stage 2) searches once for the largest k and derives every setting
    and both targets from it (knn_predict_all). The winner is chosen on the primary target only;
    the secondary target's CV scores are read from the same search, not used for the choice.
    Per-fold, per-setting scores go to results/m5_knn_tuning_folds.csv after every fold."""
    tcfg = cfg["models"]["knn_tuning"]
    label = tcfg["primary_label"]
    label2 = [l for l in LABELS if l != label][0]
    labels = [label, label2]
    select_by = tcfg["select_by"]
    seed = cfg["seed"]
    kcfg = cfg["models"]["knn"]
    metric = kcfg["metric"]
    fit_n = int(tcfg["fit_n"])

    # Cho: same training-only, patient-grouped, transfer-stratified folds as run_lgbm_tuning
    # Cho: (train_only_fold_assignment): the val split takes no part in choosing k / weights.
    train_pool = df.merge(train_only_fold_assignment(cfg, n_splits), on="subject_id", how="inner")
    print(f"Stage 1 (tuning, training-only folds, knn): {train_pool.subject_id.nunique():,} patients, "
          f"{len(train_pool):,} snapshots, {n_splits} folds, tuning on {label}, "
          f"fit rows: {'all' if fit_n == 0 else f'~{fit_n:,}'}")

    # Cho: X is the same for both targets, so the frames are built once (no second set for label2).
    prepare_fn = lambda train_fold, val_fold: to_linear_frame_local(train_fold, val_fold, numeric, CATEGORICAL)
    frames = build_fold_frames(train_pool, label, n_splits, prepare_fn)

    candidates = [{"k": int(k), "weights": w} for w in tcfg["weights"] for k in tcfg["k_grid"]]
    baseline = {"k": int(kcfg["baseline_k"]), "weights": kcfg["baseline_weights"]}
    # Cho: the M4 baseline is scored in the same search; if it is outside the grid it is appended
    # Cho: here but never a candidate for the winner (the log below holds the candidates only).
    settings = candidates + ([baseline] if baseline not in candidates else [])
    print(f"knn search: {len(candidates)} settings (k x weights, metric={metric}), selecting by "
          f"{select_by}; one neighbour search (k = {max(s['k'] for s in settings)}) per fold\n")

    RESULTS.mkdir(parents=True, exist_ok=True)
    fold_rows = {(i, l): [] for i in range(len(settings)) for l in labels}
    raw = []
    for f in frames:
        t0 = time.time()
        tr = train_pool[train_pool.fold != f["fold"]]
        va = train_pool[train_pool.fold == f["fold"]]
        res = knn_predict_all(f["X_train"], {l: tr[l] for l in labels}, f["groups_train"], f["X_val"],
                              settings, tcfg, metric, seed)
        for (i, l), (p_val, m_train) in res.items():
            m_val = evaluate(va[l].to_numpy(), p_val)
            row = {"fold": f["fold"], **{f"val_{c}": m_val[c] for c in CV_METRICS},
                   **{f"train_{c}": m_train[c] for c in CV_METRICS}}
            fold_rows[i, l].append(row)
            raw.append({"label": l, **settings[i], **row})
        # Checkpoint after every fold: an interrupted run keeps the folds already scored.
        pd.DataFrame(raw).to_csv(RESULTS / "m5_knn_tuning_folds.csv", index=False)
        print(f"fold {f['fold'] + 1}/{n_splits}: {len(settings)} settings x {len(labels)} targets "
              f"[{time.time() - t0:.0f}s]")

    def cv_summary(setting: dict, lbl: str) -> dict:
        """Mean +/- std over the folds (summarize_cv, pandas ddof=1) of a setting scored above."""
        return summarize_cv(pd.DataFrame(fold_rows[settings.index(setting), lbl]))

    # Cho: same columns as m5_tuning_log.csv, plus the in-fold training mean for the curve
    log_rows = []
    for i, s in enumerate(candidates):
        fm = pd.DataFrame(fold_rows[i, label])
        row = {"setting_id": i, **s, **summarize_cv(fm), f"train_{select_by}_mean": fm[f"train_{select_by}"].mean()}
        log_rows.append(row)
        print(f"[{i + 1}/{len(candidates)}] k={s['k']} weights={s['weights']} -> CV(train-only) {select_by} "
              f"{row[f'cv_train_{select_by}_mean']:.4f} (+/- {row[f'cv_train_{select_by}_std']:.4f})")
    log = pd.DataFrame(log_rows)
    log.to_csv(RESULTS / "m5_knn_tuning_log.csv", index=False)
    print(f"\nwrote {RESULTS / 'm5_knn_tuning_log.csv'} ({len(log)} settings)")

    # Cho: winner = best mean training-only CV select_by (pr_auc) same as run_lgbm_tuning
    best_row = log.loc[log[f"cv_train_{select_by}_mean"].idxmax()]  # first in candidate order on ties
    # Look the winner up in candidates (plain int/str values), not the logged DataFrame.
    best = dict(candidates[int(best_row["setting_id"])])
    print(f"\nbest setting (by mean training-only CV {select_by}): {best}")

    # --- validation curve: k against train/CV(train-only) score with the winning weights.
    # Each point was already scored in stage 1, so it is read from the log instead of refit. ---
    curve = log[log.weights == best["weights"]].sort_values("k")[
        ["k", f"cv_train_{select_by}_mean", f"cv_train_{select_by}_std", f"train_{select_by}_mean"]]
    curve.to_csv(RESULTS / "m5_knn_validation_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.errorbar(curve.k, curve[f"cv_train_{select_by}_mean"], yerr=curve[f"cv_train_{select_by}_std"],
               marker="s", capsize=4, label="cross-validated (training split only)")
    if curve[f"train_{select_by}_mean"].notna().any():
        ax.plot(curve.k, curve[f"train_{select_by}_mean"], marker="o",
                label=f"training (in-fold, {int(tcfg['train_score_n']):,}-row sample)")
    ax.axvline(best["k"], color="grey", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("k (number of neighbours)"); ax.set_ylabel(f"mean {select_by}")
    ax.set_title(f"k-NN ({label}): {select_by} against k, training-only CV\n"
                f"(weights={best['weights']}, metric={metric})")
    ax.legend()
    fig.tight_layout()
    fig_dir = ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig_m5_knn_validation_curve.png", dpi=120)
    plt.close(fig)
    print(f"wrote {fig_dir / 'fig_m5_knn_validation_curve.png'}")

    # --- Stage 2: compare the finalists once, on split == "val" (untouched by stage 1) ---
    # Cho: as fit_once_score_once -- fit on the whole training split, score once on split == "val" --
    # Cho: but one neighbour search serves the M4 baseline and the M5 winner on both targets.
    print(f"\nStage 2 (compare once, held-out validation split):")
    t0 = time.time()
    train_rows, val_rows = df[df.split == "train"], df[df.split == "val"]
    X_train, X_val = prepare_fn(train_rows, val_rows)
    finalists = [baseline] + ([best] if best != baseline else [])
    res = knn_predict_all(X_train, {l: train_rows[l] for l in labels}, train_rows.subject_id, X_val,
                          finalists, tcfg, metric, seed)
    print(f"one neighbour search for {len(finalists)} setting(s) x {len(labels)} targets "
          f"[{time.time() - t0:.0f}s]")

    def once(name: str, setting: dict, lbl: str):
        """Stage-2 (metrics dict, validation predictions) of a finalist, as fit_once_score_once returns."""
        p_val, m_train = res[finalists.index(setting), lbl]
        m_val = evaluate(val_rows[lbl].to_numpy(), p_val)
        preds = val_rows[["subject_id", "hadm_id", "snapshot_time", "y_24h", "y_48h"]].copy()
        preds["p"] = p_val
        row = {f"val_{c}": m_val[c] for c in CV_METRICS}
        row.update({f"train_full_{c}": m_train[c] for c in CV_METRICS})
        print(f"{name} ({lbl}): val {select_by} {row[f'val_{select_by}']:.4f}")
        return row, preds

    # Cho: the same three finalists as LightGBM's m5_comparison.csv: reference, M4 baseline, and M5 tuned.
    ref_model = DummyClassifier(strategy="most_frequent").fit(train_rows[numeric], train_rows[label])
    ref_p_val = ref_model.predict_proba(val_rows[numeric])[:, 1]
    ref_m_val = evaluate(val_rows[label].to_numpy(), ref_p_val)
    ref_row = {f"val_{c}": ref_m_val[c] for c in CV_METRICS}
    ref_preds = val_rows[["subject_id", "hadm_id", "snapshot_time", "y_24h", "y_48h"]].copy()
    ref_preds["p"] = ref_p_val
    ref_fm = cv_fit_and_score(frames, lambda X, y, groups: DummyClassifier(strategy="most_frequent").fit(X, y))
    ref_row.update(summarize_cv(ref_fm))

    base_row, base_preds = once("k-NN, M4 baseline (untuned)", baseline, label)
    base_row.update(cv_summary(baseline, label))

    tuned_row, tuned_preds = once("k-NN, M5 tuned", best, label)
    tuned_row.update(cv_summary(best, label))

    # Secondary target (y_48h): reference, M4 baseline and the winning setting, without separate tuning.
    # Cho: all three rows on y_48h too, as run_lgbm_tuning does (logistic only reports the tuned one).
    # Cho: the reference's CV needs only the y_48h labels, so the y_24h frames are reused with them.
    frames2 = [{**f, "y_train": train_pool.loc[train_pool.fold != f["fold"], label2],
                "y_val": train_pool.loc[train_pool.fold == f["fold"], label2].to_numpy()} for f in frames]
    ref_model2 = DummyClassifier(strategy="most_frequent").fit(train_rows[numeric], train_rows[label2])
    ref_p_val2 = ref_model2.predict_proba(val_rows[numeric])[:, 1]
    ref_row2 = {f"val_{c}": evaluate(val_rows[label2].to_numpy(), ref_p_val2)[c] for c in CV_METRICS}
    ref_row2.update(summarize_cv(
        cv_fit_and_score(frames2, lambda X, y, groups: DummyClassifier(strategy="most_frequent").fit(X, y))))

    base_row2, base_preds2 = once("k-NN, M4 baseline (untuned)", baseline, label2)
    base_row2.update(cv_summary(baseline, label2))

    tuned_row2, tuned_preds2 = once("k-NN, M5 tuned", best, label2)
    tuned_row2.update(cv_summary(best, label2))

    comparison = pd.DataFrame([
        {"model": "Reference: always no-transfer", "horizon": label, **ref_row},
        {"model": "Reference: always no-transfer", "horizon": label2, **ref_row2},
        {"model": "k-NN, M4 baseline (untuned)", "horizon": label, **baseline, **base_row},
        {"model": "k-NN, M4 baseline (untuned)", "horizon": label2, **baseline, **base_row2},
        {"model": "k-NN, M5 tuned", "horizon": label, **best, **tuned_row},
        {"model": "k-NN, M5 tuned", "horizon": label2, **best, **tuned_row2},
    ])
    # Cho: same writer and file layout as LightGBM (base_preds2 included), under m5_knn_* names
    _write_outputs(comparison, ref_preds, base_preds, tuned_preds, tuned_preds2, label, label2,
                  select_by, "p_knn_m4_baseline", "p_knn_m5_tuned",
                  RESULTS / "m5_knn_comparison.csv", RESULTS / "m5_knn_val_predictions.csv",
                  base_preds2=base_preds2)


# --------------------------------------------------------------------------------------------
# Shared output writer (used by run_lgbm_tuning, run_logistic_tuning and run_knn_tuning)
# --------------------------------------------------------------------------------------------

def _write_outputs(comparison, ref_preds, base_preds, tuned_preds, tuned_preds2, label, label2,
                   select_by, base_col, tuned_col_prefix, comparison_path, preds_path,
                   base_preds2=None) -> None:
    comparison.to_csv(comparison_path, index=False)
    print(f"\nwrote {comparison_path}")
    cols = ["model", "horizon", f"cv_train_{select_by}_mean", f"cv_train_{select_by}_std", f"val_{select_by}"]
    print("\n" + comparison.reindex(columns=cols).to_string(index=False, float_format="{:.4f}".format))

    id_cols = ["subject_id", "hadm_id", "snapshot_time"]
    preds = ref_preds.rename(columns={"p": "p_reference"}).merge(
        base_preds.rename(columns={"p": base_col})[id_cols + [base_col]],
        on=id_cols, how="left",
    ).merge(
        tuned_preds.rename(columns={"p": f"{tuned_col_prefix}_{label}"})[id_cols + [f"{tuned_col_prefix}_{label}"]],
        on=id_cols, how="left",
    ).merge(
        tuned_preds2.rename(columns={"p": f"{tuned_col_prefix}_{label2}"})[id_cols + [f"{tuned_col_prefix}_{label2}"]],
        on=id_cols, how="left",
    )
    if base_preds2 is not None:
        preds = preds.merge(
            base_preds2.rename(columns={"p": f"{base_col}_{label2}"})[id_cols + [f"{base_col}_{label2}"]],
            on=id_cols, how="left",
        )
    preds.to_csv(preds_path, index=False)
    print(f"wrote {preds_path} ({len(preds):,} rows, split == 'val' only)")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["lgbm", "logistic", "knn"], default="lgbm")
    parser.add_argument("--n-settings", type=int, help="override models.lgbm_tuning.n_settings (lgbm only)")
    parser.add_argument("--sample", type=int,
                        help="subsample ~N snapshots (whole patients) from the training pool, for a fast dry run")
    args = parser.parse_args(argv)

    cfg = load_config()
    n_splits = cfg["models"]["cv_folds"]
    seed = cfg["seed"]

    df = load_features(cfg)
    if args.sample:
        df = sample_patients(df, args.sample, seed)
    numeric, _ = feature_columns(df)

    if args.model == "lgbm":
        run_lgbm_tuning(df, numeric, cfg, n_splits, args.n_settings)
    elif args.model == "knn":
        run_knn_tuning(df, numeric, cfg, n_splits)
    else:
        run_logistic_tuning(df, numeric, cfg, n_splits)


if __name__ == "__main__":
    main()
