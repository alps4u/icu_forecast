"""M5: hyperparameter search for LightGBM (--model lgbm, default) or logistic regression
(--model logistic), following the two-stage protocol in M5 Section 4.3.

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

Stage 2 -- compare the finalists once, on the held-out validation split: the reference, the M4
baseline hyperparameters, and the winning tuned setting are each fit ONCE on the *entire* training
split (no folds) and scored ONCE on split=="val" -- data untouched by stage 1, so its score is an
honest, independent check (fit_once_score_once). Per the M5 instructions, this comparison happens
exactly once; settings are not revisited afterward. The winning setting is then also scored this
way on the secondary target, y_48h, without separate tuning.

The locked 20% test split is never read by this script (verified by tests/test_no_leakage.py); it
stays reserved for the single, final evaluation at M6.

Writes (lgbm / logistic names differ so neither run overwrites the other):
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

Run: python -m icu_forecast.models.tune [--model lgbm|logistic] [--n-settings N] [--sample N]
"""

import argparse
import itertools
import random
import time

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier

from icu_forecast.config import ROOT, load_config
from icu_forecast.models.evaluate import evaluate
from icu_forecast.models.knn import sample_patients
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
# Shared output writer (used by both run_lgbm_tuning and run_logistic_tuning)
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
    parser.add_argument("--model", choices=["lgbm", "logistic"], default="lgbm")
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
    else:
        run_logistic_tuning(df, numeric, cfg, n_splits)


if __name__ == "__main__":
    main()
