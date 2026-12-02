"""5-fold cross-validation for the LightGBM baseline, grouped and stratified by patient.

Folds are built once on the combined train+validation patient pool, stratified by
whether the patient ever had an unplanned ward-to-ICU transfer (the same variable
split.py stratifies the fixed split on), so every snapshot from one patient stays in
a single fold. The test split is never read here.

LightGBM is trained with `metric="average_precision"` (passed to fit_lgbm), so early
stopping itself tracks PR-AUC on the held-out fraction -- the team's explicit choice,
to match the selection metric used everywhere else (models.lgbm_tuning.select_by: pr_auc),
even though PR-AUC is noisier than ROC-AUC on the small internal early-stopping slice
(a few dozen positives). ROC-AUC, recall/precision at the top 10%, and Brier are still
reported as secondary metrics -- see reports/data_pipeline.md and the M4 report for why
ROC-AUC alone can look deceptively strong while precision in the clinically relevant top
decile stays low. This script trains either LightGBM (--model lgbm, default) or logistic
regression (--model logistic) -- no reference or k-NN.

Categorical levels (LightGBM) and the ColumnTransformer (logistic regression) are refit
inside every fold, on that fold's own training patients only -- nothing is shared across
folds except the fold assignment itself.

Run: python -m icu_forecast.models.train [--model lgbm|logistic]
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from icu_forecast.config import ROOT, load_config
from icu_forecast.models.evaluate import evaluate
from icu_forecast.models.lgbm import fit_lgbm
from icu_forecast.models.logistic import fit_logistic, to_linear_frame_local
from icu_forecast.prepare import CATEGORICAL, LABELS, feature_columns, load_features


def plot_accuracy_vs_roc_auc(fold_results: dict[str, pd.DataFrame], path) -> None:
    """Accuracy per fold against the trivial 'always predict negative' floor, next to ROC-AUC for contrast.

    Accuracy at a 0.5 threshold is not a metric this project reports as a measure of model quality
    (see reports/data_pipeline.md and the M4 report) -- at <2% prevalence, 'always negative' already
    scores ~98-99%, so accuracy barely moves regardless of how good the model is. This figure exists
    to show that explicitly, not to recommend using accuracy for anything.
    """
    fig, axes = plt.subplots(1, len(fold_results), figsize=(6 * len(fold_results), 4.5), sharey=True)
    if len(fold_results) == 1:
        axes = [axes]
    for ax, (label, fm) in zip(axes, fold_results.items()):
        x = fm.fold
        ax.bar(x, fm.accuracy, color="#999999", label="Accuracy (0.5 threshold)")
        ax.axhline(fm.always_negative_accuracy.mean(), color="#999999", linestyle="--", linewidth=1,
                   label="'Always negative' accuracy floor")
        ax.plot(x, fm.roc_auc, color="#27ae60", marker="o", linewidth=2, label="ROC-AUC")
        ax.set_xlabel("Fold")
        ax.set_xticks(x)
        ax.set_ylim(0, 1.03)
        ax.set_title(f"{label.replace('y_', '').replace('h', ' h')} horizon")
    axes[0].set_ylabel("Score")
    axes[0].legend(fontsize=8, loc="center right")
    fig.suptitle("Accuracy looks high and flat; ROC-AUC is where the real signal shows up")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _patient_table(cfg: dict) -> pd.DataFrame:
    """One row per patient in the whole cohort, with its split label and 'ever transferred' flag."""
    cohort = pd.read_parquet(cfg["paths"]["processed"] / "cohort.parquet")
    split = pd.read_csv(cfg["paths"]["processed"] / "split.csv")
    adm = cohort.merge(split, on="subject_id", how="inner")
    return adm.groupby("subject_id").agg(
        ever_icu=("first_icu_time", lambda s: s.notna().any()),
        split=("split", "first"),
    )


def _assign_folds(pool: pd.DataFrame, n_splits: int, seed: int) -> pd.DataFrame:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pool = pool.reset_index()
    pool["fold"] = -1
    for i, (_, fold_idx) in enumerate(skf.split(pool, pool.ever_icu)):
        pool.loc[fold_idx, "fold"] = i
    return pool[["subject_id", "fold"]]


def patient_fold_assignment(cfg: dict, n_splits: int) -> pd.DataFrame:
    """One row per patient in the train+val pool, with its fold id and 'ever transferred' flag.

    Used by the M4 baseline (train.py's own 5-fold CV below): folds are built on the combined
    80% train+validation pool, so there is no further held-out validation split left over after
    tuning -- fine for a fixed, untuned baseline, but not for M5's tuning protocol (see
    train_only_fold_assignment).
    """
    patients = _patient_table(cfg)
    pool = patients[patients.split.isin(["train", "val"])]
    return _assign_folds(pool, n_splits, cfg["seed"])


def train_only_fold_assignment(cfg: dict, n_splits: int) -> pd.DataFrame:
    """One row per patient in the training split ONLY, with its fold id.

    M5's tuning protocol (Section 4.3): hyperparameters are chosen by cross-validation inside the
    training data alone, so the validation split plays no part in choosing them and its score
    stays an honest, independent check when the finalists are compared once (see
    models/tune.py's fit_once_score_once). The locked 20% test split is still never read here.
    """
    patients = _patient_table(cfg)
    pool = patients[patients.split == "train"]
    return _assign_folds(pool, n_splits, cfg["seed"])


def to_tree_frame_local(df: pd.DataFrame, numeric: list[str], categories: dict[str, list[str]]) -> pd.DataFrame:
    """Same as prepare.to_tree_frame, but with categories computed fresh for this fold's training data."""
    X = df[numeric + list(categories)].copy()
    for col, levels in categories.items():
        X[col] = pd.Categorical(X[col], categories=levels)
    return X


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["lgbm", "logistic"], default="lgbm",
                        help="which model's 5-fold CV baseline to run")
    args = parser.parse_args(argv)

    cfg = load_config()
    n_splits = cfg["models"]["cv_folds"]
    df = load_features(cfg)
    numeric, _ = feature_columns(df)

    fold_map = patient_fold_assignment(cfg, n_splits)
    pool = df.merge(fold_map, on="subject_id", how="inner")
    print(f"CV pool: {pool.subject_id.nunique():,} patients, {len(pool):,} snapshots, "
          f"{n_splits} folds, model={args.model}")

    rows = []
    fold_results = {}
    for label in LABELS:
        print(f"\n=== {label} ({args.model}) ===")
        fold_metrics = []
        for k in range(n_splits):
            train_fold = pool[pool.fold != k]
            val_fold = pool[pool.fold == k]

            if args.model == "lgbm":
                categories = {c: sorted(train_fold[c].dropna().unique().tolist()) for c in CATEGORICAL}
                X_train = to_tree_frame_local(train_fold, numeric, categories)
                X_val = to_tree_frame_local(val_fold, numeric, categories)
                model = fit_lgbm(X_train, train_fold[label], train_fold.subject_id, cfg, metric="average_precision")
            else:
                X_train, X_val = to_linear_frame_local(train_fold, val_fold, numeric, CATEGORICAL)
                model = fit_logistic(X_train, train_fold[label], cfg)

            p_val = model.predict_proba(X_val)[:, 1]
            y_val = val_fold[label].to_numpy()
            m = evaluate(y_val, p_val)
            m["fold"] = k
            # accuracy at a 0.5 threshold -- not used as a criterion anywhere in this project (see
            # reports/data_pipeline.md); computed here only so plot_accuracy_vs_roc_auc can show why.
            m["accuracy"] = ((p_val >= 0.5) == y_val).mean()
            m["always_negative_accuracy"] = 1 - m["prevalence"]

            # Training-fold scores (M5 overfitting check): same metrics, same fold, on the rows the
            # model was fit on. A training score close to the validation score is evidence against
            # overfitting; a training score far above it is evidence for it.
            p_train = model.predict_proba(X_train)[:, 1]
            y_train = train_fold[label].to_numpy()
            m_train = evaluate(y_train, p_train)
            for key, value in m_train.items():
                m[f"train_{key}"] = value
            m["train_accuracy"] = ((p_train >= 0.5) == y_train).mean()

            fold_metrics.append(m)
            print(f"fold {k}: n={m['n']:,} roc_auc={m['roc_auc']:.4f} (train {m['train_roc_auc']:.4f}) "
                  f"pr_auc={m['pr_auc']:.4f} (train {m['train_pr_auc']:.4f}) "
                  f"recall_top10={m['recall_top10']:.4f} precision_top10={m['precision_top10']:.4f} "
                  f"accuracy={m['accuracy']:.4f} (always-negative floor={m['always_negative_accuracy']:.4f})")

        fm = pd.DataFrame(fold_metrics)
        fold_results[label] = fm
        summary = {"horizon": label, "n_folds": n_splits}
        core_metrics = ["roc_auc", "pr_auc", "recall_top10", "precision_top10", "precision_at_recall30",
                        "brier", "accuracy"]
        for metric in core_metrics:
            summary[f"{metric}_mean"] = fm[metric].mean()
            summary[f"{metric}_std"] = fm[metric].std()
            train_col = f"train_{metric}"
            if train_col in fm.columns:
                summary[f"{train_col}_mean"] = fm[train_col].mean()
                summary[f"{train_col}_std"] = fm[train_col].std()
        rows.append(summary)
        print(f"-> mean ROC-AUC across {n_splits} folds: {fm.roc_auc.mean():.4f} (+/- {fm.roc_auc.std():.4f}), "
              f"vs training {fm.train_roc_auc.mean():.4f} (+/- {fm.train_roc_auc.std():.4f})")
        print(f"-> mean accuracy: {fm.accuracy.mean():.4f}, vs always-negative floor "
              f"{fm.always_negative_accuracy.mean():.4f} -- barely higher despite real ROC-AUC/recall gains")

    results = pd.DataFrame(rows)
    out = ROOT / "reports" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    table_name = f"{args.model}_5fold_cv.csv"
    results.to_csv(out / table_name, index=False)
    print(f"\nwrote {out / table_name}")
    print(results.to_string(index=False, float_format="{:.4f}".format))

    # lgbm keeps its original (already-committed) figure name; logistic gets its own, so neither
    # run overwrites the other.
    suffix = "" if args.model == "lgbm" else f"_{args.model}"
    fig_path = ROOT / "reports" / "figures" / f"fig10_accuracy_vs_roc_auc{suffix}.png"
    plot_accuracy_vs_roc_auc(fold_results, fig_path)
    print(f"wrote {fig_path}")


if __name__ == "__main__":
    main()
