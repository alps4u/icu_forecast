"""Logistic regression fit helper, shared by models.train (the 5-fold CV entry point) and
models.tune (the M5 hyperparameter search).

Unlike LightGBM, logistic regression needs numeric input: missing values imputed (with
indicators), numeric features scaled, categoricals one-hot encoded. The ColumnTransformer that
does this (prepare.build_preprocessor) is refit inside every fold, on that fold's own training
patients only -- same discipline as LightGBM's category levels in train.py's to_tree_frame_local;
nothing is shared across folds.

Class weighting ("none" / "balanced" / "positive10") is a lever on top of the same binary
log-loss objective -- it reweights how much a false negative on the rare positive class costs
during training, without changing the loss family itself (see models/lgbm.py's docstring for
the same idea discussed for LightGBM, where it is not yet used).
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from icu_forecast.prepare import build_preprocessor

WEIGHTS = {"none": None, "balanced": "balanced", "positive10": {0: 1, 1: 10}}


def to_linear_frame_local(train_fold: pd.DataFrame, other_fold: pd.DataFrame,
                           numeric: list[str], categorical: list[str]):
    """Fit prepare.build_preprocessor on train_fold only; transform both train_fold and other_fold
    with it. other_fold is whatever this fold is being scored on -- a held-out CV fold, or a
    separate split entirely -- never used to fit the preprocessor itself."""
    cols = numeric + categorical
    pre = build_preprocessor(numeric, categorical).fit(train_fold[cols])
    return pre.transform(train_fold[cols]), pre.transform(other_fold[cols])


def fit_logistic(X, y: pd.Series, cfg: dict, overrides: dict | None = None) -> LogisticRegression:
    settings = {**cfg["models"]["logistic"], **(overrides or {})}
    kwargs = dict(C=settings["C"], penalty=settings["penalty"], solver=settings["solver"],
                  class_weight=WEIGHTS[settings["weight"]], max_iter=int(settings["max_iter"]),
                  random_state=cfg["seed"])
    if settings["penalty"] == "elasticnet":
        kwargs["l1_ratio"] = settings["l1_ratio"]
    model = LogisticRegression(**kwargs)
    with threadpool_limits(limits=1):
        model.fit(X, y)
    return model
