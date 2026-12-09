"""M6 Section 5.2: the saved pipeline loads, the microproduct's predictions match the evaluated
pipeline's for fixed records, and invalid inputs produce a clear error instead of a crash or a
silently wrong answer.

Needs artifacts/final_pipeline.joblib and results/m6_test_predictions.csv, both written by
`python -m icu_forecast.models.final_eval`; skipped (not failed) if that has not been run yet.
"""

import numpy as np
import pandas as pd
import pytest

from icu_forecast import predict
from icu_forecast.config import ROOT, load_config
from icu_forecast.prepare import LABELS, load_features

CFG = load_config()
PREDICTIONS_PATH = ROOT / "results" / "m6_test_predictions.csv"

pytestmark = pytest.mark.skipif(
    not predict.PIPELINE_PATH.exists() or not PREDICTIONS_PATH.exists(),
    reason="run `python -m icu_forecast.models.final_eval` first",
)


def test_pipeline_loads():
    pipeline = predict.load_pipeline()
    assert set(pipeline["models"]) == set(LABELS)
    assert set(pipeline["thresholds"]) == set(LABELS)
    assert "numeric" in pipeline and "categories" in pipeline


def test_predictions_match_evaluated_pipeline():
    """predict.py's risk for a few fixed test-split records equals what final_eval.py recorded
    when it ran the single evaluation against the test set."""
    recorded = pd.read_csv(PREDICTIONS_PATH, parse_dates=["snapshot_time"]).head(25)
    df = load_features(CFG)
    rows = df.merge(recorded[["hadm_id", "snapshot_time"]], on=["hadm_id", "snapshot_time"], how="inner")
    assert len(rows) == len(recorded)

    preds = predict.predict(rows)
    recorded = recorded.set_index(["hadm_id", "snapshot_time"]).sort_index()
    rows_keyed = rows.set_index(["hadm_id", "snapshot_time"])

    for label in LABELS:
        actual = preds[label].risk
        actual.index = rows_keyed.index
        actual = actual.sort_index()
        expected = recorded[f"p_lgbm_{label}"]
        np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), rtol=1e-6, atol=1e-9)


def test_invalid_input_raises_clear_error():
    """A row missing the columns the schema expects fails with a clear error, not a crash or a
    silent wrong answer."""
    with pytest.raises(KeyError):
        predict.predict(pd.DataFrame([{"unexpected_column": 1}]))
