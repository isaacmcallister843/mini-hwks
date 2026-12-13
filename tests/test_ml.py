import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")
from minihawks import ml  # noqa: E402


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    n = 1200
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n),
                       "date": np.repeat(pd.date_range("2024-01-01", periods=6).date, n // 6)})
    df["label"] = (df.x1 + 0.3 * rng.normal(size=n) > 0.8).astype(int)   # imbalanced
    df["y"] = df.x1 * 2 + rng.normal(size=n) * 0.1
    return df


def test_day_folds_partition_dates(frame):
    folds = ml.day_folds(frame.date, 3, seed=1)
    assert sorted(np.concatenate(folds)) == sorted(frame.date.unique())
    assert [list(f) for f in folds] == [list(f) for f in ml.day_folds(frame.date, 3, seed=1)]


def test_undersample_uses_given_target(frame):
    out = ml.quick_under_sample(frame, "label")
    assert out.label.value_counts().nunique() == 1


def test_classifier_cv_runs_and_ranks_signal(frame):
    folds = ml.day_folds(frame.date, 3)
    model, res, imp = ml.create_model_class(["x1", "x2"], "label", folds, frame, verbose=False)
    assert len(res) == 3 and imp.iloc[0].feature == "x1"
    assert res.accuracy.mean() > 0.7


def test_regressor_cv_runs(frame):
    folds = ml.day_folds(frame.date, 3)
    model, res, imp = ml.create_model_vol_forcast(["x1", "x2"], "y", folds, frame, verbose=False)
    assert res.r2.mean() > 0.9 and imp.iloc[0].feature == "x1"
