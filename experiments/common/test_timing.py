"""Tests for experiments/common/timing.py:  .venv-arm\\Scripts\\python -m pytest experiments/common/test_timing.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import timing as T  # noqa: E402

idx = pd.bdate_range("2020-01-01", periods=600)
rng = np.random.default_rng(0)
ret = pd.Series(rng.normal(3e-4, 0.01, len(idx)), index=idx)


def test_buy_and_hold():
    df = T.run(pd.Series(1.0, index=idx), ret)
    # first day: position decided at close of day 0 applies from day 1
    assert np.allclose(df.R.values[1:], ret.values[1:])
    st = T.stats(df.iloc[1:])
    assert abs(st["alpha_ann"]) < 1e-3 and abs(st["beta"] - 1) < 1e-9


def test_flat():
    df = T.run(pd.Series(0.0, index=idx), ret, costs=T.research_cost(idx))
    assert (df.R == 0).all()


def test_costs_and_timing():
    pos = pd.Series(0.0, index=idx)
    pos.iloc[10] = 1.0                                   # buy at close 10, sell at close 11
    df = T.run(pos, ret, costs=T.research_cost(idx))
    assert df.w.iloc[11] == 1 and df.w.sum() == 1
    assert np.isclose(df.R.iloc[11], ret.iloc[11] - 2e-4)
    assert np.isclose(df.R.iloc[12], -2e-4)
    L, g, _ = T.round_trips(df)
    assert list(L) == [1] and np.isclose(g[0], ret.iloc[11])


def test_on_minus_off_and_placebo():
    pos = pd.Series((ret.shift(-1) > 0).astype(float), index=idx)   # a cheating rule: huge on minus off
    st = T.stats(T.run(pos, ret))
    assert st["on_minus_off_t"] > 10
    pl = T.placebo(pos, ret, lambda d: d.R.sum(), n=50)
    assert len(pl) == 50 and pl.max() < T.run(pos, ret).R.sum()


def test_nw_mean():
    m, t = T.nw_mean(ret.values)
    assert np.isclose(m, ret.mean())


def test_never_invested_with_idle_at_bill_rate():
    """Round 6 yardstick: a rule that is never invested, with idle cash at the bill rate, has alpha 0 and beta 0."""
    rf = pd.Series(np.abs(rng.normal(1.5e-4, 2e-5, len(idx))), index=idx)
    df = T.run(pd.Series(0.0, index=idx), ret, costs=T.research_cost(idx), rf=rf, idle=rf)
    st = T.stats(df)
    assert abs(st["alpha_ann"]) < 1e-12 and abs(st["beta"]) < 1e-12
    assert np.isclose(st["growth_of_1"], float((1 + rf).prod()))  # day 0 is idle too
