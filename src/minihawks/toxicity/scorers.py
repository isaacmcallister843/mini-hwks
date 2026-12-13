"""Toxicity scorers: anything that rates a fill by how likely flow is against it.

Interface (duck-typed, like scikit-learn estimators):

    scorer.fit(train_days)          -> self   train_days: list of DayData
    scorer.score(day, fills)        -> array   higher = more toxic

``score`` must only use information from before ``fill.t - decision_lag``.
The walk-forward study clones the scorer for every window, so anything
learned must live in attributes ending in ``_``.

Two scorers are provided so a result can be checked against a baseline:
``HawkesFlowScorer`` (the model) and ``TradeImbalanceScorer`` (recent
signed trade volume, the "lagged order flow imbalance" benchmark). If the
Hawkes scorer does not beat the baseline, it has not earned its complexity.
"""
from __future__ import annotations

import numpy as np

from ..base import BaseEstimator, check_is_fitted, clone
from ..events.types import EventType
from ..hawkes import LogSizeMarks, MultiScaleHawkes

__all__ = ["HawkesFlowScorer", "TradeImbalanceScorer"]


def _concat_days(days, offset_gap=3600.0):
    """Stack several days on one clock with a quiet gap between them."""
    ts, cs, sizes, offset = [], [], [], 0.0
    for d in days:
        t = d.events["t"].to_numpy(float)
        ts.append(t + offset)
        cs.append(d.events["etype"].to_numpy())
        sizes.append(d.events["size"].to_numpy())
        offset = ts[-1][-1] + offset_gap
    return np.concatenate(ts), np.concatenate(cs), np.concatenate(sizes)


class HawkesFlowScorer(BaseEstimator):
    """Predicted one-sidedness against the fill over the next ``horizon`` seconds.

    For a bid fill (we bought): (E[MO_SELL] + E[CX_BID] - E[MO_BUY] - E[CX_ASK]) / total,
    using cascade-inclusive expected counts from a fitted Hawkes model, with
    the state taken at ``t_fill - decision_lag``. Ask fills mirror it. In [-1, 1].
    """

    def __init__(self, model=None, marks=None, horizon: float = 5.0, decision_lag: float = 0.0):
        self.model = model
        self.marks = marks
        self.horizon = horizon
        self.decision_lag = decision_lag

    def fit(self, train_days):
        t, c, sizes = _concat_days(train_days)
        self.marks_ = clone(self.marks or LogSizeMarks()).fit(sizes)
        self.model_ = clone(self.model or MultiScaleHawkes(n_types=len(EventType)))
        self.model_.fit(t, c, marks=self.marks_.transform(sizes))
        return self

    def score(self, day, fills):
        check_is_fitted(self, ["model_", "marks_"])
        ev = day.events
        w = self.marks_.transform(ev["size"].to_numpy())
        S = self.model_.states_at(ev["t"].to_numpy(float), ev["etype"].to_numpy(),
                                  fills["t"].to_numpy(float) - self.decision_lag, marks=w)
        ec = self.model_.expected_counts(S, self.horizon)
        sell = ec[:, EventType.MO_SELL] + ec[:, EventType.CX_BID]
        buy = ec[:, EventType.MO_BUY] + ec[:, EventType.CX_ASK]
        return fills["side"].to_numpy() * (sell - buy) / np.maximum(sell + buy, 1e-12)


class TradeImbalanceScorer(BaseEstimator):
    """Baseline: signed market-order volume over the last ``window`` seconds.

    For a bid fill: (sell volume - buy volume) / total over
    [t - lag - window, t - lag). Nothing to learn; ``fit`` is a no-op.
    """

    def __init__(self, window: float = 10.0, decision_lag: float = 0.0):
        self.window = window
        self.decision_lag = decision_lag

    def fit(self, train_days):
        self.fitted_ = True
        return self

    def score(self, day, fills):
        ev = day.events
        t = ev["t"].to_numpy(float)
        et = ev["etype"].to_numpy()
        signed = np.where(et == EventType.MO_SELL, 1.0, np.where(et == EventType.MO_BUY, -1.0, 0.0))
        vol = ev["size"].to_numpy(float) * (signed != 0)
        cs_signed = np.concatenate([[0], np.cumsum(signed * vol)])
        cs_vol = np.concatenate([[0], np.cumsum(vol)])
        hi = np.searchsorted(t, fills["t"].to_numpy(float) - self.decision_lag, side="left")
        lo = np.searchsorted(t, fills["t"].to_numpy(float) - self.decision_lag - self.window, side="left")
        num, den = cs_signed[hi] - cs_signed[lo], cs_vol[hi] - cs_vol[lo]
        return fills["side"].to_numpy() * num / np.maximum(den, 1e-12)
