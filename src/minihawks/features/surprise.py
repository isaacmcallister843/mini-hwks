"""Surprise features: how unexpected was the order that filled us?

Impact is proportional to surprise: prices respond to the part of order flow
that was not predicted (Madhavan, Richardson and Roomans 1997). A Hawkes
intensity predicts the next order, so ``log(lambda / background)`` for the
filling order's type measures how expected it was: 0 in a quiet book, large
during a run of similar orders. See ``docs/experiments/00_shared_components.md`` C.

Sides follow the fill convention: ``side = +1`` we bought (a market sell hit
our bid), ``-1`` we sold. Everything is read at ``t - lag`` from strictly
earlier events.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..events.types import EventType as E

__all__ = ["surprise_features", "raw_state_features"]


def _types(sides):
    sides = np.asarray(sides)
    buy = sides > 0
    return {
        "a": np.where(buy, E.MO_SELL, E.MO_BUY),     # the aggressor that would fill us
        "b": np.where(buy, E.MO_BUY, E.MO_SELL),     # the other side's market orders
        "lo": np.where(buy, E.LO_BID, E.LO_ASK),     # limit adds next to us
        "cx": np.where(buy, E.CX_BID, E.CX_ASK),     # cancels next to us
    }


def _pick(arr, idx):
    return arr[np.arange(len(idx)), idx]


def surprise_features(model, events: pd.DataFrame, times, sides, lag: float = 0.5, marks=None,
                      tau=None, horizon: float = 5.0) -> pd.DataFrame:
    """Columns ``exc_same, exc_opp, exc_total, refill_same, flee_same, E_same, E_opp``.

    ``model``: a fitted :class:`~minihawks.MultiScaleHawkes` on the 6 MBO
    event types. ``events`` needs ``t`` and ``etype``. ``tau`` (seconds since
    the open at each decision time) selects the seasonal factor; default
    ``times - lag``, right when the day clock starts at the open.
    """
    q = np.asarray(times, float) - lag
    tau = q if tau is None else np.asarray(tau, float)
    S = model.states_at(events["t"].to_numpy(float), events["etype"].to_numpy(), q, marks=marks)
    lam = model.intensity(S, tau=tau)
    bg = np.broadcast_to(model.background(tau, len(q)), lam.shape)
    ec = model.expected_counts(S, horizon, tau=tau)
    k = _types(sides)
    ratio = lambda ix: np.log(np.maximum(_pick(lam, ix), 1e-300) / np.maximum(_pick(bg, ix), 1e-300))  # noqa: E731
    return pd.DataFrame({
        "exc_same": ratio(k["a"]), "exc_opp": ratio(k["b"]),
        "exc_total": np.log(lam.sum(axis=1) / bg.sum(axis=1)),
        "refill_same": ratio(k["lo"]), "flee_same": ratio(k["cx"]),
        "E_same": _pick(ec, k["a"]), "E_opp": _pick(ec, k["b"]),
    })


def raw_state_features(betas, events: pd.DataFrame, times, sides, lag: float = 0.5,
                       marks=None) -> pd.DataFrame:
    """Baseline with no fitted parameters: the decayed sums ``S_jk(t - lag)`` of the two
    market-order types at each rate, signed to our side: ``S_same_k, S_opp_k``.
    The intensities are fixed linear combinations of the full state, so a Hawkes
    feature earns its place only if it beats a regression on these."""
    from ..hawkes import core
    betas = np.asarray(betas, float)
    t, c, w = core.validate_events(events["t"].to_numpy(float), events["etype"].to_numpy(), marks)
    S = core.states_at(t, c, w, betas, len(E), np.asarray(times, float) - lag)
    k = _types(sides)
    out = {}
    for j, b in enumerate(betas):
        out[f"S_same_{j}"] = _pick(S[:, :, j], k["a"])
        out[f"S_opp_{j}"] = _pick(S[:, :, j], k["b"])
    return pd.DataFrame(out)
