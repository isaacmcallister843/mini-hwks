"""Shared helpers for E1 stage 1 scripts."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from minihawks.events.types import EventType as E
from minihawks.toxicity import CostModel, add_markouts

SYMS = ["ATAT", "CRNX", "DRS", "FORM", "SRRK", "VITL", "WSBC", "ZLAB"]
CACHE = Path("data/e1cache")
HORIZONS = (5, 30, 120, 300)
TEST_FROM = "2025-03-10"


def dates(sym):
    return sorted(p.stem for p in (CACHE / sym).glob("*.pkl"))


def load(sym, date):
    return pickle.loads((CACHE / sym / f"{date}.pkl").read_bytes())


def with_markouts(fills, day, costs=CostModel()):
    f = add_markouts(fills, day["timeline"], HORIZONS, costs)
    tl = day["timeline"]
    t, mid = tl["t"].to_numpy(float), tl["mid"].to_numpy(float)
    i = np.searchsorted(t, f["t"].to_numpy(float), side="right") - 1
    f["jump"] = f["side"].to_numpy() * (mid[np.maximum(i, 0)] - f["mid_at_fill"].to_numpy())
    f["trade_size"] = day["events"]["size"].to_numpy()[f["event_idx"].to_numpy()] if len(f) else []
    return f


def signed_flow(events, times, sides, lag, window):
    """side * (market-sell volume - market-buy volume) over [t-lag-window, t-lag): positive
    when recent flow is in the direction of the order that fills us."""
    t = events["t"].to_numpy(float)
    et = events["etype"].to_numpy()
    sg = np.where(et == E.MO_SELL, 1.0, np.where(et == E.MO_BUY, -1.0, 0.0))
    vol = events["size"].to_numpy(float) * (sg != 0)
    cs = np.concatenate([[0], np.cumsum(sg * vol)])
    cv = np.concatenate([[0], np.cumsum(vol)])
    q = np.asarray(times, float) - lag
    hi = np.searchsorted(t, q, side="left")
    lo = np.searchsorted(t, q - window, side="left")
    return np.asarray(sides) * (cs[hi] - cs[lo]), cv[hi] - cv[lo]


def time_since_trade(events, times, lag):
    t = events["t"].to_numpy(float)
    et = events["etype"].to_numpy()
    tt = t[(et == E.MO_BUY) | (et == E.MO_SELL)]
    q = np.asarray(times, float) - lag
    k = np.searchsorted(tt, q, side="left") - 1
    return np.where(k >= 0, q - tt[np.maximum(k, 0)], q)


def day_clustered(f, col, keys=("symbol", "date")):
    """Mean of per-stock-day means, its standard error and t."""
    g = f.groupby(list(keys))[col].mean().dropna()
    if len(g) < 2:
        return np.nan, np.nan, np.nan, len(g)
    m, se = g.mean(), g.std(ddof=1) / np.sqrt(len(g))
    return float(m), float(se), float(m / se) if se > 0 else np.nan, len(g)
