"""Simulated quoting: when would a quote one tick inside the spread have filled?

Rules (conservative on purpose; each is a parameter or a line to change):

1. The quote is set from the book as it was ``latency`` seconds ago: if the
   spread then was at least ``min_spread_ticks``, bid = best bid + 1 tick and
   ask = best ask - 1 tick.
2. A sell market order fills our bid if, just before it, our bid was strictly
   better than the venue's best bid (we were alone at the top). If our bid
   only *equalled* the best bid our queue position is unknown, so it counts
   only if the trade went through our price. Buys and our ask mirror this.
3. After a fill that side is dark for ``latency`` seconds (see it, re-post).
4. Inventory is ignored: each fill is scored by its own markout.

A real quote would change other traders' behaviour, so simulated results are
an optimistic bound.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import BaseEstimator
from ..events.types import EventType

__all__ = ["InsideSpreadQuoter"]


class InsideSpreadQuoter(BaseEstimator):
    def __init__(self, tick: float = 0.01, min_spread_ticks: int = 3, latency: float = 0.2,
                 quote_size: int = 100):
        self.tick = tick
        self.min_spread_ticks = min_spread_ticks
        self.latency = latency
        self.quote_size = quote_size

    def simulate_fills(self, events: pd.DataFrame, timeline: pd.DataFrame) -> pd.DataFrame:
        """One row per simulated fill: ``t, side (+1 bought, -1 sold), px, size, event_idx``.

        ``events`` and ``timeline`` need a float ``t`` column (seconds) on the
        same clock; ``timeline`` comes from :func:`minihawks.book.book_timeline`.
        """
        tick, eps = self.tick, self.tick * 1e-3
        et = events["etype"].to_numpy()
        t_ev = events["t"].to_numpy(float)
        bid_before = events["bid_px_before"].to_numpy(float)
        ask_before = events["ask_px_before"].to_numpy(float)
        trade_px = events["price"].to_numpy(float)
        trade_sz = events["size"].to_numpy()
        t_tl = timeline["t"].to_numpy(float)
        tl_bid, tl_ask = timeline["bid_px"].to_numpy(float), timeline["ask_px"].to_numpy(float)

        trades = np.flatnonzero((et == EventType.MO_BUY) | (et == EventType.MO_SELL))
        seen = np.searchsorted(t_tl, t_ev[trades] - self.latency, side="right") - 1
        ok = seen >= 0
        seen_bid = np.where(ok, tl_bid[np.maximum(seen, 0)], np.nan)
        seen_ask = np.where(ok, tl_ask[np.maximum(seen, 0)], np.nan)
        room = (seen_ask - seen_bid) >= self.min_spread_ticks * tick - eps

        rows, next_live = [], {1: -np.inf, -1: -np.inf}
        for n, i in enumerate(trades):
            if not room[n]:
                continue
            if et[i] == EventType.MO_SELL:        # hits bids -> we buy
                side, ours, best = 1, seen_bid[n] + tick, bid_before[i]
                alone = ours > best + eps
                through = abs(ours - best) <= eps and trade_px[i] < ours - eps
            else:                                 # lifts offers -> we sell
                side, ours, best = -1, seen_ask[n] - tick, ask_before[i]
                alone = ours < best - eps
                through = abs(ours - best) <= eps and trade_px[i] > ours + eps
            if not (alone or through) or t_ev[i] < next_live[side]:
                continue
            rows.append((t_ev[i], side, ours, min(self.quote_size, int(trade_sz[i])), i))
            next_live[side] = t_ev[i] + self.latency
        return pd.DataFrame(rows, columns=["t", "side", "px", "size", "event_idx"])
