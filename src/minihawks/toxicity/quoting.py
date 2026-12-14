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

__all__ = ["InsideSpreadQuoter", "LadderQuoter"]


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


class LadderQuoter(BaseEstimator):
    """A quote ``delta`` ticks relative to the touch, on both sides.

    * From the book as it was ``latency`` seconds ago: bid = seen best bid +
      ``delta`` ticks, ask = seen best ask - ``delta`` ticks, only if the seen
      spread was at least ``min_spread_ticks`` and the two quotes do not cross.
      ``delta = +1`` is one tick inside (as :class:`InsideSpreadQuoter`), ``0``
      joins the touch, negative values sit behind it.
    * If our price is strictly better than the venue's best just before a
      market order, we are alone at the top and any market order on that side
      fills us first (size ``min(quote_size, order size)``).
    * Otherwise other orders may be ahead of us and the sweep must reach our
      price. ``fill_rule="pessimistic"``: some print strictly worse than our
      price. ``"optimistic"``: some print at or through it. Size:
      ``min(quote_size, shares printed at or through our price)``.
    * After a fill that side is dark for ``latency`` seconds.

    ``prints`` (from ``build_event_table(..., return_prints=True)``) holds each
    print of each market order. Without it the event's worst price stands in
    for the sweep. For ``delta = +1`` this agrees with
    :class:`InsideSpreadQuoter` except that it also fills when the book moved
    up past our bid and the sweep came back down through it (the older class
    ignores that case).
    """

    def __init__(self, delta: int = 1, tick: float = 0.01, min_spread_ticks: int = 3,
                 latency: float = 0.5, quote_size: int = 100, fill_rule: str = "pessimistic"):
        self.delta = delta
        self.tick = tick
        self.min_spread_ticks = min_spread_ticks
        self.latency = latency
        self.quote_size = quote_size
        self.fill_rule = fill_rule

    def simulate_fills(self, events: pd.DataFrame, timeline: pd.DataFrame,
                       prints: pd.DataFrame | None = None) -> pd.DataFrame:
        tick, eps, dlt = self.tick, self.tick * 1e-3, self.delta
        if self.fill_rule not in ("pessimistic", "optimistic"):
            raise ValueError("fill_rule must be 'pessimistic' or 'optimistic'")
        pess = self.fill_rule == "pessimistic"
        et = events["etype"].to_numpy()
        t_ev = events["t"].to_numpy(float)
        bid_before = events["bid_px_before"].to_numpy(float)
        ask_before = events["ask_px_before"].to_numpy(float)
        worst = events["price"].to_numpy(float)
        total = events["size"].to_numpy()
        t_tl = timeline["t"].to_numpy(float)
        tl_bid, tl_ask = timeline["bid_px"].to_numpy(float), timeline["ask_px"].to_numpy(float)

        trades = np.flatnonzero((et == EventType.MO_BUY) | (et == EventType.MO_SELL))
        if prints is not None and len(prints):
            pr = prints.sort_values("event_idx", kind="stable")
            p_ev = pr["event_idx"].to_numpy(np.int64)
            p_px, p_sz = pr["price"].to_numpy(float), pr["size"].to_numpy(float)
            lo = np.searchsorted(p_ev, trades, side="left")
            hi = np.searchsorted(p_ev, trades, side="right")
        else:
            p_px = p_sz = lo = hi = None
        seen = np.searchsorted(t_tl, t_ev[trades] - self.latency, side="right") - 1
        ok = seen >= 0
        seen_bid = np.where(ok, tl_bid[np.maximum(seen, 0)], np.nan)
        seen_ask = np.where(ok, tl_ask[np.maximum(seen, 0)], np.nan)
        our_bid, our_ask = seen_bid + dlt * tick, seen_ask - dlt * tick
        room = ((seen_ask - seen_bid) >= self.min_spread_ticks * tick - eps) & (our_bid < our_ask - eps)

        rows, next_live = [], {1: -np.inf, -1: -np.inf}
        for n, i in enumerate(trades):
            if not room[n]:
                continue
            sell = et[i] == EventType.MO_SELL
            side = 1 if sell else -1
            if t_ev[i] < next_live[side]:
                continue
            ours = our_bid[n] if sell else our_ask[n]
            best = bid_before[i] if sell else ask_before[i]
            alone = (ours > best + eps) if sell else (ours < best - eps)
            if alone:
                size = min(self.quote_size, int(total[i]))
            else:
                if p_px is not None and hi[n] > lo[n]:
                    px, sz = p_px[lo[n]:hi[n]], p_sz[lo[n]:hi[n]]
                else:
                    px, sz = np.array([worst[i]]), np.array([float(total[i])])
                adv = (ours - px) if sell else (px - ours)       # > 0: printed through our price
                through = adv > eps if pess else adv > -eps
                if not np.any(through):
                    continue
                reach = sz[adv > -eps].sum()
                size = int(min(self.quote_size, reach))
                if size <= 0:
                    continue
            rows.append((t_ev[i], side, ours, size, i, bool(alone)))
            next_live[side] = t_ev[i] + self.latency
        return pd.DataFrame(rows, columns=["t", "side", "px", "size", "event_idx", "alone"])
