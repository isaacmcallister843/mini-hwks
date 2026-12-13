"""Rebuild a venue's top of book from MBO records.

T (trade) and F (fill) records do not change the book in Databento's
normalisation; the resting order's removal arrives as a following C (or M).
So the book is only consistent after the *last* record of an event; use
:func:`book_timeline` for anything that reads prices (mids, spreads, quotes).

MBO is per venue (XNAS.ITCH is Nasdaq only): this is Nasdaq's book, not the
consolidated NBBO.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["reconstruct_top_of_book", "book_timeline"]


def reconstruct_top_of_book(mbo: pd.DataFrame) -> pd.DataFrame:
    """Replay MBO records through an order book; return best bid/ask per record.

    Adds columns ``bid_px, bid_sz, ask_px, ask_sz`` (state *after* the record)
    and ``bid_px_before, ask_px_before`` (state *before* it). Empty sides are NaN.

    This is a plain-Python replay (dicts of orders and of price levels). It is
    O(1) per record except when the best level empties, which forces a scan of
    that side's levels. Fine for the less liquid names direction 1 targets;
    for AAPL-sized days you would want numba or Databento's own book tools.
    """
    orders: dict[int, tuple[str, float, int]] = {}
    levels = {"B": {}, "A": {}}
    best = {"B": np.nan, "A": np.nan}

    def recompute(side):
        lv = levels[side]
        if not lv:
            best[side] = np.nan
        else:
            best[side] = max(lv) if side == "B" else min(lv)

    def add_level(side, px, sz):
        lv = levels[side]
        lv[px] = lv.get(px, 0) + sz
        b = best[side]
        if np.isnan(b) or (px > b if side == "B" else px < b):
            best[side] = px

    def remove_level(side, px, sz):
        lv = levels[side]
        left = lv.get(px, 0) - sz
        if left > 0:
            lv[px] = left
        else:
            lv.pop(px, None)
            if px == best[side]:
                recompute(side)

    n = len(mbo)
    out = np.full((n, 6), np.nan)
    actions = mbo["action"].to_numpy()
    sides = mbo["side"].to_numpy()
    prices = mbo["price"].to_numpy()
    sizes = mbo["size"].to_numpy()
    oids = mbo["order_id"].to_numpy()

    for i in range(n):
        out[i, 4] = best["B"]
        out[i, 5] = best["A"]
        a, s = actions[i], sides[i]
        if a == "A" and s in levels:
            orders[oids[i]] = (s, prices[i], sizes[i])
            add_level(s, prices[i], sizes[i])
        elif a == "C":
            o = orders.get(oids[i])
            if o is not None:
                os_, opx, osz = o
                take = min(sizes[i], osz)
                remove_level(os_, opx, take)
                if osz - take > 0:
                    orders[oids[i]] = (os_, opx, osz - take)
                else:
                    del orders[oids[i]]
        elif a == "M":
            o = orders.get(oids[i])
            if o is not None:
                remove_level(o[0], o[1], o[2])
            side = o[0] if o is not None else s
            if side in levels:
                orders[oids[i]] = (side, prices[i], sizes[i])
                add_level(side, prices[i], sizes[i])
        elif a == "R":
            orders.clear()
            levels["B"].clear()
            levels["A"].clear()
            best["B"] = best["A"] = np.nan
        # T, F, N: no book change (see module docstring)
        out[i, 0] = best["B"]
        out[i, 1] = levels["B"].get(best["B"], np.nan) if not np.isnan(best["B"]) else np.nan
        out[i, 2] = best["A"]
        out[i, 3] = levels["A"].get(best["A"], np.nan) if not np.isnan(best["A"]) else np.nan

    res = mbo.copy()
    for j, name in enumerate(["bid_px", "bid_sz", "ask_px", "ask_sz",
                              "bid_px_before", "ask_px_before"]):
        res[name] = out[:, j]
    return res


def book_timeline(book: pd.DataFrame) -> pd.DataFrame:
    """Top of book after each timestamp's last record, only where it changed.

    Columns: ``ts, bid_px, bid_sz, ask_px, ask_sz, mid, spread``. Look up the
    book at time x with ``searchsorted(timeline.ts, x, side="right") - 1``.
    """
    cols = ["bid_px", "bid_sz", "ask_px", "ask_sz"]
    last = book.groupby("ts", sort=False)[cols].last().reset_index()
    vals = last[cols].to_numpy()
    changed = np.ones(len(last), bool)
    changed[1:] = ~np.all((vals[1:] == vals[:-1]) | (np.isnan(vals[1:]) & np.isnan(vals[:-1])), axis=1)
    tl = last[changed].reset_index(drop=True)
    tl["mid"] = (tl["bid_px"] + tl["ask_px"]) / 2
    tl["spread"] = tl["ask_px"] - tl["bid_px"]
    return tl
