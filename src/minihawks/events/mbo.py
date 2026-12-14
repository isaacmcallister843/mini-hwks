"""Turn a reconstructed MBO book into signed, sized events (6 types)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import BaseEstimator, TransformerMixin
from .types import EventType

__all__ = ["build_event_table", "MBOEventEncoder"]


def build_event_table(book: pd.DataFrame, price_tol: float = 1e-9, return_prints: bool = False):
    """Turn a reconstructed book (one row per MBO record) into signed events.

    Rules, each a design choice worth questioning on real data:

    * One aggressive order often sweeps several resting orders and produces
      several T records with the same timestamp. Those are merged into one
      market-order event whose mark is the total size. Otherwise a single
      large order would look like a self-exciting burst.
    * Adds count only at or better than the best price on their side, and
      cancels only at the best price. Deeper activity is mostly noise for a
      seconds-scale toxicity signal.
    * Cancels of an order that was just filled are dropped (fill-induced).

    Returns columns ``ts, etype, size, price, bid_px_before, ask_px_before``
    (the top of book just before the event). For prices *after* events use
    :func:`minihawks.book.book_timeline`, which waits for each event's last record.

    ``return_prints=True`` also returns a frame ``event_idx, price, size`` with
    every individual print of each market-order event (a sweep's prints at
    each level it reached), so a quote behind the touch can be checked.
    """
    a = book["action"].to_numpy()
    s = book["side"].to_numpy()
    px = book["price"].to_numpy()
    bb = book["bid_px_before"].to_numpy()
    ba = book["ask_px_before"].to_numpy()

    etype = np.full(len(book), -1, dtype=np.int64)
    etype[(a == "T") & (s == "B")] = EventType.MO_BUY
    etype[(a == "T") & (s == "A")] = EventType.MO_SELL
    with np.errstate(invalid="ignore"):
        etype[(a == "A") & (s == "B") & ((px >= bb - price_tol) | np.isnan(bb))] = EventType.LO_BID
        etype[(a == "A") & (s == "A") & ((px <= ba + price_tol) | np.isnan(ba))] = EventType.LO_ASK
        cx_b = (a == "C") & (s == "B") & (np.abs(px - bb) <= price_tol)
        cx_a = (a == "C") & (s == "A") & (np.abs(px - ba) <= price_tol)

    # Fill-induced cancels: C on an order id seen in an F record earlier at the same ts.
    filled = set()
    fill_induced = np.zeros(len(book), dtype=bool)
    ts = book["ts"].to_numpy()
    oid = book["order_id"].to_numpy()
    last_ts = None
    for i in np.flatnonzero((a == "F") | (a == "C")):
        if ts[i] != last_ts:
            filled.clear()
            last_ts = ts[i]
        if a[i] == "F":
            filled.add(oid[i])
        elif oid[i] in filled:
            fill_induced[i] = True
    etype[cx_b & ~fill_induced] = EventType.CX_BID
    etype[cx_a & ~fill_induced] = EventType.CX_ASK

    ev = book.loc[etype >= 0, ["ts", "price", "size", "bid_px_before", "ask_px_before"]].copy()
    ev.insert(1, "etype", etype[etype >= 0])

    # Merge same-timestamp trade prints of the same aggressor into one event.
    is_mo = ev["etype"].isin([EventType.MO_BUY, EventType.MO_SELL])
    key = (ev["ts"].astype(str) + "_" + ev["etype"].astype(str)).where(is_mo, None)
    grp = (key != key.shift()).cumsum().where(is_mo, None)
    prints = pd.DataFrame(columns=["event_idx", "price", "size"])
    if is_mo.any():
        g = grp[is_mo].astype("int64")
        agg = ev[is_mo].groupby(g, sort=False).agg(
            ts=("ts", "first"), etype=("etype", "first"), size=("size", "sum"),
            price=("price", "last"),  # worst price reached by the sweep
            bid_px_before=("bid_px_before", "first"), ask_px_before=("ask_px_before", "first"))
        agg["_grp"] = agg.index.to_numpy()
        pr = pd.DataFrame({"_grp": g.to_numpy(), "price": ev.loc[is_mo, "price"].to_numpy(),
                           "size": ev.loc[is_mo, "size"].to_numpy()})
        ev = pd.concat([ev[~is_mo].assign(_grp=-1), agg.reset_index(drop=True)], ignore_index=True)
        ev = ev.sort_values("ts", kind="stable").reset_index(drop=True)
        gmap = pd.Series(ev.index[ev["_grp"] >= 0], index=ev.loc[ev["_grp"] >= 0, "_grp"].to_numpy())
        prints = pd.DataFrame({"event_idx": gmap.loc[pr["_grp"]].to_numpy(),
                               "price": pr["price"].to_numpy(), "size": pr["size"].to_numpy()})
        ev = ev.drop(columns="_grp")
    ev = ev.reset_index(drop=True)
    return (ev, prints) if return_prints else ev


class MBOEventEncoder(BaseEstimator, TransformerMixin):
    """Transformer wrapper of :func:`build_event_table` (stateless; ``fit`` is a no-op).

    Swap in a different encoder (for example one with more event types) as
    long as it returns the same columns: ``ts, etype, size, price,
    bid_px_before, ask_px_before``.
    """

    def __init__(self, price_tol: float = 1e-9):
        self.price_tol = price_tol

    def fit(self, book, y=None):
        self.n_types_ = len(EventType)
        return self

    def transform(self, book):
        return build_event_table(book, self.price_tol)
