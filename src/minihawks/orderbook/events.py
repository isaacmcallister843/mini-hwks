"""Turn order book data into typed events that a Hawkes model can be fitted to.

* From MBO records: six signed event types (:class:`EventType`), with sizes to
  use as marks. See :func:`build_event_table`.
* From one-second BBO snapshots: six top-of-book states (``STATES``). See
  :func:`classify_states` and :func:`bbo1s_events`.
"""
from __future__ import annotations

from enum import IntEnum

import numpy as np
import pandas as pd

from ..base import BaseEstimator, TransformerMixin
from .loaders import QUOTE_COLS, load_bbo1s_day

__all__ = ["EventType", "EVENT_NAMES", "build_event_table", "MBOEventEncoder",
           "STATES", "IDLE", "classify_states", "bbo1s_events"]


class EventType(IntEnum):
    """Six signed MBO event types (Bacry, Jaisson and Muzy 2016 use eight; here
    limit orders placed inside the spread count as adds)."""
    MO_BUY = 0    # aggressive buy: trade with aggressor side B
    MO_SELL = 1   # aggressive sell: trade with aggressor side A
    LO_BID = 2    # limit buy added at or above the best bid
    LO_ASK = 3    # limit sell added at or below the best ask
    CX_BID = 4    # cancel at the best bid (not caused by a fill)
    CX_ASK = 5    # cancel at the best ask (not caused by a fill)


EVENT_NAMES = [e.name for e in EventType]

# BBO states: mid price up / down; ask size down / up; bid size down / up (mid unchanged).
STATES = ["MU", "MD", "ADNM", "AUNM", "BDNM", "BUNM"]
IDLE = -1                         # nothing at the top of the book changed


def build_event_table(book: pd.DataFrame, price_tol: float = 1e-9) -> pd.DataFrame:
    """Turn a reconstructed book (one row per MBO record) into signed events.

    Rules, each a design choice worth questioning on real data:

    * One aggressive order often sweeps several resting orders and produces
      several T records with the same timestamp. Those are merged into one
      market-order event whose mark is the total size. Otherwise a single
      large order would look like a self-exciting burst.
    * Adds count only at or better than the best price on their side, and
      cancels only at the best price.
    * Cancels of an order that was just filled are dropped (fill-induced).

    Returns columns ``ts, etype, size, price, bid_px_before, ask_px_before``
    (the top of book just before the event). For prices *after* events use
    :func:`minihawks.orderbook.book_timeline`, which waits for each event's last record.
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
    if is_mo.any():
        g = grp[is_mo].astype("int64")
        agg = ev[is_mo].groupby(g, sort=False).agg(
            ts=("ts", "first"), etype=("etype", "first"), size=("size", "sum"),
            price=("price", "last"),  # worst price reached by the sweep
            bid_px_before=("bid_px_before", "first"), ask_px_before=("ask_px_before", "first"))
        ev = pd.concat([ev[~is_mo], agg.reset_index(drop=True)], ignore_index=True)
        ev = ev.sort_values("ts", kind="stable")
    return ev.reset_index(drop=True)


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


def classify_states(bid_px, ask_px, bid_sz, ask_sz):
    """State labels for consecutive quote snapshots.

    Row ``i`` is compared with row ``i - 1``; row 0 is IDLE. Returns ints 0..5
    (index into ``STATES``) or -1. If the mid is unchanged and both sizes
    changed, the ask's change gives the label.
    """
    bid_px, ask_px = np.asarray(bid_px, float), np.asarray(ask_px, float)
    bid_sz, ask_sz = np.asarray(bid_sz, float), np.asarray(ask_sz, float)
    mid = (bid_px + ask_px) / 2
    out = np.full(len(mid), IDLE, dtype=np.int64)
    if len(mid) < 2:
        return out
    dm, da, db = np.diff(mid), np.diff(ask_sz), np.diff(bid_sz)
    # np.select takes the first matching condition: this is the priority order.
    out[1:] = np.select([dm > 0, dm < 0, da < 0, da > 0, db < 0, db > 0],
                        [0, 1, 2, 3, 4, 5], default=IDLE)
    return out


def bbo1s_events(day, start="09:30", end="16:00", tz="America/New_York") -> pd.DataFrame:
    """Events of one BBO-1s day: one row per second in which the top of book changed.

    ``day`` is a path or a frame from :func:`load_bbo1s_day`. Returns columns
    ``ts_recv, state (name), state_id (0..5), mid, time_s`` where ``time_s`` is
    seconds since the first event.
    """
    df = load_bbo1s_day(day, tz) if not isinstance(day, pd.DataFrame) else day.copy()
    df = df.dropna(subset=QUOTE_COLS)
    if df["ts_recv"].dt.tz is None:
        df["ts_recv"] = df["ts_recv"].dt.tz_localize("UTC").dt.tz_convert(tz)
    df = df.set_index("ts_recv").between_time(start, end, inclusive="left").reset_index()
    sid = classify_states(*(df[c].to_numpy() for c in QUOTE_COLS))
    out = pd.DataFrame({"ts_recv": df["ts_recv"], "state_id": sid,
                        "mid": (df["bid_px_00"] + df["ask_px_00"]).to_numpy() / 2})
    out = out[out["state_id"] != IDLE].reset_index(drop=True)
    out.insert(1, "state", np.array(STATES)[out["state_id"]])
    out["time_s"] = (out["ts_recv"] - out["ts_recv"].min()).dt.total_seconds()
    return out
