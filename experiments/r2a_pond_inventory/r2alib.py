"""Shared helpers for R2-A (and imported by R2-B): day loading, closing cross, NBBO, rival census,
Kaplan-Meier survival, costs.

Clock: ``t`` is seconds since the day's first regular-hours event (``t0_ns``), as in data/e1cache.
Absolute times are nanoseconds since the epoch (UTC).
"""
from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path("data/e1cache")
MBO = Path("data/mbo/XNAS.ITCH")
NBBO_DIR = Path("data/e2/nbbo")
TICK = 0.01
NY = "America/New_York"
DEV_NAMES = ["DJCO", "QVCGP", "DHIL", "OBT", "BFC", "PLPC", "UTF", "BHFAL"]

# ---------------------------------------------------------------- costs (README table)
COMMISSION = 0.0035       # $/share, IBKR Pro tiered
COMM_MIN = 0.35           # $ per order
CLEARING = 0.0002
REBATE = 0.0020           # adding liquidity on Nasdaq (unconfirmed)
TAKE_FEE = 0.0030
CLOSE_CROSS_FEE = 0.0016  # fallback values in the README; see report for the lookup
OPEN_CROSS_FEE = 0.0015
SEC_FEE = 0.0000206       # x sale value
CAT_FEE = 0.000003        # per share


def ns_at(date, hhmmss):
    return pd.Timestamp(f"{date} {hhmmss}", tz=NY).value


def dates(sym, root=CACHE):
    return sorted(p.stem for p in (root / sym).glob("*.pkl"))


def load(sym, date, root=CACHE):
    return pickle.loads((root / sym / f"{date}.pkl").read_bytes())


@lru_cache(maxsize=256)
def raw_mbo(sym, date, root=str(MBO)):
    d = pd.read_csv(Path(root) / sym / f"{date}.mbo.csv.zst")
    if d.price.dtype != float or d.price.abs().max() > 1e7:
        d["price"] = d.price / 1e9
    return d


def closing_cross(sym, date, root=str(MBO)):
    """(price, shares, ts_ns) of Nasdaq's closing cross, or (nan, 0, nan) if none.

    Rule: among trade messages (action T) with side N (no aggressor) and ts_event in
    [16:00:00, 16:00:30) ET, the largest print; its size plus any other side-N prints at the
    same timestamp and price is the cross volume."""
    d = raw_mbo(sym, date, root)
    lo, hi = ns_at(date, "16:00:00"), ns_at(date, "16:00:30")
    x = d[(d.action == "T") & (d.side == "N") & (d.ts_event >= lo) & (d.ts_event < hi)]
    if not len(x):
        return np.nan, 0, np.nan
    b = x.loc[x["size"].idxmax()]
    same = x[(x.ts_event == b.ts_event) & (np.abs(x.price - b.price) < 1e-9)]
    return float(b.price), int(same["size"].sum()), int(b.ts_event)


def opening_cross(sym, date, root=str(MBO)):
    d = raw_mbo(sym, date, root)
    lo, hi = ns_at(date, "09:30:00"), ns_at(date, "09:30:30")
    x = d[(d.action == "T") & (d.side == "N") & (d.ts_event >= lo) & (d.ts_event < hi)]
    if not len(x):
        return np.nan, 0, np.nan
    b = x.loc[x["size"].idxmax()]
    return float(b.price), int(b["size"]), int(b.ts_event)


@lru_cache(maxsize=16)
def _venue_tables(sym, nbbo_dir=str(NBBO_DIR)):
    out = []
    for p in sorted(Path(nbbo_dir).glob("*.mbp1.csv.zst")):
        d = pd.read_csv(p, usecols=["ts_recv", "symbol", "bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00"])
        d = d[d.symbol == sym].sort_values("ts_recv", kind="stable")
        if not len(d):
            continue
        b = d.bid_px_00.where(d.bid_sz_00 > 0).to_numpy(float)
        a = d.ask_px_00.where(d.ask_sz_00 > 0).to_numpy(float)
        out.append((p.name.split(".mbp1")[0], d.ts_recv.to_numpy(np.int64), b, a))
    return out


def asof(t, v, q, strict=False):
    i = np.searchsorted(t, q, side="left" if strict else "right") - 1
    return np.where(i >= 0, v[np.maximum(i, 0)], np.nan)


def nbbo_at(sym, day, q_ns, strict=False, nbbo_dir=str(NBBO_DIR), venues=None):
    """National best bid and offer at absolute times q_ns: Nasdaq (this day's timeline) and
    every other venue's top of book. Returns (bid, ask)."""
    tl = day["timeline"]
    tn = day["t0_ns"] + np.round(tl["t"].to_numpy(float) * 1e9).astype(np.int64)
    bids = [asof(tn, tl.bid_px.to_numpy(float), q_ns, strict)]
    asks = [asof(tn, tl.ask_px.to_numpy(float), q_ns, strict)]
    for name, vt, vb, va in _venue_tables(sym, nbbo_dir):
        if venues is not None and name not in venues:
            continue
        bids.append(asof(vt, vb, q_ns, strict))
        asks.append(asof(vt, va, q_ns, strict))
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bb, ba = np.nanmax(np.vstack(bids), 0), np.nanmin(np.vstack(asks), 0)
    bad = ~(ba > bb)
    bb, ba = np.where(bad, np.nan, bb), np.where(bad, np.nan, ba)
    return bb, ba


def nasdaq_at(day, t, strict=False):
    """Nasdaq (bid, ask, mid) at day-clock times t (as of; strict = before)."""
    tl = day["timeline"]
    tt = tl["t"].to_numpy(float)
    i = np.searchsorted(tt, np.asarray(t, float), side="left" if strict else "right") - 1
    ok = i >= 0
    ii = np.maximum(i, 0)
    b = np.where(ok, tl.bid_px.to_numpy(float)[ii], np.nan)
    a = np.where(ok, tl.ask_px.to_numpy(float)[ii], np.nan)
    return b, a, (b + a) / 2


def t_of(day, date, hhmmss):
    return (ns_at(date, hhmmss) - day["t0_ns"]) / 1e9


# ---------------------------------------------------------------- Kaplan-Meier
def kaplan_meier(durations, observed):
    """Survival curve: (times, S(t) just after each event time). Censored at durations where
    observed is False."""
    d = np.asarray(durations, float)
    e = np.asarray(observed, bool)
    o = np.argsort(d, kind="stable")
    d, e = d[o], e[o]
    n = len(d)
    times, surv = [], []
    s = 1.0
    i = 0
    while i < n:
        j = i
        while j < n and d[j] == d[i]:
            j += 1
        ev = e[i:j].sum()
        at_risk = n - i
        if ev:
            s *= 1.0 - ev / at_risk
            times.append(d[i])
            surv.append(s)
        i = j
    return np.array(times), np.array(surv)


def km_quantile(times, surv, p):
    """Smallest t with S(t) <= 1 - p (inf if never reached)."""
    k = np.flatnonzero(surv <= 1 - p)
    return float(times[k[0]]) if len(k) else np.inf


def km_sampler(times, surv, rng, factor=1):
    """Draw reaction times from the KM curve. ``factor`` k means hazard x k, i.e. S^k:
    the minimum of k independent draws. Mass above the last event is 'never' (inf)."""
    def draw():
        best = np.inf
        for _ in range(factor):
            u = rng.random()
            k = np.flatnonzero(surv <= u)
            x = float(times[k[0]]) if len(k) else np.inf
            best = min(best, x)
        return best
    return draw


# ---------------------------------------------------------------- rival census on raw MBO
def improving_orders(sym, date, root=str(MBO)):
    """Every add (or modify) by others that sets a new best price strictly inside the previous
    Nasdaq spread during 09:30:05-16:00 (the first seconds re-load the pre-open book). One row per improving order with its lifetime, fills and
    the time until another order betters it on the same side (censored when it is cancelled,
    fully filled, or at 16:00)."""
    d = raw_mbo(sym, date, root)
    lo, hi = ns_at(date, "09:30:00"), ns_at(date, "16:00:00")
    ts = d.ts_event.to_numpy(np.int64)
    act = d.action.to_numpy()
    side = d.side.to_numpy()
    px = d.price.to_numpy(float)
    sz = d["size"].to_numpy(np.int64)
    oid = d.order_id.to_numpy(np.int64)
    # order book by price level: dict price -> total size, per side; plus order table
    orders = {}            # oid -> [side, price, remaining]
    lvl = {"B": {}, "A": {}}

    def best(s):
        L = lvl[s]
        if not L:
            return np.nan
        return max(L) if s == "B" else min(L)

    def add_lvl(s, p, q):
        L = lvl[s]
        L[p] = L.get(p, 0) + q
        if L[p] <= 0:
            del L[p]

    imp = {}               # oid -> record
    live_imp = {"B": [], "A": []}
    for n in range(len(d)):
        a = act[n]
        if a == "R":
            orders.clear()
            lvl["B"].clear()
            lvl["A"].clear()
            continue
        t = ts[n]
        if a == "A" or a == "M":
            s = side[n]
            if s not in ("B", "A"):
                continue
            o = oid[n]
            if a == "M" and o in orders:
                os_, op, oq = orders.pop(o)
                add_lvl(os_, op, -oq)
                r = imp.get(o)
                if r is not None and r["end"] is None:
                    r["end"], r["end_reason"] = t, "modified"
                    if r["bettered"] is None:
                        r["censored_at"] = t
            p = round(px[n], 6)
            bb, ba = best("B"), best("A")
            in_session = lo + 5_000_000_000 <= t < hi      # skip the book reload at the opening cross
            improving = False
            if in_session and np.isfinite(bb) and np.isfinite(ba) and ba > bb:
                if s == "B" and bb < p < ba:
                    improving = True
                if s == "A" and bb < p < ba:
                    improving = True
            # does this add better a live improving order on the same side?
            if in_session:
                for r in live_imp[s]:
                    if r["end"] is None and r["bettered"] is None and r["oid"] != o:
                        if (s == "B" and p > r["price"] + 1e-9) or (s == "A" and p < r["price"] - 1e-9):
                            r["bettered"] = t
                live_imp[s] = [r for r in live_imp[s] if r["end"] is None and r["bettered"] is None]
            orders[o] = [s, p, int(sz[n])]
            add_lvl(s, p, int(sz[n]))
            if improving:
                r = {"oid": o, "side": s, "t_add": t, "price": p, "size": int(sz[n]), "prev_bid": bb,
                     "prev_ask": ba, "end": None, "end_reason": None, "filled": 0, "fills": [],
                     "bettered": None, "censored_at": None}
                imp[o] = r
                live_imp[s].append(r)
        elif a == "C":
            o = oid[n]
            if o in orders:
                os_, op, oq = orders[o]
                q = min(int(sz[n]), oq)
                add_lvl(os_, op, -q)
                orders[o][2] -= q
                if orders[o][2] <= 0:
                    del orders[o]
                    r = imp.get(o)
                    if r is not None and r["end"] is None:
                        r["end"] = t
                        r["end_reason"] = "filled" if r["filled"] >= r["size"] else "cancelled"
        elif a == "F":
            o = oid[n]
            r = imp.get(o)
            if r is not None:
                r["filled"] += int(sz[n])
                r["fills"].append((t, int(sz[n])))
    rows = []
    for r in imp.values():
        end = r["end"] if r["end"] is not None else hi
        if r["bettered"] is not None and r["bettered"] <= end:
            dur, obs = (r["bettered"] - r["t_add"]) / 1e9, True
        else:
            c = r["censored_at"] or end
            dur, obs = (min(c, hi) - r["t_add"]) / 1e9, False
        rows.append({"symbol": sym, "date": date, "side": 1 if r["side"] == "B" else -1, "t_add_ns": r["t_add"],
                     "price": r["price"], "size": r["size"], "prev_bid": r["prev_bid"], "prev_ask": r["prev_ask"],
                     "lifetime": (end - r["t_add"]) / 1e9, "end_reason": r["end_reason"] or "session_end",
                     "filled_shares": r["filled"], "fills": r["fills"], "penny_time": dur, "pennied": obs})
    return pd.DataFrame(rows)
