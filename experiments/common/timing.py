"""Shared harness for once-a-day rules (round 5). Lifted from R4-B's analysis.py (ols_nw, max_dd, spells, stats,
placebo, cost_per_switch) and generalised.

A rule is a series ``pos[t]`` in [0, 1]: the fraction of the sleeve held in the instrument over day t+1, decided at
the close of day t. With ``ret[t]`` the instrument's return on day t (close t-1 to close t),

    R[t+1] = pos[t] * ret[t+1] - k * |pos[t] - pos[t-1]|

so the cost of a change made at the close of day t is booked on day t+1, together with the first day's return.
All inputs are pandas Series on one DatetimeIndex.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEC_FEE = 27.80e-6        # SEC section 31 fee, $27.80 per million of sale proceeds (rate from 2025-05-14)


# ----------------------------------------------------------------------------- statistics
def ols_nw(y, X, lag=10):
    """OLS with an intercept and Newey-West (Bartlett) standard errors. X: (n,) or (n,k). Returns (b, se)."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    m = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[m], X[m]
    X = np.column_stack([np.ones(len(y)), X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    n = len(y)
    Xe = X * e[:, None]
    S = Xe.T @ Xe / n
    for L in range(1, lag + 1):
        G = Xe[L:].T @ Xe[:-L] / n
        S += (1 - L / (lag + 1)) * (G + G.T)
    Q = np.linalg.inv(X.T @ X / n)
    V = Q @ S @ Q / n
    return b, np.sqrt(np.diag(V))


def ols_hc(y, X):
    """OLS with an intercept and White (HC0) standard errors."""
    return ols_nw(y, X, lag=0)


def nw_mean(x, lag=10):
    """Mean of a series with its Newey-West t."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < lag + 5:
        return np.nan, np.nan
    return _nw_mean(x, lag)


def _nw_mean(x, lag):
    n = len(x)
    m = x.mean()
    e = x - m
    s = e @ e / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    se = np.sqrt(s / n)
    return float(m), float(m / se) if se > 0 else np.nan


def max_dd(R):
    eq = (1 + R).cumprod()
    dd = eq / eq.cummax() - 1
    return float(dd.min()), dd


def spells(pos):
    """Lengths (days held) of consecutive runs with pos > 0, and their start positions."""
    out, starts, s = [], [], 0
    for i, x in enumerate(np.asarray(pos)):
        if x > 0:
            if s == 0:
                starts.append(i)
            s += 1
        elif s:
            out.append(s)
            s = 0
    if s:
        out.append(s)
    return out, starts


# ----------------------------------------------------------------------------- costs
def research_cost(index, bp=2.0):
    """Flat cost per unit of position changed (one side)."""
    return pd.Series(bp * 1e-4, index=index), pd.Series(bp * 1e-4, index=index)


def retail_cost(price, V=2500.0, auction_bp=1.0):
    """Per-side cost as a fraction of the sleeve: IBKR tiered-style commission min(max(0.35, 0.0035 n), 0.01 V),
    clearing 0.0002 n, plus ``auction_bp`` for the closing auction; the SEC fee is added on sales.
    Returns (buy cost, sell cost) Series."""
    n = np.floor(V / price)
    com = np.minimum(np.maximum(0.35, 0.0035 * n), 0.01 * V)
    k = (com + 0.0002 * n) / V + auction_bp * 1e-4
    return k, k + SEC_FEE * (n * price) / V


# ----------------------------------------------------------------------------- the run
def run(pos, ret, costs=None, mult=1.0, rf=None, idle=None):
    """Daily P&L of a rule. ``costs`` = (buy, sell) per-side cost Series (or None for no costs); ``idle`` = a return
    series earned on the uninvested fraction (information only, e.g. a bill ETF). Returns a DataFrame with columns
    w (position over the day), r (instrument return), gross, cost, R (net), rf."""
    idx = ret.index
    pos = pos.reindex(idx).fillna(0.0).astype(float)
    w = pos.shift(1).fillna(0.0)                   # held over day t, decided at close t-1
    dpos = pos.diff().fillna(pos.iloc[0])          # change at close t
    if costs is None:
        c_at_close = pd.Series(0.0, index=idx)
    else:
        kb, ks = (x.reindex(idx).ffill().bfill() if isinstance(x, pd.Series) else pd.Series(x, index=idx) for x in costs)
        c_at_close = mult * (kb * dpos.clip(lower=0) + ks * (-dpos).clip(lower=0))
    cost = c_at_close.shift(1).fillna(0.0)         # booked on the next day
    r = ret.fillna(0.0)
    gross = w * r
    R = gross - cost
    if idle is not None:
        R = R + (1 - w) * idle.reindex(idx).fillna(0.0)
    out = pd.DataFrame({"w": w, "r": r, "gross": gross, "cost": cost, "R": R})
    out["rf"] = rf.reindex(idx).fillna(0.0) if rf is not None else 0.0
    return out


def round_trips(df):
    """Per spell (consecutive days with w > 0): days held and the gross return (compounded) of the instrument."""
    L, st = spells(df.w.values)
    g = []
    r = df.r.values
    for s, n in zip(st, L):
        g.append(float(np.prod(1 + r[s:s + n]) - 1))
    return np.array(L), np.array(g), [df.index[s] for s in st]


def stats(df, bench=None, lag=10):
    """README statistics for a run. ``bench``: the benchmark's daily return (default: the instrument itself)."""
    R, w, r, rf = df.R, df.w, df.r, df.rf
    n = len(R)
    yrs = n / 252
    ex = R - rf
    eq = (1 + R).cumprod()
    bench = r if bench is None else bench.reindex(R.index)
    b, se = ols_nw(ex.values, (bench - rf).values, lag)
    mdd, _ = max_dd(R)
    m = pd.Series(R.values, index=pd.to_datetime(R.index))
    mon = (1 + m).groupby(m.index.to_period("M")).prod() - 1
    on = w > 0
    L, g, _ = round_trips(df)
    out = {"days": int(n), "years": float(yrs), "ann_return": float(eq.iloc[-1] ** (1 / yrs) - 1) if eq.iloc[-1] > 0 else -1.0,
           "ann_mean": float(R.mean() * 252), "ann_sd": float(R.std() * np.sqrt(252)),
           "sharpe": float(ex.mean() / ex.std() * np.sqrt(252)) if ex.std() > 0 else np.nan,
           "max_dd": mdd, "worst_day": float(R.min()), "worst_day_date": str(pd.Timestamp(R.idxmin()).date()),
           "worst_month": float(mon.min()), "worst_month_id": str(mon.idxmin()),
           "share_invested": float(on.mean()), "round_trips": int(len(L)), "round_trips_per_year": float(len(L) / yrs),
           "median_days_held": float(np.median(L)) if len(L) else 0.0,
           "mean_gross_per_rt_bp": float(g.mean() * 1e4) if len(g) else np.nan,
           "net_mean_per_invested_day_bp": float((R[on].sum()) / max(on.sum(), 1) * 1e4),
           "alpha_ann": float(b[0] * 252), "alpha_t": float(b[0] / se[0]), "beta": float(b[1]),
           "total_net": float(eq.iloc[-1] - 1), "total_cost": float(df.cost.sum()), "growth_of_1": float(eq.iloc[-1])}
    if 0 < on.mean() < 1:
        bb, ss = ols_nw(r.values, w.values, lag)
        out.update(on_minus_off_bp=float(bb[1] * 1e4), on_minus_off_t=float(bb[1] / ss[1]),
                   mean_on_bp=float(r[on].mean() * 1e4), mean_off_bp=float(r[~on].mean() * 1e4))
    return out


def placebo(pos, ret, statfn, start=21, step=5, n=200, **runkw):
    """Circular shifts of ``pos`` by start, start+step, ... trading days (n shifts); returns the statistic of each."""
    p = pos.reindex(ret.index).fillna(0.0)
    vals = []
    for s in range(start, start + step * n, step):
        q = pd.Series(np.roll(p.values, s % len(p)), index=p.index)
        vals.append(statfn(run(q, ret, **runkw)))
    return np.array(vals)


def blocks(df, edges, bench=None):
    """stats() by sub-period. ``edges``: list of (label, start, end)."""
    out = {}
    for lab, a, b in edges:
        sub = df.loc[a:b]
        if len(sub) > 30:
            out[lab] = stats(sub, None if bench is None else bench.loc[a:b])
    return out


def components(df):
    """Gross on invested days, the instrument's ordinary return on those days (invested days x full-period mean daily
    return), the timing part (the remainder) and costs; simple sums of daily returns."""
    on = df.w > 0
    gross = float((df.w * df.r).sum())
    ordinary = float(df.w.sum() * df.r.mean())
    return {"gross": gross, "ordinary": ordinary, "timing": gross - ordinary, "costs": -float(df.cost.sum()),
            "net": float(df.R.sum()), "invested_days": int(on.sum())}


def next_day_after_exit(df):
    """Entries on the trading day right after an exit (cash one day from settled)."""
    w = df.w.values
    n = 0
    for i in range(2, len(w)):
        if w[i] > 0 and w[i - 1] == 0 and w[i - 2] > 0:
            n += 1
    return n
