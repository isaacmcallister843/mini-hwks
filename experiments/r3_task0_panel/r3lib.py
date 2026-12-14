"""Shared helpers for R3-A and R3-B: panel loading, auction cost model, day-level statistics, retail book.

Cost model (round 3 README, IBKR Pro tiered): per order commission min(max($0.35, 0.0035 n), 1% of value),
clearing 0.0002 n, auction fee per share (closing cross 0.16 c, opening cross 0.15 c), SEC fee on the sale
value, FINRA CAT 0.000003 n per order. No spread inside an auction.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

D = Path("data/r3/panel")
COMM, COMM_MIN, CLEAR, CAT, SEC = 0.0035, 0.35, 0.0002, 0.000003, 0.0000206
FEE = {"close": 0.0016, "open": 0.0015}


def load(half="dev"):
    x = pd.read_parquet(D / f"panel_{half}.parquet")
    x["date"] = x.date.astype(str)
    return x


def costs(p_in, p_out, entry, exit_, V=2500.0, fee_mult=1.0):
    """Cost components in bp of the position value n * p_in. entry/exit_ = 'open' or 'close' auction."""
    p_in, p_out = np.asarray(p_in, float), np.asarray(p_out, float)
    n = np.floor(V / p_in)
    val_in, val_out = n * p_in, n * p_out
    com = np.minimum(np.maximum(COMM_MIN, COMM * n), 0.01 * val_in) + np.minimum(np.maximum(COMM_MIN, COMM * n), 0.01 * val_out)
    clr = 2 * CLEAR * n
    fee = fee_mult * (FEE[entry] + FEE[exit_]) * n
    reg = SEC * val_out + 2 * CAT * n
    with np.errstate(divide="ignore", invalid="ignore"):
        k = 1e4 / val_in
        return pd.DataFrame({"commission": com * k, "clearing": clr * k, "auction_fee": fee * k, "regulatory": reg * k,
                             "shares": n})


def day_stats(tr, col):
    """Day is the unit: mean of each day's trades, then mean, t (iid over days), etc."""
    dm = tr.groupby("date")[col].mean()
    n = len(dm)
    if n < 3:
        return {"days": n, "trades": int(len(tr)), "mean": float(tr[col].mean()) if len(tr) else np.nan,
                "t": np.nan}
    se = dm.std(ddof=1) / np.sqrt(n)
    return {"days": n, "trades": int(len(tr)), "trades_per_day": len(tr) / n, "mean_trade": float(tr[col].mean()),
            "mean": float(dm.mean()), "t": float(dm.mean() / se) if se > 0 else np.nan, "se": float(se),
            "median_trade": float(tr[col].median()), "share_pos_days": float((dm > 0).mean()),
            "worst_day": float(dm.min()), "worst_trade": float(tr[col].min())}


def newey_west_t(series, lag):
    x = np.asarray(series, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < lag + 5:
        return np.nan, np.nan, np.nan
    m = x.mean()
    e = x - m
    s = e @ e / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        s += 2 * w * (e[k:] @ e[:-k]) / n
    se = np.sqrt(s / n)
    return float(m), (float(m / se) if se > 0 else np.nan), float(se)


def retail_book(tr, rank_col, ascending, slots=2, hold=0, cap=5000.0, sleeves=False):
    """Retail book. tr: one row per candidate trade with date (entry), exit_date, rank_col, net_bp, plain_net_bp.
    Fills free slots each entry day in rank order. hold=0 or overnight: slot frees the next entry day.
    sleeves=True (R3-A cash account): two $2,500 sleeves alternate nights, so one position a night.
    Returns trades taken with dollar P&L, and a daily equity series."""
    tr = tr.sort_values(["date", rank_col], ascending=[True, ascending])
    days = sorted(tr.date.unique())
    taken, busy_until = [], []      # list of exit dates of open positions
    for d in days:
        busy_until = [e for e in busy_until if e >= d] if hold > 0 else []
        free = (1 if sleeves else slots) - len(busy_until)
        if free <= 0:
            continue
        c = tr[tr.date == d].head(free)
        for r in c.itertuples():
            taken.append(r)
            if hold > 0:
                busy_until.append(r.exit_date)
    t = pd.DataFrame(taken)
    if not len(t):
        return t
    pos = cap / slots
    t["pnl_net"] = pos * (np.exp(t.plain_net_bp / 1e4) - 1) if "plain_net_bp" in t else np.nan
    t["pnl_excess"] = pos * t.net_bp / 1e4
    return t


def weekly(t, col, date_col="exit_date"):
    w = t.groupby(pd.to_datetime(t[date_col]).dt.to_period("W"))[col].sum()
    return {"weeks": int(len(w)), "share_pos_weeks": float((w > 0).mean()) if len(w) else np.nan,
            "worst_week": float(w.min()) if len(w) else np.nan, "total": float(w.sum())}
