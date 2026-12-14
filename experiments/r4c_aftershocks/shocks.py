"""R4-C data: the 8-slot price grid, slot excess returns, shocks, the clock, monthly peer lists.

    .venv-arm\\Scripts\\python experiments/r4c_aftershocks/shocks.py

Inputs: data/r4/hourly/dev/*.csv.zst (XNAS.ITCH ohlcv-1h, bars starting 09:00..14:00 ET), data/r3/panel/panel_all.parquet
(official O and C; only the backward and development blocks are read; the backward block only for peer
correlations, as R4-A's PREREG is committed). Writes data/r4/c/slots.npz and results/shock_rates.json.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.style import setup_logging  # noqa: E402

OUT = Path("data/r4/c")
RES = HERE / "results"
NY = "America/New_York"
SLOT_LEN = np.array([0.30, 0.054] + [0.108] * 6)          # clock length of slots 0..7 (sums to 1.002 ~ 1 day)
SLOT_LEN = SLOT_LEN / SLOT_LEN.sum()                      # exactly one unit per trading day
SLOT_END = np.cumsum(SLOT_LEN)                             # end of slot k within the day
NS = 8


def load_hourly(half):
    rows = []
    for p in sorted(glob.glob(f"data/r4/hourly/{half}/*.csv.zst")):
        b = pd.read_csv(p, usecols=["ts_event", "symbol", "close"])
        b["date"] = Path(p).name[:10]
        b["h"] = pd.to_datetime(b.ts_event, utc=True).dt.tz_convert(NY).dt.hour
        rows.append(b[["date", "symbol", "h", "close"]])
    return pd.concat(rows)


def build(half="dev", blocks=("dev",)):
    log = setup_logging(RES / "shocks.log", "r4c")
    pan = pd.read_parquet("data/r3/panel/panel_all.parquet")
    pan["date"] = pan.date.astype(str)
    hist = pan[pan.block.isin(["back"] + list(blocks))]          # daily rows for peer correlations
    x = pan[pan.block.isin(blocks)]
    days = sorted(x.date.unique())
    names = sorted(x.symbol.unique())
    D, N = len(days), len(names)
    di = {d: i for i, d in enumerate(days)}
    ni = {s: i for i, s in enumerate(names)}
    P = np.full((D, N, NS), np.nan)                          # grid p0..p7 (p0 = O, p1..p6 hourly, p7 = C)
    O = np.full((D, N), np.nan)
    C = np.full((D, N), np.nan)
    Cp = np.full((D, N), np.nan)
    brk = np.ones((D, N), bool)
    r, c = x.date.map(di).values, x.symbol.map(ni).values
    O[r, c], C[r, c], Cp[r, c], brk[r, c] = x.O.values, x.C.values, x.C_prev.values, x.brk.astype(bool).values
    h = load_hourly(half)
    h = h[h.date.isin(di) & h.symbol.isin(ni)]
    H = np.full((D, N, 6), np.nan)
    H[h.date.map(di).values, h.symbol.map(ni).values, h.h.values - 9] = h.close.values
    grid = np.concatenate([O[:, :, None], H, C[:, :, None]], axis=2)       # (D, N, 8): p0..p6, p7 = C
    missing_bars = int(np.isnan(H).sum())
    for k in range(1, 7):                                    # missing bar: carry the previous grid price
        m = np.isnan(grid[:, :, k])
        grid[:, :, k][m] = grid[:, :, k - 1][m]
    lr = np.full((D, N, NS), np.nan)
    lr[:, :, 0] = np.log(O / Cp)
    for k in range(1, 8):
        lr[:, :, k] = np.log(grid[:, :, k] / grid[:, :, k - 1])
    bad = brk.copy()
    bad_next = np.vstack([np.zeros((1, N), bool), brk[:-1]])   # the overnight slot after a break day
    lr[bad] = np.nan
    lr[:, :, 0][bad_next] = np.nan
    valid = np.isfinite(lr)
    mkt = np.nanmean(lr, axis=1, keepdims=True)              # equal-weight mean over valid names, per slot
    e = lr - mkt
    # sigma: sd of e over the previous 20 valid days, same slot (at least 15)
    sig = np.full_like(e, np.nan)
    for i in range(N):
        for k in range(NS):
            s = pd.Series(e[:, i, k])
            v = s.dropna()
            sd = v.rolling(20, min_periods=15).std().shift(1)
            sig[:, i, k] = sd.reindex(s.index).values
            # a missing day keeps NaN: only days with a value are scored
    z = e / sig
    shock = np.where(np.abs(z) >= 3, np.sign(z), 0).astype(np.int8)
    shock[~np.isfinite(z)] = 0
    # peers: per month, the 10 names most correlated (daily close-to-close excess, previous 120 trading days, >= 90 common)
    hist = hist.copy()
    hist["e"] = (hist.eN + hist.eD).where(~hist.brk)
    W = hist.pivot(index="date", columns="symbol", values="e").reindex(columns=names)
    alld = list(W.index)
    months = sorted({d[:7] for d in days})
    peers = {}
    for m in months:
        first = next(d for d in days if d.startswith(m))
        j = alld.index(first)
        win = W.iloc[max(0, j - 120):j]
        cnt = win.notna().astype(float).T @ win.notna().astype(float)
        cor = win.corr(min_periods=90).values.copy()
        cor[cnt.values < 90] = np.nan
        np.fill_diagonal(cor, np.nan)
        pm = np.full((N, 10), -1, int)
        for i in range(N):
            row = cor[i]
            ok = np.flatnonzero(np.isfinite(row))
            if len(ok) >= 10:
                pm[i] = ok[np.argsort(-row[ok])[:10]]
        peers[m] = pm
    month_of_day = np.array([months.index(d[:7]) for d in days])
    peer_arr = np.stack([peers[m] for m in months])           # (M, N, 10)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"slots_{half}.npz", e=e, z=z, shock=shock, valid=valid, lr=lr, days=np.array(days),
                        names=np.array(names), peers=peer_arr, month_of_day=month_of_day, months=np.array(months),
                        slot_len=SLOT_LEN, slot_end=SLOT_END, rank=x.groupby("symbol")["rank"].first().reindex(names).values)
    # report: shock rates by slot and month, peers of ten names
    sv = np.isfinite(z)
    rate_slot = {int(k): float((shock[:, :, k] != 0).sum() / sv[:, :, k].sum()) for k in range(NS)}
    rate_month = {m: float((shock[month_of_day == i] != 0).sum() / sv[month_of_day == i].sum()) for i, m in enumerate(months)}
    sample = {}
    for s in ("NVDA", "AAPL", "MSFT", "AMD", "TSLA", "COIN", "MU", "PEP", "AMZN", "UAL"):
        if s in ni:
            sample[s] = [names[j] for j in peers[months[len(months) // 2]][ni[s]] if j >= 0]
    out = {"half": half, "days": D, "names": N, "missing_hourly_bars": missing_bars, "share_bars_missing": missing_bars / H.size,
           "scored_slots": int(sv.sum()), "shocks": int((shock != 0).sum()), "up": int((shock > 0).sum()), "down": int((shock < 0).sum()),
           "rate_overall": float((shock != 0).sum() / sv.sum()), "rate_by_slot": rate_slot, "rate_by_month": rate_month,
           "first_scored_day_by_slot": {int(k): days[int(np.argmax(sv[:, :, k].any(axis=1)))] for k in range(NS)},
           "peers_sample_month": months[len(months) // 2], "peers_sample": sample,
           "overnight_var_share": float(np.nanvar(lr[:, :, 0]) / (np.nanvar(lr[:, :, 0]) + np.nanvar(np.nansum(lr[:, :, 1:], axis=2)))),
           "names_without_peers_by_month": {m: int((peers[m][:, 0] < 0).sum()) for m in months}}
    (RES / f"shock_rates_{half}.json").write_text(json.dumps(out, indent=1))
    log.info("%s", json.dumps(out)[:1500])


if __name__ == "__main__":
    build()
