"""R2-C data: universe, symbology and cost-checked Nasdaq auction downloads.

    .venv-x64\\Scripts\\python experiments/r2c_close_auction/get_data.py universe
    .venv-x64\\Scripts\\python experiments/r2c_close_auction/get_data.py pilot
    .venv-x64\\Scripts\\python experiments/r2c_close_auction/get_data.py quote --window dev
    .venv-x64\\Scripts\\python experiments/r2c_close_auction/get_data.py fetch --window dev

Per trading day d of a window (and the next trading day's open), XNAS.ITCH:
  imbalance 15:49:50-16:00:10 ET, trades 15:59:50-16:00:30 ET, bbo-1m 15:45-16:01 ET,
  trades 09:29:50-09:30:40 ET (next day), bbo-1m 09:30-09:51 ET (next day),
  ohlcv-1d for the window plus 25 trading days before.
One request per (day, schema) for all symbols. Every request goes through common/dbget.py
(free cost quote first, cap enforced, spend ledger). Progress: results/get_data.log.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import dbget  # noqa: E402

RES = HERE / "results"
OUT = Path("data/r2c")
LOG = RES / "get_data.log"
CAP_TOTAL = 2.50
WIN_CAP = 2.00   # spec 1.25; Isaac approved the $1.87 floor quote (2026-12-14)
WINDOWS = {"dev": "2026-06-01", "test": "2026-09-08"}
NDAYS = 30
EXP = "R2-C"
FULL_WINDOWS = False   # True = the spec's windows; False = only the slices the analysis uses (see REPORT)


def say(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as fh:
        fh.write(line + "\n")


def trading_days():
    b = pd.read_csv("data/e3/spy_ohlcv1m.csv.gz", usecols=["ts_event"])
    ts = pd.to_datetime(b.ts_event, utc=True).dt.tz_convert("America/New_York")
    rth = ts[(ts.dt.hour * 60 + ts.dt.minute >= 570) & (ts.dt.hour < 16)]
    return sorted(set(rth.dt.strftime("%Y-%m-%d")))


def window_days(name, n=NDAYS):
    days = trading_days()
    i = next(k for k, d in enumerate(days) if d >= WINDOWS[name])
    sel = days[i:i + n]
    nxt = days[i + n] if i + n < len(days) else None
    return sel, nxt, days


def build_universe(seed=20261213):
    p = pd.read_csv(HERE.parent / "e2_pond/results/prefilter.csv")
    p["sp_bp"] = p.med_spread_ticks * 0.01 / p.px * 1e4
    nl = pd.read_csv("data/e2/nasdaqlisted.txt", sep="|")
    bad = set(nl[(nl.ETF == "Y") | (nl["Test Issue"] == "Y")].Symbol)
    base = (p.listing == "Nasdaq") & (p.category == "common") & (p.etf != True) & (~p.symbol.isin(bad))  # noqa: E712
    u = p[base & (p.px >= 20) & p.sp_bp.between(8, 60) & p.dv.between(1e6, 50e6)].copy()
    u["stratum"] = pd.qcut(u.dv, 3, labels=["low", "mid", "high"]).astype(str)
    rng = np.random.default_rng(seed)
    pick = []
    for s, g in u.groupby("stratum"):
        pick.append(g.iloc[rng.permutation(len(g))[:50]])
    sample = pd.concat(pick)
    ctrl = p[base & (p.sp_bp < 3)].sort_values("dv", ascending=False).head(20).assign(stratum="control")
    out = pd.concat([sample, ctrl])[["symbol", "stratum", "px", "dv", "sp_bp", "name"]]
    return out, len(u)


def resolve(symbols, start, end):
    r = dbget.client().symbology.resolve(dataset="XNAS.ITCH", symbols=list(symbols), stype_in="raw_symbol",
                                         stype_out="instrument_id", start_date=start, end_date=end)
    return sorted(r.get("result", {}).keys()), sorted(r.get("not_found", []))


def et(d, hhmmss):
    return pd.Timestamp(f"{d} {hhmmss}", tz="America/New_York").tz_convert("UTC").isoformat()


def requests_for(days, nxt, all_days, symbols):
    reqs = []
    for k, d in enumerate(days):
        nd = days[k + 1] if k + 1 < len(days) else nxt
        if FULL_WINDOWS:
            reqs.append((OUT / "imbalance" / f"{d}.dbn.zst",
                         dict(schema="imbalance", start=et(d, "15:49:50"), end=et(d, "16:00:10"))))
        else:   # one request from just before the first decision time to the cross (billing is per symbol-day)
            reqs.append((OUT / "imbalance" / f"{d}.dbn.zst",
                         dict(schema="imbalance", start=et(d, "15:54:00"), end=et(d, "16:00:01"))))
        reqs.append((OUT / "close_trades" / f"{d}.dbn.zst",
                     dict(schema="trades", start=et(d, "15:59:50" if FULL_WINDOWS else "16:00:00"),
                          end=et(d, "16:00:30" if FULL_WINDOWS else "16:00:05"))))
        reqs.append((OUT / "close_bbo" / f"{d}.dbn.zst",
                     dict(schema="bbo-1m", start=et(d, "15:45:00"), end=et(d, "16:01:00"))))
        if nd is not None:
            reqs.append((OUT / "open_trades" / f"{nd}.dbn.zst",
                         dict(schema="trades", start=et(nd, "09:29:50" if FULL_WINDOWS else "09:30:00"),
                              end=et(nd, "09:30:40" if FULL_WINDOWS else "09:30:10"))))
            reqs.append((OUT / "open_bbo" / f"{nd}.dbn.zst",
                         dict(schema="bbo-1m", start=et(nd, "09:30:00"), end=et(nd, "09:51:00"))))
    i0 = all_days.index(days[0])
    first = all_days[max(0, i0 - 26)]
    last = nxt or days[-1]
    end = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    reqs.append((OUT / "ohlcv1d" / f"{days[0]}_{last}.dbn.zst",
                 dict(schema="ohlcv-1d", start=first, end=end)))
    for _, r in reqs:
        r.update(dataset="XNAS.ITCH", symbols=list(symbols), stype_in="raw_symbol")
    return reqs


def quote_all(reqs):
    from concurrent.futures import ThreadPoolExecutor

    def q(r):
        for attempt in range(4):
            try:
                return dbget.quote(**r[1])
            except Exception as ex:  # noqa: BLE001
                say(f"quote failed ({type(ex).__name__}: {str(ex)[:120]}), retry {attempt + 1}")
                time.sleep(2 ** attempt)
        raise RuntimeError("quote failed 4 times")
    with ThreadPoolExecutor(6) as ex:
        return list(ex.map(q, reqs))


def fetch(reqs, cap_left):
    from concurrent.futures import ThreadPoolExecutor
    spent = 0.0

    def g(r):
        path, req = r
        for attempt in range(4):
            try:
                return dbget.get(path, cap=cap_left, experiment=EXP, **req)
            except SystemExit:
                raise
            except Exception as ex:  # noqa: BLE001
                say(f"get {path.name} failed ({type(ex).__name__}: {str(ex)[:120]}), retry {attempt + 1}")
                time.sleep(2 ** attempt)
        raise RuntimeError(f"download failed: {path}")
    with ThreadPoolExecutor(4) as ex:
        for c in ex.map(g, reqs):
            spent += c
    return spent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["universe", "pilot", "quote", "fetch"])
    ap.add_argument("--window", default="dev")
    ap.add_argument("--max-days", type=int, default=NDAYS)
    ap.add_argument("--names", default="universe.csv", help="universe file in results/")
    a = ap.parse_args()
    if a.mode == "universe":
        u, n_elig = build_universe()
        days, nxt, _ = window_days("dev")
        tdays, tnxt, _ = window_days("test")
        found, missing = resolve(u.symbol, days[0], tnxt or tdays[-1])
        u["resolved"] = u.symbol.isin(found)
        u.to_csv(RES / "universe_all.csv", index=False)
        uu = u[u.resolved]
        uu.to_csv(RES / "universe.csv", index=False)
        info = {"eligible": n_elig, "sampled": int((u.stratum != "control").sum()), "controls": int((u.stratum == "control").sum()),
                "missing": missing, "kept": len(uu), "by_stratum": uu.stratum.value_counts().to_dict(),
                "dev_days": [days[0], days[-1], nxt], "test_days": [tdays[0], tdays[-1], tnxt]}
        (RES / "universe.json").write_text(json.dumps(info, indent=1))
        say(f"universe: {info}")
        return
    u = pd.read_csv(RES / a.names)
    if a.mode == "pilot":
        days, nxt, all_days = window_days("dev", 2)
        syms = u[u.stratum != "control"].groupby("stratum").head(1).symbol.tolist()
        global OUT
        OUT = Path("data/r2c/pilot")
        reqs = requests_for(days, nxt, all_days, syms)
        costs = quote_all(reqs)
        say(f"pilot {syms} {days}: quote ${sum(costs):.4f}")
        fetch(reqs, 0.10)
        return
    days, nxt, all_days = window_days(a.window, a.max_days)
    reqs = requests_for(days, nxt, all_days, u.symbol.tolist())
    costs = quote_all(reqs)
    tot = float(sum(costs))
    by = {}
    for (p, r), c in zip(reqs, costs):
        by[r["schema"] + ":" + p.parent.name] = by.get(r["schema"] + ":" + p.parent.name, 0) + c
    say(f"{a.window}: {len(days)} days, {len(u)} names, quote ${tot:.4f} by part {json.dumps({k: round(v, 4) for k, v in by.items()})}")
    (RES / f"quote_{a.window}_{len(u)}x{len(days)}.json").write_text(json.dumps({"days": len(days), "names": len(u), "total": tot, "by_part": by}, indent=1))
    if a.mode == "fetch":
        if tot > WIN_CAP:
            raise SystemExit(f"ABORT: window quote ${tot:.4f} above ${WIN_CAP}: apply the sizing rule")
        spent = fetch(reqs, WIN_CAP)
        say(f"{a.window}: downloaded, spent ${spent:.4f}")


if __name__ == "__main__":
    main()
