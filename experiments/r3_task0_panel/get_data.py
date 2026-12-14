"""Task 0 data: universe, P0 source check (S1 EQUS.SUMMARY ohlcv-1d, S2 XNAS.ITCH ohlcv-1s), panel downloads.

    .venv-x64\\Scripts\\python experiments/r3_task0_panel/get_data.py universe
    .venv-x64\\Scripts\\python experiments/r3_task0_panel/get_data.py p0
    .venv-x64\\Scripts\\python experiments/r3_task0_panel/get_data.py quote --half dev [--names 400] [--drop pm_vol,q0925]
    .venv-x64\\Scripts\\python experiments/r3_task0_panel/get_data.py fetch --half dev ...

Every request goes through common/dbget.py (free quote first, cap, spend ledger).
Progress: results/get_data.log (tail with Get-Content -Wait).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import dbget  # noqa: E402

RES = HERE / "results"
OUT = Path("data/r3/panel")
LOG = RES / "get_data.log"
EXP = "R3-T0"
CAP = 3.00
HALF_CAP = {"dev": 1.70, "test": 1.30}
HALVES = {"dev": ("2025-03-17", "2026-02-27"), "test": ("2026-03-02", "2026-11-27"),
          "back": ("2024-07-02", "2025-03-14")}   # round 4: EQUS.SUMMARY starts 2024-07-02
R2C = HERE.parent / "r2c_close_auction" / "results"


def say(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as fh:
        fh.write(line + "\n")


def et(d, hms):
    return pd.Timestamp(f"{d} {hms}", tz="America/New_York").tz_convert("UTC").isoformat()


def calendar():
    """Trading days from SPY 1-minute bars; a day whose last regular bar is before 15:59 is a half day."""
    b = pd.read_csv("data/e3/spy_ohlcv1m.csv.gz", usecols=["ts_event"])
    ts = pd.to_datetime(b.ts_event, utc=True).dt.tz_convert("America/New_York")
    m = ts.dt.hour * 60 + ts.dt.minute
    rth = pd.DataFrame({"d": ts.dt.strftime("%Y-%m-%d"), "m": m})[(m >= 570) & (m < 960)]
    last = rth.groupby("d").m.max()
    # NYSE/Nasdaq 13:00 early closes in the panel window (exchange holiday calendars); SPY's 1-minute bars
    # include after-hours trading, so the bar test alone misses most of them.
    known = {"2024-07-03", "2024-11-29", "2024-12-24", "2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27", "2026-12-24"}
    short = sorted(set(last[last < 959].index) | (known & set(last.index)))
    return sorted(last.index), short


def half_days(half):
    days, short = calendar()
    a, b = HALVES[half]
    sel = [d for d in days if a <= d <= b]
    return [d for d in sel if d not in short], [d for d in sel if d in short]


def universe():
    p = pd.read_csv(HERE.parent / "e2_pond/results/prefilter.csv")
    u = p[(p.listing == "Nasdaq") & (p.category == "common") & (p.px >= 10)].sort_values("dv", ascending=False).head(400)
    u = u[["symbol", "px", "dv", "name"]].reset_index(drop=True)
    u["rank"] = u.index + 1
    u.to_csv(HERE / "universe.csv", index=False)
    say(f"universe: {len(u)} names, last dv ${u.dv.iloc[-1]/1e6:.2f}M")


def retry(fn, what):
    for attempt in range(5):
        try:
            return fn()
        except SystemExit:
            raise
        except Exception as ex:  # noqa: BLE001
            say(f"{what} failed ({type(ex).__name__}: {str(ex)[:150]}), retry {attempt + 1}")
            time.sleep(2 ** attempt)
    raise RuntimeError(f"{what} failed 5 times")


def quote_all(reqs, threads=6):
    with ThreadPoolExecutor(threads) as ex:
        return list(ex.map(lambda r: retry(lambda: dbget.quote(**r[1]), "quote"), reqs))


def fetch_all(reqs, cap, threads=4):
    with ThreadPoolExecutor(threads) as ex:
        return sum(ex.map(lambda r: retry(lambda: dbget.get(r[0], cap=cap, experiment=EXP, **r[1]), f"get {r[0]}"), reqs))


def r2c_namedays():
    x = pd.concat([pd.read_csv(R2C / f"{w}_namedays.csv", usecols=["date", "next", "symbol", "P", "O"]).assign(win=w)
                   for w in ("dev", "test")])
    return x


def s1_reqs(symbols, start, end, sub):
    return [(OUT / sub / f"s1_{start}_{end}.dbn.zst",
             dict(dataset="EQUS.SUMMARY", schema="ohlcv-1d", symbols=list(symbols), stype_in="raw_symbol",
                  start=start, end=end))]


def s2_reqs(symbols, days, sub):
    reqs = []
    for d in days:
        for tag, hms in (("open", "09:30:00"), ("close", "16:00:00")):
            t1 = (pd.Timestamp(f"{d} {hms}", tz="America/New_York") + pd.Timedelta(seconds=3)).tz_convert("UTC").isoformat()
            reqs.append((OUT / sub / f"s2_{tag}" / f"{d}.dbn.zst",
                         dict(dataset="XNAS.ITCH", schema="ohlcv-1s", symbols=list(symbols), stype_in="raw_symbol",
                              start=et(d, hms), end=t1)))
    return reqs


def p0():
    x = r2c_namedays()
    syms = sorted(x.symbol.unique())
    days = sorted(set(x.date) | set(x["next"]))
    a = min(days)
    b = (pd.Timestamp(max(days)) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    r1 = s1_reqs(syms, a, b, "p0")
    r2 = s2_reqs(syms, days, "p0")
    c1, c2 = sum(quote_all(r1)), sum(quote_all(r2))
    say(f"P0 on R2-C name-days ({len(syms)} names, {len(days)} days): S1 ${c1:.4f}, S2 ${c2:.4f}")
    fetch_all(r1 + r2, cap=0.25)
    # full-panel quotes (both halves, 400 names)
    u = pd.read_csv(HERE / "universe.csv").symbol.tolist()
    out = {"p0_quote": {"S1": c1, "S2": c2}, "panel_quote": {}}
    for half in ("dev", "test"):
        dd, _ = half_days(half)
        e = (pd.Timestamp(dd[-1]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        q1 = sum(quote_all(s1_reqs(u, dd[0], e, half)))
        q2 = quote_all(s2_reqs(u, dd, half))
        q2o, q2c = sum(q2[0::2]), sum(q2[1::2])
        out["panel_quote"][half] = {"S1": q1, "S2_open": q2o, "S2_close": q2c, "days": len(dd)}
        say(f"panel {half}: S1 ${q1:.4f}, S2 open ${q2o:.4f}, S2 close ${q2c:.4f}")
    (RES / "p0_quotes.json").write_text(json.dumps(out, indent=1))


def panel_reqs(half, names, drop, src_open, src_close):
    dd, _ = half_days(half)
    u = pd.read_csv(HERE / "universe.csv").head(names).symbol.tolist()
    sub = half
    reqs = []
    e = (pd.Timestamp(dd[-1]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    s0 = (pd.Timestamp(dd[0]) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")  # history for 20-day stats
    if "S1" in (src_open, src_close) or "s1vol" not in drop:   # S1 also supplies consolidated daily volume
        reqs += [(p, dict(r, start=s0)) for p, r in s1_reqs(u, dd[0], e, sub)]
    if "S4" in (src_open, src_close):
        reqs.append((OUT / sub / f"s4_{s0}_{e}.dbn.zst",
                     dict(dataset="XNAS.ITCH", schema="statistics", start=s0, end=e)))
    for d in dd:
        if "q0925" not in drop:
            win = ("09:24:00", "09:28:00")
        else:
            win = ("09:26:00", "09:28:00")
        reqs.append((OUT / sub / "bbo_open" / f"{d}.dbn.zst",
                     dict(schema="bbo-1m", start=et(d, win[0]), end=et(d, win[1]))))
        reqs.append((OUT / sub / "bbo_close" / f"{d}.dbn.zst",
                     dict(schema="bbo-1m", start=et(d, "15:49:00"), end=et(d, "15:51:00"))))
        if "pm_vol" not in drop:
            reqs.append((OUT / sub / "pm_1h" / f"{d}.dbn.zst",
                         dict(schema="ohlcv-1h", start=et(d, "08:00:00"), end=et(d, "09:00:00"))))
    for _, r in reqs:
        r.setdefault("dataset", "XNAS.ITCH")
        r.update(symbols=u, stype_in="raw_symbol")
    if src_open == "S2" or src_close == "S2":
        reqs += [r for r in s2_reqs(u, dd, sub)
                 if (src_open == "S2" and "s2_open" in str(r[0])) or (src_close == "S2" and "s2_close" in str(r[0]))]
    return reqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["universe", "p0", "quote", "fetch"])
    ap.add_argument("--half", default="dev")
    ap.add_argument("--names", type=int, default=400)
    ap.add_argument("--drop", default="")
    ap.add_argument("--open-src", default="S1")
    ap.add_argument("--close-src", default="S1")
    a = ap.parse_args()
    if a.mode == "universe":
        return universe()
    if a.mode == "p0":
        return p0()
    drop = set(filter(None, a.drop.split(",")))
    reqs = panel_reqs(a.half, a.names, drop, a.open_src, a.close_src)
    costs = quote_all(reqs)
    by = {}
    for (p, r), c in zip(reqs, costs):
        k = p.parent.name if p.parent.name != a.half else "s1"
        by[k] = by.get(k, 0) + c
    tot = float(sum(costs))
    dd, short = half_days(a.half)
    info = {"half": a.half, "names": a.names, "drop": sorted(drop), "open": a.open_src, "close": a.close_src,
            "days": len(dd), "half_days_skipped": short, "total": tot, "by_part": by}
    say(f"{a.half}: {json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items() if k != 'by_part'})} "
        f"by part {json.dumps({k: round(v, 4) for k, v in by.items()})}")
    (RES / f"quote_{a.half}_{a.names}.json").write_text(json.dumps(info, indent=1))
    if a.mode == "fetch":
        if tot > HALF_CAP[a.half] + 0.15:
            raise SystemExit(f"ABORT: quote ${tot:.4f} above ${HALF_CAP[a.half]}: apply the sizing rule")
        spent = fetch_all(reqs, cap=HALF_CAP[a.half])
        say(f"{a.half}: downloaded, spent ${spent:.4f}")


if __name__ == "__main__":
    main()
