"""All round 4 Databento downloads, through dbget.get_many (one paced quote pass, cap check, threaded fetch).

    .venv-x64\\Scripts\\python experiments/r4_task0/get_round4.py quote  PART [PART ...]
    .venv-x64\\Scripts\\python experiments/r4_task0/get_round4.py fetch  PART [PART ...] [--threads 16]

PARTS
  blocks      Task 0 D: panel blocks `back` (2024-07-02..2025-03-14) and `test` (forward, 2026-03-02..2026-11-25):
              EQUS.SUMMARY ohlcv-1d (O/C/volume), XNAS.ITCH statistics (official open), XNAS.ITCH bbo-1m 15:49-15:51.
              No 09:24-09:28 quotes and no pre-market hour (no round 4 experiment uses them).
  bench       S2 speed benchmark: the forward block's ~188 daily bbo-1m 15:50 requests alone (subset of `blocks`).
  letf        R4-A: daily bars of the 193 leveraged single-stock ETFs over both fresh blocks (cap $0.20).
  svxy        R4-B: SVXY and SPY XNAS.ITCH ohlcv-1h from 2018-05-01, and EQUS.SUMMARY ohlcv-1d from 2024-07-02 (cap $0.25).
  hourly_dev  R4-C: XNAS.ITCH ohlcv-1h 09:00-15:00 ET, 400 names, each development day (cap $1.00).
  hourly_test R4-C: the same on the forward block; refused unless experiments/r4c_aftershocks/PREREG.md exists (cap $0.70).

Log: experiments/r4_task0/results/get_round4.log (tail with Get-Content -Wait). Results: results/dl_<part>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "r3_task0_panel"))
from common import dbget  # noqa: E402
from get_data import HALVES, et, half_days  # noqa: E402

RES = HERE / "results"
LOG = RES / "get_round4.log"
OUT = Path("data/r3/panel")
DS0 = "2024-07-02"     # EQUS.SUMMARY first day (metadata.get_dataset_range, 2026-12-14)
CAPS = {"blocks": 1.80, "bench": 0.60, "letf": 0.20, "svxy": 0.25, "hourly_dev": 1.00, "hourly_test": 0.70}
EXP = {"blocks": "R4-T0", "bench": "R4-T0", "letf": "R4-A", "svxy": "R4-B", "hourly_dev": "R4-C", "hourly_test": "R4-C"}


def say(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as fh:
        fh.write(line + "\n")


def universe(n=400):
    return pd.read_csv(HERE.parent / "r3_task0_panel" / "universe.csv").head(n).symbol.tolist()


def day_after(d, k=1):
    return (pd.Timestamp(d) + pd.Timedelta(days=k)).strftime("%Y-%m-%d")


def block_reqs(half, quotes=True, prices=True):
    dd, _ = half_days(half)
    u = universe()
    e = day_after(dd[-1])
    s0 = max(DS0, day_after(dd[0], -45))
    reqs = []
    if prices:
        reqs.append((OUT / half / f"s1_{s0}_{e}.dbn.zst",
                     dict(dataset="EQUS.SUMMARY", schema="ohlcv-1d", start=s0, end=e)))
        reqs.append((OUT / half / f"s4_{s0}_{e}.dbn.zst", dict(dataset="XNAS.ITCH", schema="statistics", start=s0, end=e)))
    if quotes:
        for d in dd:
            reqs.append((OUT / half / "bbo_close" / f"{d}.dbn.zst",
                         dict(dataset="XNAS.ITCH", schema="bbo-1m", start=et(d, "15:49:00"), end=et(d, "15:51:00"))))
    for _, r in reqs:
        r.update(symbols=u, stype_in="raw_symbol")
    return reqs


def letf_reqs():
    lst = pd.read_csv(HERE.parent / "r3a_night_shift" / "letf_list.csv")
    reqs = []
    for half in ("back", "test"):
        a, b = HALVES[half]
        s0 = max(DS0, day_after(a, -45))
        reqs.append((Path(f"data/r3/letf/letf_{half}.dbn.zst"),
                     dict(dataset="EQUS.SUMMARY", schema="ohlcv-1d", symbols=lst.ticker.tolist(), stype_in="raw_symbol",
                          start=s0, end=day_after(b, 3))))
    return reqs


def svxy_reqs():
    D = Path("data/r4/svxy")
    reqs = []
    for s in ("SVXY", "SPY"):
        reqs.append((D / f"{s}_ohlcv1h_2018-05-01_2026-11-28.dbn.zst",
                     dict(dataset="XNAS.ITCH", schema="ohlcv-1h", symbols=[s], stype_in="raw_symbol",
                          start="2018-05-01", end="2026-11-28")))
    reqs.append((D / "eqsum_ohlcv1d_2024-07-02_2026-11-28.dbn.zst",
                 dict(dataset="EQUS.SUMMARY", schema="ohlcv-1d", symbols=["SVXY", "SPY"], stype_in="raw_symbol",
                      start=DS0, end="2026-11-28")))
    return reqs


def hourly_reqs(half):
    dd, _ = half_days(half)
    u = universe()
    return [(Path(f"data/r4/hourly/{half}/{d}.dbn.zst"),
             dict(dataset="XNAS.ITCH", schema="ohlcv-1h", symbols=u, stype_in="raw_symbol",
                  start=et(d, "09:00:00"), end=et(d, "15:00:00"))) for d in dd]


def reqs_for(part):
    if part == "blocks":
        return block_reqs("test") + block_reqs("back")
    if part == "bench":
        return block_reqs("test", prices=False)
    if part == "letf":
        return letf_reqs()
    if part == "svxy":
        return svxy_reqs()
    if part == "hourly_dev":
        return hourly_reqs("dev")
    if part == "hourly_test":
        if not (HERE.parent / "r4c_aftershocks" / "PREREG.md").exists():
            raise SystemExit("R4-C PREREG.md missing: forward hourly bars may not be bought")
        return hourly_reqs("test")
    raise SystemExit(part)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["quote", "fetch"])
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    for part in a.parts:
        reqs = reqs_for(part)
        say(f"{part}: {len(reqs)} requests, mode {a.mode}, threads {a.threads}")
        r = dbget.get_many(reqs, cap=CAPS[part], experiment=EXP[part], threads=a.threads, log=say,
                           dry_run=(a.mode == "quote"))
        r["part"], r["mode"] = part, a.mode
        (RES / f"dl_{part}_{a.mode}.json").write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
