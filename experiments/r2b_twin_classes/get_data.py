"""R2-B data (run with .venv-x64): symbology, daily bars, and the per-window downloads.

    .venv-x64\\Scripts\\python experiments/r2b_twin_classes/get_data.py stage0
    .venv-x64\\Scripts\\python experiments/r2b_twin_classes/get_data.py quote --window dev
    .venv-x64\\Scripts\\python experiments/r2b_twin_classes/get_data.py fetch --window dev [--liquid bbo-1s]

stage0: resolve every candidate symbol (free) in both windows and buy XNAS.ITCH ohlcv-1d
from 2025-03-03 to 2026-10-30 for the resolved ones (cents). Writes results/stage0_symbology.json.
quote/fetch: for the pairs in results/pairs.csv (written by stage0.py), XNAS.ITCH 09:30-16:00 ET:
thin leg mbo; liquid leg bbo-1s / ohlcv-1s / bbo-1m (all three quoted); thin leg mbp-1 on
ARCX.PILLAR, BATS.PITCH, EDGX.PITCH, XNYS.PILLAR, IEXG.TOPS. One request per (day, schema, venue).
Every request goes through common/dbget.py. Progress: results/get_data.log.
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
from common import dbget  # noqa: E402

RES = HERE / "results"
OUT = Path("data/r2b")
LOG = RES / "get_data.log"
EXP = "R2-B"
CAP = 2.00
DEV_CAP = 1.00
WINDOWS = {"dev": ("2025-09-08", "2025-10-03"), "test": ("2026-10-05", "2026-10-30")}
VENUES = ["ARCX.PILLAR", "BATS.PITCH", "EDGX.PITCH", "XNYS.PILLAR", "IEXG.TOPS"]

NASDAQ_PAIRS = [("GOOGL", "GOOG"), ("FOXA", "FOX"), ("NWSA", "NWS"), ("LBRDA", "LBRDK"), ("LBTYA", "LBTYK"),
                ("LBTYB", "LBTYK"), ("LILA", "LILAK"), ("FWONA", "FWONK"), ("BATRA", "BATRK"), ("LLYVA", "LLYVK"),
                ("RUSHA", "RUSHB"), ("CENT", "CENTA"), ("ZG", "Z"), ("UONE", "UONEK"), ("KELYA", "KELYB"),
                ("SENEA", "SENEB"), ("QVCGA", "QVCGB")]
NYSE_PAIRS = [("LEN", "LEN.B"), ("HEI", "HEI.A"), ("BF.A", "BF.B"), ("MOG.A", "MOG.B"), ("CWEN", "CWEN.A"),
              ("UA", "UAA"), ("TAP", "TAP.A"), ("MKC", "MKC.V"), ("WSO", "WSO.B"), ("GTN", "GTN.A"),
              ("CRD.A", "CRD.B"), ("BIO", "BIO.B"), ("WLY", "WLYB")]
EXCLUDED = [("GEF", "GEF.B"), ("UHAL", "UHAL.B"), ("HVT", "HVT.A"), ("DGICA", "DGICB"), ("BELFA", "BELFB")]


def say(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as fh:
        fh.write(line + "\n")


def resolve(symbols, start, end):
    r = dbget.client().symbology.resolve(dataset="XNAS.ITCH", symbols=list(symbols), stype_in="raw_symbol",
                                         stype_out="instrument_id", start_date=start, end_date=end)
    res = r.get("result", {})
    full = {}
    for s, iv in res.items():
        full[s] = [(x["d0"], x["d1"]) for x in iv]
    return full, sorted(r.get("not_found", [])), sorted(r.get("partial", []))


def trading_days(a, b):
    bars = pd.read_csv("data/e3/spy_ohlcv1m.csv.gz", usecols=["ts_event"])
    ts = pd.to_datetime(bars.ts_event, utc=True).dt.tz_convert("America/New_York")
    rth = ts[(ts.dt.hour * 60 + ts.dt.minute >= 570) & (ts.dt.hour < 16)]
    d = sorted(set(rth.dt.strftime("%Y-%m-%d")))
    return [x for x in d if a <= x <= b]


def et(d, hhmm):
    return pd.Timestamp(f"{d} {hhmm}", tz="America/New_York").tz_convert("UTC").isoformat()


def stage0():
    syms = sorted({s for p in NASDAQ_PAIRS + NYSE_PAIRS + EXCLUDED for s in p})
    out = {}
    for w, (a, b) in WINDOWS.items():
        e = (pd.Timestamp(b) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        full, nf, partial = resolve(syms, a, e)
        out[w] = {"found": sorted(full), "not_found": nf, "partial": partial}
        say(f"{w}: found {len(full)}, not found {nf}, partial {partial}")
    found = sorted(set(out["dev"]["found"]) | set(out["test"]["found"]))
    (RES / "stage0_symbology.json").write_text(json.dumps(out, indent=1))
    dbget.get(OUT / "ohlcv1d.dbn.zst", cap=0.20, experiment=EXP, dataset="XNAS.ITCH", schema="ohlcv-1d",
              symbols=found, stype_in="raw_symbol", start="2025-03-03", end="2026-10-31")


def requests(window, liquid_schema):
    pairs = pd.read_csv(RES / "pairs.csv")
    thin = pairs.thin.tolist()
    liq = pairs.liquid.tolist()
    days = trading_days(*WINDOWS[window])
    reqs = []
    for d in days:
        s, e = et(d, "09:30"), et(d, "16:00")
        reqs.append((OUT / window / "thin_mbo" / f"{d}.dbn.zst",
                     dict(dataset="XNAS.ITCH", schema="mbo", symbols=thin, start=s, end=e)))
        if liquid_schema:
            reqs.append((OUT / window / f"liquid_{liquid_schema}" / f"{d}.dbn.zst",
                         dict(dataset="XNAS.ITCH", schema=liquid_schema, symbols=liq, start=s, end=e)))
        for v in VENUES:
            reqs.append((OUT / window / "thin_mbp1" / f"{d}.{v}.dbn.zst",
                         dict(dataset=v, schema="mbp-1", symbols=thin, start=s, end=e)))
    for _, r in reqs:
        r["stype_in"] = "raw_symbol"
    return reqs, days


def quote_all(reqs):
    from concurrent.futures import ThreadPoolExecutor

    def q(r):
        for attempt in range(4):
            try:
                return dbget.quote(**r[1])
            except Exception as ex:  # noqa: BLE001
                say(f"quote {r[1]['dataset']} {r[1]['schema']} failed ({str(ex)[:150]}), retry {attempt + 1}")
                time.sleep(2 ** attempt)
        return float("nan")
    with ThreadPoolExecutor(6) as ex:
        return list(ex.map(q, reqs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["stage0", "quote", "fetch"])
    ap.add_argument("--window", default="dev")
    ap.add_argument("--liquid", default=None, help="liquid-leg schema to fetch")
    ap.add_argument("--cap", type=float, default=DEV_CAP)
    a = ap.parse_args()
    if a.mode == "stage0":
        stage0()
        return
    if a.mode == "quote":
        summary = {}
        for ls in ("bbo-1s", "ohlcv-1s", "bbo-1m"):
            reqs, days = requests(a.window, ls)
            liq = [r for r in reqs if r[1]["schema"] == ls]
            summary[ls] = float(sum(quote_all(liq)))
        reqs, days = requests(a.window, None)
        costs = quote_all(reqs)
        parts = {}
        for (p, r), c in zip(reqs, costs):
            k = r["schema"] + ":" + r["dataset"]
            parts[k] = parts.get(k, 0.0) + c
        summary.update({"days": len(days), "thin_parts": parts, "thin_total": float(sum(costs))})
        say(f"{a.window} quotes: {json.dumps(summary)}")
        (RES / f"quote_{a.window}.json").write_text(json.dumps(summary, indent=1))
        return
    reqs, days = requests(a.window, a.liquid)
    costs = quote_all(reqs)
    tot = float(sum(costs))
    say(f"{a.window}: {len(reqs)} requests, quote ${tot:.4f} (cap ${a.cap})")
    if tot > a.cap:
        raise SystemExit(f"ABORT: ${tot:.4f} above ${a.cap}")
    from concurrent.futures import ThreadPoolExecutor

    def g(r):
        for attempt in range(4):
            try:
                return dbget.get(r[0], cap=a.cap, experiment=EXP, **r[1])
            except SystemExit:
                raise
            except Exception as ex:  # noqa: BLE001
                say(f"get {r[0]} failed ({str(ex)[:150]}), retry {attempt + 1}")
                time.sleep(2 ** attempt)
        raise RuntimeError(f"failed {r[0]}")
    with ThreadPoolExecutor(4) as ex:
        spent = sum(ex.map(g, reqs))
    say(f"{a.window}: done, spent ${spent:.4f}")


if __name__ == "__main__":
    main()
