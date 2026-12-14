"""E2 step 1e + step 2 downloads (run only after PREREG.md is committed).

* 1e: trades for the 8 original names on BATY.PITCH, EDGA.PITCH, XBOS.ITCH (inverted
  venues), 2025-03-10..21, cap $0.30.
* 2: XNAS.ITCH mbo for the 8 pre-registered names, 2025-03-17..28, cap $1.20.

    .venv-x64\\Scripts\\python experiments/e2_pond/get_confirm.py [--dry-run] [--only 1e|2]
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import dbget  # noqa: E402

DRY = "--dry-run" in sys.argv
ONLY = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
ORIG = ["ATAT", "VITL", "ZLAB", "DRS", "WSBC", "SRRK", "CRNX", "FORM"]
PRE = ["DJCO", "QVCGP", "DHIL", "OBT", "BFC", "PLPC", "UTF", "BHFAL"]

if ONLY in (None, "1e"):
    base = dict(schema="trades", symbols=ORIG, start="2025-03-10", end="2025-03-22")
    q = {v: dbget.quote(dataset=v, **base) for v in ("BATY.PITCH", "EDGA.PITCH", "XBOS.ITCH")}
    print("1e quotes", q, "total", sum(q.values()), flush=True)
    if sum(q.values()) > 0.30:
        raise SystemExit("ABORT 1e over cap")
    for v, c in q.items():
        dbget.get(f"data/e2/venues/{v}.trades.dbn.zst", cap=c + 0.005, experiment="E2-1e", dry_run=DRY,
                  dataset=v, **base)

if ONLY in (None, "2"):
    log = subprocess.run(["git", "log", "--oneline", "--", "experiments/e2_pond/PREREG.md"],
                         capture_output=True, text=True).stdout
    if not log.strip():
        raise SystemExit("ABORT: PREREG.md is not committed")
    base = dict(dataset="XNAS.ITCH", schema="mbo", start="2025-03-17", end="2025-03-29")
    q = {s: dbget.quote(symbols=[s], **base) for s in PRE}
    print("step 2 quotes", q, "total", sum(q.values()), flush=True)
    if sum(q.values()) > 1.20:
        raise SystemExit("ABORT step 2 over cap")
    for s, c in q.items():
        dbget.get(f"data/raw/XNAS.ITCH/{s}.W2.mbo.dbn.zst", cap=c + 0.005, experiment="E2-2", dry_run=DRY,
                  symbols=[s], **base)
        if not DRY:
            import databento as db
            df = db.DBNStore.from_file(f"data/raw/XNAS.ITCH/{s}.W2.mbo.dbn.zst").to_df(
                price_type="fixed", pretty_ts=False, map_symbols=False).reset_index()
            df = df[["ts_recv", "ts_event", "action", "side", "price", "size", "order_id", "flags", "sequence"]]
            day = pd.to_datetime(df.ts_recv, utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
            out = Path(f"data/mbo/XNAS.ITCH/{s}")
            out.mkdir(parents=True, exist_ok=True)
            for d, g in df.groupby(day):
                g.to_csv(out / f"{d}.mbo.csv.zst", index=False, compression="zstd")
            print(s, len(df), "records", day.nunique(), "days", flush=True)
print("E2 spend", dbget.spent("E2"))
