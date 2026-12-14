"""E2 step 1c: Nasdaq bbo-1m for all candidates on 2025-03-11, regular hours (cap $0.50).

Requests are split into chunks of 2,000 symbols (the API limit).

    .venv-x64\\Scripts\\python experiments/e2_pond/get_prefilter.py [--dry-run]
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import dbget  # noqa: E402

CAP = 0.50
HERE = Path(__file__).resolve().parent
DRY = "--dry-run" in sys.argv
syms = pd.read_csv(HERE / "results" / "candidates.csv").symbol.tolist()
chunks = [syms[i:i + 2000] for i in range(0, len(syms), 2000)]
base = dict(dataset="XNAS.ITCH", schema="bbo-1m", start="2025-03-11T14:30", end="2025-03-11T21:00")
quotes = [dbget.quote(symbols=c, **base) for c in chunks]
print(f"total quote ${sum(quotes):.4f} for {len(syms)} symbols (cap ${CAP})", flush=True)
if sum(quotes) > CAP:
    raise SystemExit("ABORT: over cap")
parts = []
for k, (c, q) in enumerate(zip(chunks, quotes)):
    p = Path(f"data/e2/prefilter_bbo1m_{k}.dbn.zst")
    dbget.get(p, cap=q + 0.005, experiment="E2", dry_run=DRY, symbols=c, **base)
    if not DRY:
        import databento as db
        parts.append(db.DBNStore.from_file(p).to_df(pretty_ts=False).reset_index())
if not DRY:
    df = pd.concat(parts)
    df[["ts_recv", "symbol", "bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00"]].to_csv(
        "data/e2/prefilter_bbo1m.csv.zst", index=False, compression="zstd")
    print(len(df), df.symbol.nunique())
