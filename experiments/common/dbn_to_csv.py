"""Convert Databento DBN files to zstd CSV (run with .venv-x64; the ARM venv has no databento).

    .venv-x64\\Scripts\\python experiments/common/dbn_to_csv.py <glob | @listfile> [--cols a,b,c]

Each X.dbn.zst becomes X.csv.zst next to it (skipped if present). Prices are floats,
timestamps integer nanoseconds, symbols mapped.
"""
import glob
import sys
from pathlib import Path

import databento as db

pat = sys.argv[1]
cols = None
if "--cols" in sys.argv:
    cols = sys.argv[sys.argv.index("--cols") + 1].split(",")
files = Path(pat[1:]).read_text().split() if pat.startswith("@") else glob.glob(pat)
for f in sorted(files):
    out = Path(f.replace(".dbn.zst", ".csv.zst"))
    if out.exists():
        continue
    df = db.DBNStore.from_file(f).to_df(pretty_ts=False).reset_index()
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    df.to_csv(out, index=False, compression="zstd")
    print(out, len(df), flush=True)
