"""Daily bars for the leveraged single-stock ETFs (R3-A's F proxy). Cap $0.30.

    .venv-x64\\Scripts\\python experiments/r3a_night_shift/get_letf.py --half dev

Source: EQUS.SUMMARY ohlcv-1d (consolidated volume; the same source as the panel's daily volume, so the
fund and stock dollar volumes in F are measured the same way). Also writes letf_list.csv = letf_list_raw.csv
plus each fund's first bar date (its launch, or the start of the request if it launched earlier).
"""
import argparse
import sys
from pathlib import Path

import databento as db
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "r3_task0_panel"))
from common import dbget  # noqa: E402
from get_data import HALVES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--half", default="dev")
a = ap.parse_args()
lst = pd.read_csv(HERE / "letf_list_raw.csv")
s, e = HALVES[a.half]
s0 = (pd.Timestamp(s) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
e1 = (pd.Timestamp(e) + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
p = Path(f"data/r3/letf/letf_{a.half}.dbn.zst")
req = dict(dataset="EQUS.SUMMARY", schema="ohlcv-1d", symbols=lst.ticker.tolist(), stype_in="raw_symbol", start=s0, end=e1)
dbget.get(p, cap=0.30, experiment="R3-A", **req)
df = db.DBNStore.from_file(p).to_df(pretty_ts=False).reset_index()
df.to_csv(str(p).replace(".dbn.zst", ".csv.zst"), index=False, compression="zstd")
df["date"] = pd.to_datetime(df.ts_event, utc=True).dt.strftime("%Y-%m-%d")
first = df.groupby("symbol").date.min()
out = lst.assign(launch_or_first_bar=lst.ticker.map(first))
if (HERE / "letf_list.csv").exists():
    old = pd.read_csv(HERE / "letf_list.csv")
    out["launch_or_first_bar"] = out.launch_or_first_bar.fillna(out.ticker.map(dict(zip(old.ticker, old.launch_or_first_bar))))
out.to_csv(HERE / "letf_list.csv", index=False)
print(f"{df.symbol.nunique()} of {len(lst)} funds have bars in {a.half}")
