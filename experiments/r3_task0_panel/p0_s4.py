"""P0 extra candidate S4: XNAS.ITCH `statistics` (stat_type 1 = opening price, 11 = closing price, from Nasdaq's
cross messages). Not in the spec's list; found while checking S1's statistics schema. Downloads the R2-C
names and dates (price check only) and quotes the full panel.

    .venv-x64\\Scripts\\python experiments/r3_task0_panel/p0_s4.py
"""
import json, sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from common import dbget  # noqa
from get_data import r2c_namedays, half_days, say, RES  # noqa
import databento as db

x = r2c_namedays()
syms = sorted(x.symbol.unique())
days = sorted(set(x.date) | set(x["next"]))
out = {}
for a, b, tag in (("2026-06-01", "2026-07-02", "w1"), ("2026-09-08", "2026-10-08", "w2")):
    req = dict(dataset="XNAS.ITCH", schema="statistics", symbols=syms, stype_in="raw_symbol", start=a, end=b)
    p = Path(f"data/r3/panel/p0/s4_{tag}.dbn.zst")
    out[f"p0_{tag}"] = dbget.get(p, cap=0.10, experiment="R3-T0", **req)
    df = db.DBNStore.from_file(p).to_df(pretty_ts=False).reset_index()
    df[df.stat_type.isin([1, 11])][["ts_event", "ts_recv", "symbol", "stat_type", "price", "quantity"]].to_csv(
        str(p).replace(".dbn.zst", ".csv.zst"), index=False, compression="zstd")
u = pd.read_csv(HERE / "universe.csv").symbol.tolist()
for half in ("dev", "test"):
    dd, _ = half_days(half)
    e = (pd.Timestamp(dd[-1]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    s0 = (pd.Timestamp(dd[0]) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    out[f"panel_{half}"] = dbget.quote(dataset="XNAS.ITCH", schema="statistics", symbols=u, stype_in="raw_symbol", start=s0, end=e)
say(f"S4 (XNAS.ITCH statistics): {json.dumps(out)}")
(RES / "p0_s4_quotes.json").write_text(json.dumps(out, indent=1))
