import os, sys, databento as db, pandas as pd
c = db.Historical(os.environ["DATABENTO_API_KEY"])
c_ids = None
d = pd.read_csv("data/screen/xnas_ohlcv1d.csv")
if d.symbol.isna().all():
    raise SystemExit("no symbols")
d["dv"] = d.close * d.volume
agg = d.groupby("symbol").agg(px=("close","median"), dv=("dv","median"), vol=("volume","median"), days=("dv","size"))
cand = agg[(agg.days == 5) & (agg.px.between(30, 300)) & (agg.dv.between(3e6, 1.5e7)) & (agg.vol >= 20000)]
cand = cand[cand.index.str.fullmatch(r"[A-Z]{1,5}")]
print(len(cand))
syms = list(cand.index)
cost = c.metadata.get_cost(dataset="XNAS.ITCH", symbols=syms, schema="bbo-1m", start="2025-03-04", end="2025-03-05")
print("cost", cost)
if len(sys.argv) > 1 and 0 < cost < 0.10:
    p = "data/screen/xnas_bbo1m.dbn.zst"
    c.timeseries.get_range(dataset="XNAS.ITCH", symbols=syms, schema="bbo-1m", start="2025-03-04", end="2025-03-05", path=p)
    b = db.DBNStore.from_file(p).to_df().between_time("14:45", "20:45")
    b["spread_ticks"] = (b.ask_px_00 - b.bid_px_00) / 0.01
    s = b.groupby("symbol").agg(med_spread_ticks=("spread_ticks","median"), frac_ge3=("spread_ticks", lambda x: (x >= 3).mean()))
    out = cand.join(s).dropna().sort_values("med_spread_ticks", ascending=False)
    out.to_csv("data/screen/xnas_universe.csv")
    print(out[(out.med_spread_ticks >= 3)].sort_values("dv", ascending=False).head(40).to_string())
