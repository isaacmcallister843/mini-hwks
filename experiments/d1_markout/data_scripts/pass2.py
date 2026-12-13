import os, sys, databento as db, pandas as pd
c = db.Historical(os.environ["DATABENTO_API_KEY"])
d = pd.read_csv("data/screen/ohlcv1d.csv")
d["dv"] = d.close * d.volume
agg = d.groupby("symbol").agg(px=("close", "median"), dv=("dv", "median"), days=("dv", "size"))
cand = agg[(agg.dv >= 5e6) & (agg.px <= 150) & (agg.px >= 10) & (agg.days >= 5)]
cand = cand[cand.index.str.fullmatch(r"[A-Z]{1,5}")]
cand = cand.sort_values("dv").head(150)
print(len(cand), cand.describe())
syms = list(cand.index)
cand.to_csv("data/screen/pass1_candidates.csv")
cost = c.metadata.get_cost(dataset="EQUS.MINI", symbols=syms, schema="bbo-1m", start="2025-03-03", end="2025-03-08")
print("pass2 cost", cost)
if len(sys.argv) > 1 and sys.argv[1] == "go" and 0 < cost < 0.3 and syms:
    c.timeseries.get_range(dataset="EQUS.MINI", symbols=syms, schema="bbo-1m",
                           start="2025-03-03", end="2025-03-08", path="data/screen/bbo1m.dbn.zst")
    b = db.DBNStore.from_file("data/screen/bbo1m.dbn.zst").to_df()
    b = b.between_time("14:45", "20:45")
    b["spread_ticks"] = (b["ask_px_00"] - b["bid_px_00"]) / 0.01
    s = b.groupby("symbol")["spread_ticks"].median().rename("median_spread_ticks")
    out = cand.join(s).dropna().sort_values("median_spread_ticks", ascending=False)
    out.to_csv("data/screen/universe_candidates.csv")
    print(out.head(30))
