import os, databento as db, pandas as pd
c = db.Historical(os.environ["DATABENTO_API_KEY"])
p = "data/screen/xnas_ohlcv1d.dbn.zst"
if not os.path.exists(p):
    c.timeseries.get_range(dataset="XNAS.ITCH", symbols="ALL_SYMBOLS", schema="ohlcv-1d", start="2025-03-03", end="2025-03-08", path=p)
df = db.DBNStore.from_file(p).to_df()
print(df.symbol.isna().mean())
if df.symbol.isna().any():
    ids = sorted(df.instrument_id.unique().tolist()); m = {}
    for k in range(0, len(ids), 2000):
        r = c.symbology.resolve(dataset="XNAS.ITCH", symbols=[str(i) for i in ids[k:k+2000]], stype_in="instrument_id", stype_out="raw_symbol", start_date="2025-03-03", end_date="2025-03-08")
        for iid, ivs in r["result"].items(): m[int(iid)] = ivs[0]["s"]
    df["symbol"] = df.instrument_id.map(m)
df.reset_index().to_csv("data/screen/xnas_ohlcv1d.csv", index=False)
df["dv"] = df.close * df.volume
agg = df.groupby("symbol").agg(px=("close","median"), dv=("dv","median"), vol=("volume","median"), days=("dv","size"))
print(agg.describe())
for s in ["ITT","CINF","AAPL","CROX","SAIA","TFII","AVAV"]:
    print(s, agg.loc[s].to_dict() if s in agg.index else None)
