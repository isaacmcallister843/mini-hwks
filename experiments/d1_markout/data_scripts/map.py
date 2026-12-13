import os, json, databento as db, pandas as pd
c = db.Historical(os.environ["DATABENTO_API_KEY"])
df = pd.read_csv("data/screen/ohlcv1d.csv")
ids = sorted(df.instrument_id.unique().tolist())
m = {}
for k in range(0, len(ids), 2000):
    r = c.symbology.resolve(dataset="EQUS.MINI", symbols=[str(i) for i in ids[k:k+2000]],
                            stype_in="instrument_id", stype_out="raw_symbol",
                            start_date="2025-03-03", end_date="2025-03-08")
    for iid, ivs in r["result"].items():
        m[int(iid)] = ivs[0]["s"]
print(len(ids), len(m))
df["symbol"] = df.instrument_id.map(m)
df.to_csv("data/screen/ohlcv1d.csv", index=False)
print(df.symbol.isna().mean())
