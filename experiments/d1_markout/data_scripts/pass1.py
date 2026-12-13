import os, databento as db
c = db.Historical(os.environ["DATABENTO_API_KEY"])
p = "data/screen/ohlcv1d.dbn.zst"
if not os.path.exists(p):
    c.timeseries.get_range(dataset="EQUS.MINI", symbols="ALL_SYMBOLS", schema="ohlcv-1d",
                           start="2025-03-03", end="2025-03-08", path=p)
df = db.DBNStore.from_file(p).to_df()
print(df.shape); print(df.head()); print(df.describe())
df.to_parquet("data/screen/ohlcv1d.parquet") if False else df.to_csv("data/screen/ohlcv1d.csv")
