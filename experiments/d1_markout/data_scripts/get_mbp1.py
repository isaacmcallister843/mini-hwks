import os, sys, databento as db, pandas as pd
c = db.Historical(os.environ["DATABENTO_API_KEY"])
S=["ATAT","VITL","ZLAB","DRS","WSBC","SRRK","CRNX","FORM"]
for d in ["ARCX.PILLAR","BATS.PITCH","XNYS.PILLAR"]:
    raw = f"data/raw/{d}/mbp1.dbn.zst"; os.makedirs(os.path.dirname(raw), exist_ok=True)
    if not os.path.exists(raw):
        c.timeseries.get_range(dataset=d, symbols=S, schema="mbp-1", start="2025-03-10", end="2025-03-22", path=raw)
    df = db.DBNStore.from_file(raw).to_df(pretty_ts=False).reset_index()
    df = df[["ts_recv","symbol","bid_px_00","ask_px_00","bid_sz_00","ask_sz_00"]]
    df.to_csv(f"data/raw/{d}/mbp1_top.csv.zst", index=False, compression="zstd")
    print(d, len(df), df.symbol.value_counts().to_dict()); sys.stdout.flush()
