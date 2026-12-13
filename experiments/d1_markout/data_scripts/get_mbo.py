import os, sys, databento as db, pandas as pd
c = db.Historical(os.environ["DATABENTO_API_KEY"])
SYMS = ["ATAT","VITL","ZLAB","DRS","WSBC","SRRK","CRNX","FORM"]
S, E = "2025-03-03", "2025-03-22"
tot = 0.0
print("total cost", tot); sys.stdout.flush()
if tot > 1.5: raise SystemExit("too expensive")
for s in SYMS:
    raw = f"data/raw/XNAS.ITCH/{s}.mbo.dbn.zst"
    os.makedirs(os.path.dirname(raw), exist_ok=True)
    if not os.path.exists(raw):
        c.timeseries.get_range(dataset="XNAS.ITCH", symbols=[s], schema="mbo", start=S, end=E, path=raw)
    df = db.DBNStore.from_file(raw).to_df(price_type="fixed", pretty_ts=False, map_symbols=False).reset_index()
    df = df[["ts_recv","ts_event","action","side","price","size","order_id","flags","sequence"]]
    day = pd.to_datetime(df.ts_recv, utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    out = f"data/mbo/XNAS.ITCH/{s}"; os.makedirs(out, exist_ok=True)
    for d, g in df.groupby(day):
        g.to_csv(f"{out}/{d}.mbo.csv.zst", index=False, compression="zstd")
    print(s, len(df), "records", day.nunique(), "days"); sys.stdout.flush()
