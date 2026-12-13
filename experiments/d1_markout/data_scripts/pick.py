import os, sys, databento as db, pandas as pd
u = pd.read_csv("data/screen/xnas_universe.csv", index_col=0)
p = u[u.med_spread_ticks.between(3, 15) & (u.frac_ge3 >= 0.9)].sort_values("vol", ascending=False)
print(p.head(15).to_string())
c = db.Historical(os.environ["DATABENTO_API_KEY"])
syms = list(p.index[:8])
for s in syms:
    print(s, round(c.metadata.get_cost(dataset="XNAS.ITCH", symbols=[s], schema="mbo", start="2025-03-03", end="2025-03-22"), 3))
