"""Build letf_list.csv: US-listed single-stock leveraged / inverse ETFs whose underlying is in the Task 0 universe.

    .venv-arm\\Scripts\\python experiments/r3a_night_shift/build_letf_list.py

Source: Nasdaq Trader symbol directory (nasdaqlisted.txt and otherlisted.txt, downloaded 2026-12-13 to
data/e2/), ETF rows whose security name carries a leverage factor and a universe ticker, e.g.
"Direxion Daily AAPL Bull 2X ETF". Excluded: option-income funds (YieldMax and similar, not leveraged
daily-reset funds), index/basket products (FANG+), and "Leveraged Long + Income" hybrids with no stated
daily factor. The launch date is filled in later from the first daily bar (get_letf.py), because funds
are used only from their first trading day.
Limitation: the directory lists funds alive in December 2026; funds that closed earlier are missing.
"""
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
U = pd.read_csv(HERE.parent / "r3_task0_panel" / "universe.csv")
EXCH = {"Q": "Nasdaq", "Z": "Cboe BZX", "P": "NYSE Arca", "N": "NYSE", "A": "NYSE American"}


def main():
    a = pd.read_csv("data/e2/nasdaqlisted.txt", sep="|")
    b = pd.read_csv("data/e2/otherlisted.txt", sep="|").rename(columns={"ACT Symbol": "Symbol"})
    a = a[a.ETF == "Y"][["Symbol", "Security Name"]].assign(ex="Q")
    b = b[b.ETF == "Y"][["Symbol", "Security Name", "Exchange"]].rename(columns={"Exchange": "ex"})
    e = pd.concat([a, b]).dropna(subset=["Security Name"])
    uni = set(U.symbol)
    rows, dropped = [], []
    for sym, name, ex in e.itertuples(index=False):
        m = re.search(r"(-?\d+(?:\.\d+)?)\s*[xX]\b", name)
        if not m:
            continue
        toks = [t for t in re.findall(r"\b[A-Z]{1,5}\b", name) if t in uni]
        if not toks:
            continue
        if re.search(r"Option Income|Income Strategy|\+ Income|FANG", name):
            dropped.append((sym, name, "not a daily-reset single-stock leveraged fund"))
            continue
        lev = abs(float(m.group(1)))
        if re.search(r"\b(Short|Bear|Inverse)\b", name) or m.group(1).startswith("-"):
            lev = -lev
        rows.append({"ticker": sym, "underlying": toks[0], "L": lev, "abs_L2_minus_L": abs(lev * lev - lev),
                     "listing": EXCH.get(ex, ex), "name": name,
                     "source": "nasdaqtrader.com symbol directory (nasdaqlisted.txt / otherlisted.txt), 2026-12-13"})
    out = pd.DataFrame(rows).sort_values(["underlying", "ticker"])
    out.to_csv(HERE / "letf_list_raw.csv", index=False)
    pd.DataFrame(dropped, columns=["ticker", "name", "reason"]).to_csv(HERE / "results" / "letf_excluded.csv", index=False)
    print(f"{len(out)} funds on {out.underlying.nunique()} underlyings; {len(dropped)} excluded")


if __name__ == "__main__":
    (HERE / "results").mkdir(parents=True, exist_ok=True)
    main()
