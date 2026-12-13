"""Step 0 of direction 1: find US names with wide spreads and enough volume.

Two cheap passes, both on Databento's consolidated EQUS.MINI dataset (the one
the BBO-1s project already used):

1. ``ohlcv-1d`` for ALL_SYMBOLS on a few days: dollar volume and price.
2. ``bbo-1m`` for the survivors: median quoted spread in ticks.

Nothing is downloaded until you pass ``--yes``; the script prints Databento's
own cost estimate first. Needs ``pip install databento`` and DATABENTO_API_KEY.
On Windows ARM the databento package has no native wheel; run this from an
x64 Python (it runs under emulation) or from any other machine.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

DATASET = "EQUS.MINI"   # VERIFY in the Databento portal that this dataset still offers both schemas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-03-03")
    ap.add_argument("--end", default="2025-03-08")
    ap.add_argument("--min-dollar-volume", type=float, default=5e6)
    ap.add_argument("--max-price", type=float, default=150.0)
    ap.add_argument("--top", type=int, default=150, help="candidates to send to the spread pass")
    ap.add_argument("--min-median-spread-ticks", type=float, default=3.0)
    ap.add_argument("--yes", action="store_true", help="actually download (costs money)")
    args = ap.parse_args()

    import databento as db
    client = db.Historical(os.environ["DATABENTO_API_KEY"])

    cost1 = client.metadata.get_cost(dataset=DATASET, symbols="ALL_SYMBOLS", schema="ohlcv-1d",
                                     start=args.start, end=args.end)
    print(f"Pass 1 (ohlcv-1d, all symbols) estimated cost: USD {cost1:.2f}")
    if not args.yes:
        print("Dry run. Re-run with --yes to download pass 1.")
        return
    daily = client.timeseries.get_range(dataset=DATASET, symbols="ALL_SYMBOLS",
                                        schema="ohlcv-1d", start=args.start,
                                        end=args.end).to_df()
    daily["dollar_vol"] = daily["close"] * daily["volume"]
    agg = daily.groupby("symbol").agg(px=("close", "median"), dv=("dollar_vol", "median"))
    cand = agg[(agg.dv >= args.min_dollar_volume) & (agg.px <= args.max_price)]
    # Prefer names with lower dollar volume per share price: they tend to have wider spreads.
    cand = cand.sort_values("dv").head(args.top)
    syms = list(cand.index)

    cost2 = client.metadata.get_cost(dataset=DATASET, symbols=syms, schema="bbo-1m",
                                     start=args.start, end=args.end)
    print(f"Pass 2 (bbo-1m, {len(syms)} symbols) estimated cost: USD {cost2:.2f}")
    if input("Download pass 2? [y/N] ").strip().lower() != "y":
        return
    bbo = client.timeseries.get_range(dataset=DATASET, symbols=syms, schema="bbo-1m",
                                      start=args.start, end=args.end).to_df()
    bbo = bbo.between_time("14:45", "20:45")   # roughly 10:15 to 15:45 New York, UTC index
    bbo["spread_ticks"] = (bbo["ask_px_00"] - bbo["bid_px_00"]) / 0.01
    spreads = bbo.groupby("symbol")["spread_ticks"].median().rename("median_spread_ticks")
    out = cand.join(spreads).dropna()
    out = out[out.median_spread_ticks >= args.min_median_spread_ticks]
    out.sort_values("median_spread_ticks", ascending=False).to_csv("universe_candidates.csv")
    print(out.sort_values("median_spread_ticks", ascending=False).head(30))


if __name__ == "__main__":
    main()
