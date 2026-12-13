"""Direction 1, first experiment: markout study with a toxicity split.

Synthetic smoke test (no data needed):
    python experiments/d1_markout/run_markout_study.py --synthetic

Real data, one folder per symbol with one Databento MBO CSV per day:
    data/mbo/XNAS.ITCH/ABCD/2025-03-03.mbo.csv.zst
    python experiments/d1_markout/run_markout_study.py --data-dir data/mbo/XNAS.ITCH --symbols ABCD

Every part is a swappable object; edit SCORERS below to compare others.
Prepared days are cached as pickles next to the raw files, so the laptop only
ever holds one raw day in memory.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd

from minihawks import (CostModel, HawkesFlowScorer, InsideSpreadQuoter, MultiScaleHawkes,
                       TradeImbalanceScorer, WalkForwardStudy, load_mbo_csv, prepare_day)
from minihawks.synthetic import toy_day

HORIZONS = (5, 30, 120)
SCORERS = {
    "hawkes": HawkesFlowScorer(MultiScaleHawkes(n_types=6, betas=(1.0, 0.1, 0.01)), horizon=5.0),
    "trade_imbalance": TradeImbalanceScorer(window=10.0),   # the baseline Hawkes must beat
}


def load_days(paths, quoter, costs):
    days = {}
    for p in sorted(paths):
        cache = p.with_suffix(".day.pkl")
        if cache.exists():
            day = pickle.loads(cache.read_bytes())
        else:
            day = prepare_day(load_mbo_csv(p), quoter, costs=costs, horizons=HORIZONS)
            cache.write_bytes(pickle.dumps(day))
        days[p.name.split(".")[0]] = day
        print(f"  {p.name}: {len(day.events):,} events, {len(day.fills):,} simulated fills")
    return days


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--train-days", type=int, default=5)
    ap.add_argument("--tick", type=float, default=0.01)
    ap.add_argument("--min-spread-ticks", type=int, default=3)
    ap.add_argument("--quote-latency", type=float, default=0.2, help="seconds to post a quote")
    ap.add_argument("--out", type=Path, default=Path("experiments/d1_markout/results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    costs = CostModel()   # stand-in numbers; reported as their own columns
    quoter = InsideSpreadQuoter(tick=args.tick, min_spread_ticks=args.min_spread_ticks,
                                latency=args.quote_latency)
    print(f"Cost model (stand-in): rebate {costs.maker_rebate_per_share * 100:.2f}c, "
          f"fees {costs.fees_per_share * 100:.2f}c per share")

    if args.synthetic:
        universe = {"TOY": {f"day{d:02d}": toy_day(seed=d, quoter=quoter, costs=costs)
                            for d in range(args.train_days + 3)}}
    else:
        universe = {s: load_days((args.data_dir / s).glob("*.mbo.csv*"), quoter, costs)
                    for s in args.symbols}

    reports = []
    for sym, days in universe.items():
        for name, scorer in SCORERS.items():
            for lag in (0.0, 0.2):     # 0.2 s = the plan's retail cancel-delay stop test
                study = WalkForwardStudy(scorer.set_params(decision_lag=lag),
                                         train_days=args.train_days, horizons=HORIZONS)
                fills, summary = study.run(days)
                if fills.empty:
                    continue
                fills.to_csv(args.out / f"{sym}_{name}_lag{lag}_fills.csv", index=False)
                summary.insert(0, "decision_lag_s", lag)
                summary.insert(0, "scorer", name)
                summary.insert(0, "symbol", sym)
                reports.append(summary)
                print(f"\n{sym} | {name} | decision lag {lag}s  (cents per share)")
                print(summary.drop(columns=["symbol", "scorer", "decision_lag_s"])
                      .round(3).to_string(index=False))
    if reports:
        pd.concat(reports).to_csv(args.out / "report.csv", index=False)
        print(f"\nWrote {args.out / 'report.csv'}")


if __name__ == "__main__":
    main()
