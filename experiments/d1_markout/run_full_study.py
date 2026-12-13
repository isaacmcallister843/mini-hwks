"""Direction 1, full real-data run: walk-forward markouts, lag sweep, stability.

For every symbol (one worker process each):

1. Prepare each MBO day (book -> events -> simulated fills -> markouts), cached.
2. Walk forward: for test day k, fit each scorer on days k-5..k-1 once, then
   score the test fills at every decision lag in LAGS. The calm/toxic cut for a
   lag is the median *training* score at that same lag.
3. Fit the Hawkes model on each day alone, to see whether its parameters are
   stable from day to day.

    python experiments/d1_markout/run_full_study.py --data-dir data/mbo/XNAS.ITCH \
        --symbols ATAT VITL ... --out experiments/d1_markout/results

Outputs (in --out): scored_fills.csv (one row per test fill, a score and a
toxic flag per scorer and lag), window_params.pkl and day_params.pkl (fitted
Hawkes parameters), day_stats.csv (events, fills, spreads per day).
"""
from __future__ import annotations

import argparse
import logging
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from minihawks import (CostModel, HawkesFlowScorer, InsideSpreadQuoter, MultiScaleHawkes,
                       TradeImbalanceScorer, load_mbo_csv, prepare_day)
from minihawks.base import clone
from minihawks.hawkes import LogSizeMarks

HORIZONS = (5, 30, 120)
LAGS = (0.0, 0.2, 0.5, 1.0, 2.0)
BETAS = (1.0, 0.1, 0.01)
log = logging.getLogger("d1")


def setup_logging(path=None):
    """Progress lines to stderr and, if given, to a file you can tail."""
    handlers = [logging.StreamHandler()]
    if path is not None:
        handlers.append(logging.FileHandler(path))
    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True,
                        format="%(asctime)s %(processName)s %(message)s", datefmt="%H:%M:%S")


def make_scorers():
    return {
        "hawkes": HawkesFlowScorer(MultiScaleHawkes(n_types=6, betas=BETAS), horizon=5.0),
        "trade_imbalance": TradeImbalanceScorer(window=10.0),
    }


def load_days(sym_dir: Path, quoter, costs):
    days = {}
    for p in sorted(sym_dir.glob("*.mbo.csv*")):
        cache = p.with_name(p.name.split(".")[0] + ".day.pkl")
        cached = cache.exists()
        if cached:
            day = pickle.loads(cache.read_bytes())
        else:
            day = prepare_day(load_mbo_csv(p), quoter, costs=costs, horizons=HORIZONS)
            cache.write_bytes(pickle.dumps(day))
        days[p.name.split(".")[0]] = day
        log.info("%s %s: %d events, %d fills%s", sym_dir.name, p.name[:10], len(day.events),
                 len(day.fills), " (cached)" if cached else "")
    return days


def hawkes_params(model):
    return {"mu": model.mu_.copy(), "alpha": model.alpha_.copy(),
            "branching": model.branching_matrix(), "radius": model.branching_ratio(),
            "n_iter": model.n_iter_, "mean_mark": model.mean_mark_}


def run_symbol(sym, data_dir, train_days, quote_latency, min_spread_ticks, log_path=None):
    setup_logging(log_path)
    t0 = time.time()
    costs = CostModel()
    quoter = InsideSpreadQuoter(tick=0.01, min_spread_ticks=min_spread_ticks, latency=quote_latency)
    days = load_days(Path(data_dir) / sym, quoter, costs)
    dates = sorted(days)

    stats = []
    for d in dates:
        day = days[d]
        tl = day.timeline
        dur = np.diff(np.append(tl["t"].to_numpy(), tl["t"].iloc[-1]))
        spr = (tl["spread"] / 0.01).to_numpy()
        ok = np.isfinite(spr)
        stats.append({"symbol": sym, "date": d, "n_events": len(day.events), "n_fills": len(day.fills),
                      "time_weighted_spread_ticks": float(np.sum(spr[ok] * dur[ok]) / np.sum(dur[ok])),
                      "frac_time_spread_ge3": float(np.sum(dur[ok] * (spr[ok] >= 3 - 1e-6)) / np.sum(dur[ok])),
                      **{f"n_type{k}": int((day.events["etype"] == k).sum()) for k in range(6)}})

    # Per-day fits for the stability check.
    day_params = {}
    for d in dates:
        ev = days[d].events
        marks = LogSizeMarks().fit(ev["size"].to_numpy())
        m = MultiScaleHawkes(n_types=6, betas=BETAS).fit(
            ev["t"].to_numpy(float), ev["etype"].to_numpy(), marks=marks.transform(ev["size"].to_numpy()))
        day_params[d] = hawkes_params(m)
        log.info("%s %s day fit: radius %.2f, %d EM iterations", sym, d, m.branching_ratio(), m.n_iter_)

    # Walk forward, every scorer fitted once per window, scored at every lag.
    scored, window_params = [], {}
    for k in range(train_days, len(dates)):
        train = [days[d] for d in dates[k - train_days:k]]
        test = days[dates[k]]
        if not len(test.fills):
            continue
        f = test.fills.copy()
        f["date"], f["symbol"] = dates[k], sym
        for name, proto in make_scorers().items():
            sc = clone(proto).fit(train)
            if name == "hawkes":
                window_params[dates[k]] = hawkes_params(sc.model_)
            for lag in LAGS:
                sc.decision_lag = lag
                tr = np.concatenate([sc.score(d, d.fills) for d in train if len(d.fills)])
                thr = float(np.median(tr))
                s = sc.score(test, f)
                f[f"score_{name}_{lag}"] = s
                f[f"toxic_{name}_{lag}"] = s > thr
        scored.append(f)
        log.info("%s window -> %s: %d test fills scored (%.0fs so far)", sym, dates[k], len(f), time.time() - t0)
    out = pd.concat(scored, ignore_index=True) if scored else pd.DataFrame()
    log.info(f"{sym}: {len(dates)} days, {len(out):,} test fills, {time.time() - t0:.0f}s")
    return sym, out, pd.DataFrame(stats), day_params, window_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--symbols", nargs="+", required=True)
    ap.add_argument("--train-days", type=int, default=5)
    ap.add_argument("--quote-latency", type=float, default=0.2)
    ap.add_argument("--min-spread-ticks", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("experiments/d1_markout/results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "run.log"
    setup_logging(log_path)

    fills, stats, dparams, wparams = [], [], {}, {}
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(run_symbol, s, args.data_dir, args.train_days, args.quote_latency,
                          args.min_spread_ticks, log_path) for s in args.symbols]
        for fu in futs:
            sym, f, st, dp, wp = fu.result()
            fills.append(f); stats.append(st); dparams[sym] = dp; wparams[sym] = wp
    pd.concat(fills, ignore_index=True).to_csv(args.out / "scored_fills.csv", index=False)
    pd.concat(stats, ignore_index=True).to_csv(args.out / "day_stats.csv", index=False)
    (args.out / "day_params.pkl").write_bytes(pickle.dumps(dparams))
    (args.out / "window_params.pkl").write_bytes(pickle.dumps(wparams))
    log.info(f"Wrote results to {args.out}")


if __name__ == "__main__":
    main()
