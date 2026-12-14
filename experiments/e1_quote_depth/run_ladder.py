"""E1 stage 1a + 1b: depth ladder (both fill rules), reproduction check, flow-sign table.

    .venv-arm\\Scripts\\python experiments/e1_quote_depth/run_ladder.py

Results: results/ladder_fills.pkl (every simulated fill, all configs, all 15 days),
results/ladder_summary.csv, results/flow_table.csv. Summaries use the 10 test days
per name (2025-03-10..21), the same 80 stock-days as the first study.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common.style import setup_logging  # noqa: E402
from e1lib import (SYMS, TEST_FROM, dates, day_clustered, load, signed_flow,  # noqa: E402
                   time_since_trade, with_markouts)

from minihawks.toxicity import InsideSpreadQuoter, LadderQuoter  # noqa: E402

RES = HERE / "results"
DELTAS = (1, 0, -1, -2, -3, -5)


def configs():
    yield "inside_lat0.2", InsideSpreadQuoter(latency=0.2), {"delta": 1, "rule": "inside-old", "latency": 0.2}
    for d in DELTAS:
        for rule in ("pessimistic", "optimistic"):
            yield (f"d{d:+d}_{rule[:4]}", LadderQuoter(delta=d, latency=0.5, fill_rule=rule),
                   {"delta": d, "rule": rule, "latency": 0.5})
    yield "d+1_pess_lat2.0", LadderQuoter(delta=1, latency=2.0), {"delta": 1, "rule": "pessimistic", "latency": 2.0}


def run_symbol(sym):
    log = setup_logging(RES / "run_ladder.log", "ladder")
    out = []
    for date in dates(sym):
        day = load(sym, date)
        for name, q, meta in configs():
            if isinstance(q, InsideSpreadQuoter):
                f = q.simulate_fills(day["events"], day["timeline"])
                f["alone"] = True
            else:
                f = q.simulate_fills(day["events"], day["timeline"], day["prints"])
            if not len(f):
                continue
            f = with_markouts(f, day)
            for lag in (0.5, 2.0):
                sf, vol = signed_flow(day["events"], f["t"], f["side"], lag, 10.0)
                f[f"flow10_{lag}"] = sf
                f[f"vol10_{lag}"] = vol
                f[f"tsince_{lag}"] = time_since_trade(day["events"], f["t"], lag)
            f = f.assign(symbol=sym, date=date, config=name, **meta)
            out.append(f)
        log.info("%s %s: done", sym, date)
    return pd.concat(out, ignore_index=True)


def summarise(f, h=120):
    rows = []
    for name, g in f.groupby("config", sort=False):
        g = g.dropna(subset=[f"net_{h}"])
        g = g.assign(dollars=g["size"] * g[f"net_{h}"])
        n_sd = g.groupby(["symbol", "date"]).size()
        r = {"config": name, "delta": g.delta.iloc[0], "rule": g.rule.iloc[0], "latency": g.latency.iloc[0],
             "fills": len(g), "fills_per_stock_day": len(g) / 80, "shares_per_fill": g["size"].mean(),
             "share_alone": g["alone"].mean(),
             "capture_c": day_clustered(g, "spread_capture")[0] * 100,
             "rebate_c": g.rebate.mean() * 100, "fees_c": g.fees.mean() * 100,
             "dollars_per_stock_day": g.groupby(["symbol", "date"]).dollars.sum().reindex(n_sd.index).mean() * 80 / 80}
        for hh in (5, 30, 120, 300):
            m, se, t, nd = day_clustered(g, f"adverse_{hh}")
            r[f"adverse_{hh}_c"] = m * 100
            m, se, t, nd = day_clustered(g, f"net_{hh}")
            r[f"net_{hh}_c"], r[f"net_{hh}_t"] = m * 100, t
        r["n_stock_days"] = nd
        r["pos_stock_days"] = float((g.groupby(["symbol", "date"])[f"net_{h}"].mean() > 0).mean())
        if g.delta.iloc[0] == 1:
            small = g["trade_size"] <= g["size"]
            gg = g.assign(_x=g[f"net_{h}"] - g["jump"] * small)
            r["net_120_own_impact_credit_c"] = day_clustered(gg, "_x")[0] * 100
        rows.append(r)
    return pd.DataFrame(rows)


def flow_table(f):
    """Quiet / continue / flip, at lags 0.5 and 2 s, horizons 30 and 120 s (delta +1, latency 0.5)."""
    g0 = f[(f.config == "d+1_pess")]
    rows = []
    for lag in (0.5, 2.0):
        grp = np.where(g0[f"vol10_{lag}"] == 0, "quiet", np.where(g0[f"flow10_{lag}"] > 0, "continue",
                       np.where(g0[f"flow10_{lag}"] < 0, "flip", "balanced")))
        g = g0.assign(grp=grp)
        for h in (30, 120):
            for name in ("quiet", "continue", "flip", "balanced"):
                s = g[g.grp == name]
                m, se, t, nd = day_clustered(s, f"net_{h}")
                rows.append({"lag": lag, "horizon": h, "group": name, "share": len(s) / len(g),
                             "net_c": m * 100, "t": t, "adverse_c": day_clustered(s, f"adverse_{h}")[0] * 100})
            # paired-by-stock-day differences
            pm = g.groupby(["symbol", "date", "grp"])[f"net_{h}"].mean().unstack()
            for a, b in (("continue", "flip"), ("continue", "quiet"), ("flip", "quiet")):
                d = (pm[a] - pm[b]).dropna() * 100
                rows.append({"lag": lag, "horizon": h, "group": f"{a} - {b}", "share": np.nan,
                             "net_c": d.mean(), "t": d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))})
    return pd.DataFrame(rows)


def tsince_table(fall):
    """Time since the last trade, in walk-forward quintiles (cut points from the 5 previous days)."""
    g0 = fall[fall.config == "d+1_pess"].copy()
    rows = []
    for lag in (0.5, 2.0):
        q = np.full(len(g0), -1)
        for sym in g0.symbol.unique():
            ds = sorted(g0.loc[g0.symbol == sym, "date"].unique())
            for k in range(5, len(ds)):
                tr = g0[(g0.symbol == sym) & g0.date.isin(ds[k - 5:k])][f"tsince_{lag}"]
                cuts = np.quantile(tr, [0.2, 0.4, 0.6, 0.8])
                m = ((g0.symbol == sym) & (g0.date == ds[k])).to_numpy()
                q[m] = np.searchsorted(cuts, g0.loc[m, f"tsince_{lag}"].to_numpy())
        g = g0.assign(q=q)
        g = g[g.q >= 0]
        for h in (30, 120):
            for qq in range(5):
                s = g[g.q == qq]
                m, se, t, nd = day_clustered(s, f"net_{h}")
                rows.append({"lag": lag, "horizon": h, "quintile": qq + 1,
                             "median_tsince_s": s[f"tsince_{lag}"].median(), "net_c": m * 100, "t": t,
                             "adverse_c": day_clustered(s, f"adverse_{h}")[0] * 100})
    return pd.DataFrame(rows)


def main():
    log = setup_logging(RES / "run_ladder.log", "ladder")
    with ProcessPoolExecutor(8) as ex:
        parts = list(ex.map(run_symbol, SYMS))
    fall = pd.concat(parts, ignore_index=True)
    fall.to_pickle(RES / "ladder_fills.pkl")
    f = fall[fall.date >= TEST_FROM]
    s = summarise(f)
    s.to_csv(RES / "ladder_summary.csv", index=False)
    pd.set_option("display.width", 250)
    log.info("\n%s", s[["config", "fills_per_stock_day", "shares_per_fill", "share_alone", "capture_c",
                         "adverse_120_c", "net_30_c", "net_120_c", "net_120_t", "net_300_c",
                         "dollars_per_stock_day"]].round(3).to_string())
    ft = flow_table(f)
    ft.to_csv(RES / "flow_table.csv", index=False)
    log.info("\n%s", ft.round(3).to_string())
    tt = tsince_table(fall)
    tt.to_csv(RES / "tsince_table.csv", index=False)
    log.info("\n%s", tt.round(3).to_string())


if __name__ == "__main__":
    main()
