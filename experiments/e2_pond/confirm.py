"""E2 step 2: the pre-registered confirmation (see PREREG.md). One run, one headline number.

    .venv-arm\\Scripts\\python experiments/e2_pond/confirm.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "e1_quote_depth"))
from common.style import BLUE, GREEN, INK, INK2, ORANGE, RED, YELLOW, plt, save, setup_logging  # noqa: E402
from e1lib import dates, day_clustered, load, with_markouts  # noqa: E402

from minihawks.toxicity import InsideSpreadQuoter, LadderQuoter  # noqa: E402

RES, REP = HERE / "results", HERE / "report"
PRE = ["DJCO", "QVCGP", "DHIL", "OBT", "BFC", "PLPC", "UTF", "BHFAL"]
W2 = ("2025-03-17", "2025-03-28")


def main():
    log = setup_logging(RES / "confirm.log", "e2c")
    rows = []
    for sym in PRE:
        for d in dates(sym):
            if not (W2[0] <= d <= W2[1]):
                continue
            day = load(sym, d)
            for name, q in (("inside", InsideSpreadQuoter(tick=0.01, min_spread_ticks=3, latency=0.5)),
                            ("d0_pess", LadderQuoter(delta=0, latency=0.5)),
                            ("d0_opti", LadderQuoter(delta=0, latency=0.5, fill_rule="optimistic"))):
                f = (q.simulate_fills(day["events"], day["timeline"]) if name == "inside"
                     else q.simulate_fills(day["events"], day["timeline"], day["prints"]))
                if len(f):
                    rows.append(with_markouts(f, day).assign(symbol=sym, date=d, config=name))
    f = pd.concat(rows, ignore_index=True)
    f.to_pickle(RES / "confirm_fills.pkl")
    n_sd = len(PRE) * 10
    res = {}
    for cfg, g in f.groupby("config"):
        g = g.dropna(subset=["net_120"])
        r = {"fills": len(g), "fills_per_stock_day": len(g) / n_sd, "shares_per_fill": float(g["size"].mean())}
        for h in (5, 30, 120, 300):
            m, se, t, nd = day_clustered(g, f"net_{h}")
            r[f"net_{h}_c"], r[f"net_{h}_t"] = m * 100, t
            r[f"adverse_{h}_c"] = day_clustered(g, f"adverse_{h}")[0] * 100
        r["capture_c"] = day_clustered(g, "spread_capture")[0] * 100
        r["n_stock_days_with_fills"] = nd
        r["dollars_per_stock_day"] = float((g["size"] * g.net_120).sum() / n_sd)
        per = g.groupby(["symbol", "date"]).net_120.mean().groupby("symbol").mean() * 100
        r["per_name_net_120_c"] = per.round(3).to_dict()
        r["names_positive"] = int((per > 0).sum())
        r["dollars_per_stock_day_by_name"] = (g.assign(_d=g["size"] * g.net_120).groupby("symbol")._d.sum() / 10).round(2).to_dict()
        res[cfg] = r
    p = res["inside"]
    p["success"] = bool(p["net_120_c"] > 0 and p["net_120_t"] >= 3 and p["names_positive"] >= 5)
    p["too_small"] = bool(p["success"] and p["dollars_per_stock_day"] < 5)
    log.info(json.dumps(res, indent=1, default=float))

    sc = pd.read_csv(RES / "screen_names.csv", index_col=0).loc[PRE]
    # figures
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    x = np.arange(len(PRE))
    ax.bar(x - 0.2, sc.inside_c, 0.4, color=INK2, label="W1 screen proxy (picked on these days)")
    ax.bar(x + 0.2, [p["per_name_net_120_c"].get(s, np.nan) for s in PRE], 0.4, color=BLUE,
           label="W2 full simulation, net 120 s")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, PRE)
    ax.set_ylabel("cents per share")
    ax.set_title("Screen week vs confirmation weeks: how much survives?")
    ax.legend(fontsize=8)
    ax = axes[1]
    g = f[f.config == "inside"]
    comp = [("capture", p["capture_c"], GREEN), ("adverse 120 s", p["adverse_120_c"], RED),
            ("rebate", 0.20, "#00b894"), ("fees", -0.37, YELLOW), ("net 120 s", p["net_120_c"], INK)]
    ax.bar(range(5), [c[1] for c in comp], color=[c[2] for c in comp])
    for i, c in enumerate(comp):
        ax.text(i, c[1], f"{c[1]:+.2f}", ha="center", va="bottom" if c[1] >= 0 else "top", fontsize=8)
    ax.set_xticks(range(5), [c[0] for c in comp])
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_title(f"Pooled W2, one tick inside: net {p['net_120_c']:+.2f} c (t = {p['net_120_t']:.1f})")
    fig.tight_layout()
    save(fig, REP / "figs", "C1_confirmation")

    fig, ax = plt.subplots(figsize=(7, 3.8))
    for cfg, col in (("inside", BLUE), ("d0_pess", RED), ("d0_opti", ORANGE)):
        r = res[cfg]
        hs = [0.5, 5, 30, 120, 300]
        ax.plot(hs, [r["capture_c"]] + [r[f"net_{h}_c"] - 0.20 + 0.37 for h in hs[1:]], marker="o", color=col,
                label=f"{cfg} ({r['fills_per_stock_day']:.0f} fills/stock-day)")
    ax.set_xscale("log")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("seconds after the fill (first point = at the fill)")
    ax.set_ylabel("gross P&L, cents/share")
    ax.set_title("W2 markout curves, gross of fees")
    ax.legend(fontsize=8)
    save(fig, REP / "figs", "C2_markout_curves")

    sp = REP / "summary.json"
    summ = json.loads(sp.read_text()) if sp.exists() else {}
    summ["step2"] = res
    sp.write_text(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
