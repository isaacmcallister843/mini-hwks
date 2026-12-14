"""E2 step 0: is the cheap screen statistic (realised spread from trades + one-minute mids)
a faithful proxy for what the full order-by-order simulation measured? ($0, March data on disk)

    .venv-arm\\Scripts\\python experiments/e2_pond/step0_calibrate.py

For every displayed trade print (aggressor known) in the 8 original names, 2025-03-10..21:

    R_exact = -eps * (m(t + 120 s) - p)              Nasdaq mid from the full book
    R_1min  = -eps * (m_1min(first minute >= t+120) - p)   what the screen can afford

eps = +1 for a buy market order. Checks (spec): R per name close to the simulated
inside-quote gross + 1 tick (pooled about -0.3 c); the one-minute version within
0.2 c of the exact one per name; trades against hidden orders (side N) excluded,
their share of volume reported.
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
from common.style import (BLUE, GREEN, INK, INK2, ORANGE, RED, mean_se_t, plt, save,  # noqa: E402
                          setup_logging)
from e1lib import SYMS, TEST_FROM, dates, load  # noqa: E402

from minihawks.events.types import EventType as E  # noqa: E402

RES, REP = HERE / "results", HERE / "report"


def asof(t_src, v_src, q):
    i = np.searchsorted(t_src, q, side="right") - 1
    return np.where((i >= 0) & (q <= t_src[-1]), v_src[np.maximum(i, 0)], np.nan)


def day_trades(sym, d):
    day = load(sym, d)
    ev, pr, tl = day["events"], day["prints"], day["timeline"]
    et = ev["etype"].to_numpy()
    eps_ev = np.where(et == E.MO_BUY, 1, np.where(et == E.MO_SELL, -1, 0))
    p = pr.copy()
    p["t"] = ev["t"].to_numpy()[p.event_idx]
    p["eps"] = eps_ev[p.event_idx]
    tt, mid = tl["t"].to_numpy(float), tl["mid"].to_numpy(float)
    spr = tl["spread"].to_numpy(float)
    # one-minute snapshots: the mid at each wall-clock minute (as a bbo-1m file would give)
    t0 = pd.Timestamp(day["t0_ns"], tz="UTC").tz_convert("America/New_York")
    first_min = (60 - (t0.second + t0.microsecond / 1e6)) % 60
    grid = np.arange(first_min, tt[-1], 60.0)
    gmid, gspr = asof(tt, mid, grid), asof(tt, spr, grid)
    q = p["t"].to_numpy() + 120.0
    p["R_exact"] = -p.eps * (asof(tt, mid, q) - p.price)
    gi = np.searchsorted(grid, q, side="left")
    p["R_1min"] = -p.eps * (np.where(gi < len(grid), gmid[np.minimum(gi, len(grid) - 1)], np.nan) - p.price)
    # screen filters: after 10:00, last one-minute spread at least 3 ticks
    li = np.searchsorted(grid, p["t"].to_numpy(), side="right") - 1
    p["spread_1min_ticks"] = np.where(li >= 0, gspr[np.maximum(li, 0)], np.nan) / 0.01
    p["after_10"] = (p["t"] + t0.hour * 3600 + t0.minute * 60 + t0.second) >= 10 * 3600
    p["symbol"], p["date"] = sym, d
    return p, day["trade_stats"]


def main():
    log = setup_logging(RES / "step0.log", "e2s0")
    rows, stats = [], []
    for sym in SYMS:
        for d in dates(sym):
            if d < TEST_FROM:
                continue
            p, ts = day_trades(sym, d)
            rows.append(p)
            stats.append({"symbol": sym, "date": d, **ts})
    tr = pd.concat(rows, ignore_index=True)
    st = pd.DataFrame(stats)
    tr.to_pickle(RES / "step0_prints.pkl")
    scr = tr[tr.after_10 & (tr.spread_1min_ticks >= 3 - 1e-6)].dropna(subset=["R_exact", "R_1min"])

    lad = pd.read_pickle(HERE.parent / "e1_quote_depth" / "results" / "ladder_fills.pkl")
    lad = lad[(lad.config == "d+1_pess") & (lad.date >= TEST_FROM)]
    sim = lad.groupby(["symbol", "date"]).gross_120.mean().groupby("symbol").mean() * 100 + 1.0

    def per_name(df, col):
        dm = df.groupby(["symbol", "date"])[col].mean() * 100
        return dm.groupby("symbol").mean(), dm
    out = pd.DataFrame({"R_exact_c": per_name(scr, "R_exact")[0], "R_1min_c": per_name(scr, "R_1min")[0],
                        "sim_inside_gross_plus_tick_c": sim,
                        "R_exact_all_trades_c": per_name(tr.dropna(subset=["R_exact"]), "R_exact")[0],
                        "prints_per_day": scr.groupby("symbol").size() / 10})
    out["diff_1min_minus_exact_c"] = out.R_1min_c - out.R_exact_c
    vol = st.groupby("symbol")[["t_volume", "t_volume_side_N"]].sum()
    out["hidden_share_of_volume"] = vol.t_volume_side_N / vol.t_volume
    pooled = {c: mean_se_t(per_name(scr, c)[1])[:3] for c in ("R_exact", "R_1min")}
    checks = {
        "pooled_R_exact_c": pooled["R_exact"][0], "pooled_R_exact_t": pooled["R_exact"][2],
        "pooled_R_1min_c": pooled["R_1min"][0],
        "pooled_sim_plus_tick_c": float(sim.mean()),
        "max_abs_1min_vs_exact_c": float(out.diff_1min_minus_exact_c.abs().max()),
        "check_1min_within_0.2c": bool(out.diff_1min_minus_exact_c.abs().max() <= 0.2),
        "check_R_close_to_sim_plus_tick": bool(abs(pooled["R_exact"][0] - sim.mean()) <= 0.3),
        "hidden_share_of_volume_pooled": float(vol.t_volume_side_N.sum() / vol.t_volume.sum()),
    }
    log.info("\n%s", out.round(3).to_string())
    log.info("%s", json.dumps(checks, indent=1))
    out.to_csv(RES / "step0_per_name.csv")
    REP.mkdir(parents=True, exist_ok=True)
    sp = REP / "summary.json"
    summ = json.loads(sp.read_text()) if sp.exists() else {}
    summ["step0"] = {"checks": checks, "per_name": out.round(4).to_dict(orient="index")}
    sp.write_text(json.dumps(summ, indent=1, default=float))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    x = np.arange(len(out))
    ax.bar(x - 0.27, out.R_exact_c, 0.27, color=BLUE, label="realised spread, exact mid at +120 s")
    ax.bar(x, out.R_1min_c, 0.27, color=ORANGE, label="realised spread, one-minute mid (screen proxy)")
    ax.bar(x + 0.27, out.sim_inside_gross_plus_tick_c, 0.27, color=GREEN, label="simulated inside-quote gross + 1 tick")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, out.index)
    ax.set_ylabel("cents per share")
    ax.set_title("What a resting order at the touch keeps after 2 minutes")
    ax.legend(fontsize=7, loc="lower left")
    ax = axes[1]
    ax.scatter(out.R_exact_c, out.R_1min_c, color=BLUE)
    for s, r in out.iterrows():
        ax.annotate(s, (r.R_exact_c, r.R_1min_c), fontsize=7, xytext=(3, 3), textcoords="offset points")
    lim = [min(out.R_exact_c.min(), out.R_1min_c.min()) - 0.2, max(out.R_exact_c.max(), out.R_1min_c.max()) + 0.2]
    ax.plot(lim, lim, color=INK2, lw=0.8)
    ax.fill_between(lim, [v - 0.2 for v in lim], [v + 0.2 for v in lim], color=GREEN, alpha=0.1, label="within 0.2 c")
    ax.set_xlabel("exact, cents")
    ax.set_ylabel("one-minute proxy, cents")
    ax.set_title("Does the cheap proxy agree with the exact measure?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, REP / "figs", "S0_calibration")


if __name__ == "__main__":
    main()
