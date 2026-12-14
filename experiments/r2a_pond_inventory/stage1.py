"""R2-A Stage 1: the inventory simulator on the development data ($0), the gate, and the freeze.

    .venv-arm\\Scripts\\python experiments/r2a_pond_inventory/stage1.py --workers 3

1. Reproduction check (E2's +7.18 c at 120 s within 0.1 c).
2. 32 variants x rivals {none, empirical, double} on 8 names x 10 days.
3. Gate: some variant under rivals=empirical, 0.5 s, base costs has mean > 0, median >= 0 per
   name-day and stays > 0 with the rebate at 0.
4. Frozen variant (highest day-clustered t) + its filter=none twin; sensitivities.
Writes results/stage1_*.csv, figures A1_*, the stage1 block of report/summary.json.
Progress: results/stage1.log.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "e1_quote_depth"))
from common.style import (BLUE, GREEN, INK, INK2, ORANGE, PALETTE, RED, VIOLET, YELLOW, plt, save,  # noqa: E402
                          setup_logging)
import r2alib as L  # noqa: E402
import sim as S  # noqa: E402

RES, REP = HERE / "results", HERE / "report"
FIG = REP / "figs"
HAWKES_BETAS = (1 / 30, 1 / 300, 1 / 3000)
COMPONENTS = ["spread_captured", "rebate", "fees", "intraday_move", "overnight_move", "eod_exit_cost", "eos_exit_cost"]


# ------------------------------------------------------------------ inputs
def hawkes_events(d: S.DayData):
    m = (d.et == 0) | (d.et == 1)
    t, c = d.t[m], (d.et[m] == 1).astype(np.int64)        # 0 = buyer-initiated, 1 = seller-initiated
    df = pd.DataFrame({"t": t, "c": c}).drop_duplicates()   # same-timestamp prints of one side merged
    return df.t.to_numpy(float), df.c.to_numpy(np.int64)


def hawkes_filter(days, log=None, every=5.0):
    """Set d.hawkes_off for days k >= 2 from a 2-type model fitted on days 0..k-1."""
    from minihawks.hawkes import MultiScaleHawkes
    from minihawks.hawkes.cache import cached_fit
    info = []
    for k, d in enumerate(days):
        if k < 2:
            d.hawkes_off = None
            continue
        ts, cs = [], []
        off = 0.0
        for j in range(k):
            t, c = hawkes_events(days[j])
            ts.append(t + off)
            cs.append(c)
            off += days[j].t_end
        t, c = np.concatenate(ts), np.concatenate(cs)
        m = MultiScaleHawkes(2, betas=HAWKES_BETAS)
        cached_fit(m, t, c, T=off)

        def score(dd):
            tt, cc = hawkes_events(dd)
            g = np.arange(0.0, dd.t_end, every)
            if not len(tt):
                return g, np.zeros(len(g))
            Sx = m.states_at(tt, cc, g)
            e = m.expected_counts(Sx, 1800.0)
            return g, e[:, 1] - e[:, 0]
        train = np.concatenate([np.abs(score(days[j])[1]) for j in range(k)])
        thr = float(np.quantile(train, 0.7))
        _, x = score(d)
        d.hawkes_off = x > thr
        info.append({"date": d.date, "threshold": thr, "share_off": float(d.hawkes_off.mean()),
                     "branching": float(m.branching_ratio())})
    return info


def prepare_all(names, log, root=L.CACHE, mbo_root=str(L.MBO), nbbo_dir=str(L.NBBO_DIR), tag="dev"):
    path = RES / f"days_{tag}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    out, hinfo = {}, {}
    for sym in names:
        dl = L.dates(sym, root)
        days = [S.prepare_day(sym, d, root, mbo_root, nbbo_dir) for d in dl]
        hinfo[sym] = hawkes_filter(days)
        out[sym] = days
        log.info("%s: %d days prepared; hawkes share dark %s", sym, len(days),
                 [round(x["share_off"], 2) for x in hinfo[sym]])
    path.write_bytes(pickle.dumps(out))
    (RES / f"hawkes_filter_{tag}.json").write_text(json.dumps(hinfo, indent=1))
    return out


def rival_inputs(names, km_path=RES / "km_curves.pkl", census=RES / "stage0c_by_name.csv"):
    km = pickle.loads(Path(km_path).read_bytes())
    c = pd.read_csv(census).set_index("symbol")
    out = {}
    for sym in names:
        tt, s, n = km.get(sym, (np.array([]), np.array([]), 0))
        curve = (tt, s) if n >= 30 else km["pooled"][:2]
        size = c.loc[sym, "median_size"] if sym in c.index and np.isfinite(c.loc[sym, "median_size"]) else 100
        out[sym] = (curve, int(max(size, 1)))
    return out


# ------------------------------------------------------------------ running
def run_one(args):
    sym, days, cfg_kw, rival = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = S.Config(**cfg_kw)
    curve, size = rival
    r, f = S.Sim(cfg, curve, size).run(days)
    r["symbol"] = sym
    for k, v in cfg_kw.items():
        r[k] = v
    r["variant"] = cfg.name()
    return r, f.assign(symbol=sym, variant=cfg.name(), rivals=cfg.rivals)


def run_grid(all_days, rivals, cfgs, workers, keep_fills=False):
    jobs = [(sym, days, kw, rivals[sym]) for kw in cfgs for sym, days in all_days.items()]
    rows, fills = [], []
    with ProcessPoolExecutor(workers) as ex:
        for r, f in ex.map(run_one, jobs, chunksize=4):
            rows.append(r)
            if keep_fills:
                fills.append(f)
    return pd.concat(rows, ignore_index=True), (pd.concat(fills, ignore_index=True) if fills else None)


def summarise(r):
    """Per variant x rivals: P&L per name-day stats in $ and bp of Q_max notional, components, activity."""
    out = []
    for key, g in r.groupby(["variant", "rivals"], sort=False):
        pnl = g.pnl.to_numpy()
        bp = (g.pnl / g.qmax_notional * 1e4).to_numpy()
        day = g.groupby("date").pnl.sum()          # cluster by day: portfolio P&L per day
        n = len(pnl)
        rec = {"variant": key[0], "rivals": key[1], "name_days": n, "mean": pnl.mean(), "median": float(np.median(pnl)),
               "t_day": float(day.mean() / (day.std(ddof=1) / np.sqrt(len(day)))) if day.std(ddof=1) > 0 else np.nan,
               "se_nameday": pnl.std(ddof=1) / np.sqrt(n), "share_pos": float((pnl > 0).mean()),
               "worst": float(pnl.min()), "mean_bp": bp.mean(), "median_bp": float(np.median(bp)),
               "worst_bp": float(bp.min())}
        for c in COMPONENTS:
            rec[c] = g[c].mean()
        rt = g.round_trip_shares.sum()
        rec.update(fills=g.fills.mean(), bought=g.bought.mean(), sold=g.sold.mean(), moc_shares=g.moc_shares.mean(),
                   round_trip_shares=g.round_trip_shares.mean(),
                   avg_hold_hours=float(g.hold_share_seconds.sum() / max(g.held_shares_closed.sum(), 1) / 3600),
                   share_time_at_cap=g.share_time_at_cap.mean(), messages=g.messages.mean(),
                   orders_per_fill=float(g.messages.sum() / max(g.fills.sum(), 1)),
                   peak_capital=g.peak_capital.max(), avg_capital=float((g.q_end * 0 + g.peak_capital).mean()),
                   spread_per_rt_share=float(g.spread_captured.sum() / max(rt, 1)),
                   cost_per_rt_share=float(-(g.fees.sum()) / max(rt, 1)))
        for k in ("s_ticks", "s_bp", "q_lots", "eod", "filt"):
            rec[k] = g[k].iloc[0]
        out.append(rec)
    return pd.DataFrame(out)


def grid_cfgs(**over):
    cfgs = []
    for (st, sb), ql, eod, filt in itertools.product([(4, 10.0), (10, 25.0)], [1, 3], ["X2", "X3"],
                                                     ["none", "cooloff", "count", "hawkes"]):
        kw = dict(s_ticks=st, s_bp=sb, q_lots=ql, eod=eod, filt=filt)
        kw.update(over)
        cfgs.append(kw)
    return cfgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    log = setup_logging(RES / "stage1.log", "r2a1")
    names = L.DEV_NAMES
    all_days = prepare_all(names, log)
    rivals = rival_inputs(names)
    log.info("rival sizes: %s", {s: v[1] for s, v in rivals.items()})

    # 1. reproduction check
    sys.path.insert(0, str(HERE.parent / "e1_quote_depth"))
    from e1lib import day_clustered, with_markouts
    rows = []
    for sym, days in all_days.items():
        _, f = S.Sim(S.Config(s_ticks=3, s_bp=0, eod="none", repro=True)).run(days)
        for d in days:
            g = f[f.date == d.date][["t", "side", "px", "size"]].reset_index(drop=True)
            day = L.load(sym, d.date)
            g["event_idx"] = np.searchsorted(day["events"].t.to_numpy(), g.t.to_numpy())
            rows.append(with_markouts(g, day).assign(symbol=sym, date=d.date))
    rep = pd.concat(rows)
    repro = day_clustered(rep.dropna(subset=["net_120"]), "net_120")[0] * 100
    log.info("REPRODUCTION: %.3f c at 120 s (E2: 7.18), %d fills (E2: 3524)", repro, len(rep))
    if abs(repro - 7.18) > 0.1:
        raise SystemExit("reproduction check failed")

    # 2. the grid
    cfgs = [dict(kw, rivals=rv, seed=11) for rv in ("none", "empirical", "double") for kw in grid_cfgs()]
    r, _ = run_grid(all_days, rivals, cfgs, a.workers)
    r.to_csv(RES / "stage1_namedays.csv", index=False)
    tab = summarise(r)
    tab.to_csv(RES / "stage1_grid.csv", index=False)
    pd.set_option("display.width", 250)
    log.info("grid (rivals empirical):\n%s", tab[tab.rivals == "empirical"][
        ["variant", "mean", "median", "t_day", "share_pos", "worst", "mean_bp", "spread_captured", "intraday_move",
         "overnight_move", "eod_exit_cost", "fees", "fills", "messages"]].round(2).to_string())

    # 3. gate: rebate-zero rerun of the empirical grid
    r0, _ = run_grid(all_days, rivals, [dict(kw, rivals="empirical", seed=11, rebate=0.0) for kw in grid_cfgs()], a.workers)
    t0 = summarise(r0).set_index("variant")
    emp = tab[tab.rivals == "empirical"].set_index("variant")
    emp["mean_rebate0"] = t0["mean"]
    emp["gate_ok"] = (emp["mean"] > 0) & (emp["median"] >= 0) & (emp["mean_rebate0"] > 0)
    gate = bool(emp.gate_ok.any())
    best = emp.sort_values(["t_day"], ascending=False)
    frozen = best.index[0]
    fz = emp.loc[frozen]
    twin = frozen.rsplit("_", 1)[0] + "_none"
    log.info("GATE: %s; variants passing: %s; best by t: %s (mean %.2f, median %.2f, t %.2f)", gate,
             emp.index[emp.gate_ok].tolist(), frozen, fz["mean"], fz["median"], fz["t_day"])

    # 4. sensitivities for the best variant (reported whether or not the gate passes)
    base_kw = dict(s_ticks=int(fz.s_ticks), s_bp=float(fz.s_bp), q_lots=int(fz.q_lots), eod=fz.eod, filt=fz.filt,
                   rivals="empirical", seed=11)
    sens_cfgs = {"base": base_kw, "rebate_0": dict(base_kw, rebate=0.0), "latency_2s": dict(base_kw, latency=2.0),
                 "comm_min_per_fill": dict(base_kw, comm_per_fill=True), "lot_1000": dict(base_kw, lot_dollars=1000.0),
                 "rivals_none": dict(base_kw, rivals="none"), "rivals_double": dict(base_kw, rivals="double"),
                 "X1_reference": dict(base_kw, eod="X1"), "min_quote_life_30s": dict(base_kw, min_quote_life=30.0),
                 "twin_filter_none": dict(base_kw, filt="none")}
    for sd in (12, 13, 14, 15):
        sens_cfgs[f"seed_{sd}"] = dict(base_kw, seed=sd)
    sens = {}
    for k, kw in sens_cfgs.items():
        rr, ff = run_grid(all_days, rivals, [kw], a.workers, keep_fills=(k == "base"))
        s = summarise(rr).iloc[0].to_dict()
        sens[k] = s
        if k == "base":
            rr.to_csv(RES / "stage1_frozen_namedays.csv", index=False)
            ff.to_csv(RES / "stage1_frozen_fills.csv", index=False)
            base_r, base_f = rr, ff
    st = pd.DataFrame(sens).T
    st.to_csv(RES / "stage1_sensitivity.csv")
    log.info("sensitivities for %s:\n%s", frozen, st[["mean", "median", "t_day", "share_pos", "messages", "orders_per_fill"]].to_string())

    # figures
    fig, ax = plt.subplots(figsize=(13, 5))
    v = tab[tab.rivals == "none"].reset_index(drop=True)
    e = tab[tab.rivals == "empirical"].set_index("variant").loc[v.variant].reset_index()
    x = np.arange(len(v))
    ax.errorbar(x - 0.15, v["mean"], yerr=1.96 * v.se_nameday, fmt="o", color=INK2, ms=4, label="rivals: none")
    ax.errorbar(x + 0.15, e["mean"], yerr=1.96 * e.se_nameday, fmt="o", color=BLUE, ms=5, label="rivals: empirical (counts)")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, [s.replace("_", " ") for s in v.variant], rotation=90, fontsize=6.5)
    ax.set_ylabel("$ per name-day (mean, 95% band)")
    ax.set_title(f"A1. 32 variants on the development data. Gate {'PASSED' if gate else 'FAILED'}")
    ax.legend(fontsize=8)
    save(fig, FIG, "A1_grid")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    comp = [(c, fz[c]) for c in COMPONENTS] + [("net", fz["mean"])]
    cols = [GREEN, "#00b894", YELLOW, RED, VIOLET, ORANGE, INK2, INK]
    ax.bar(range(len(comp)), [c[1] for c in comp], color=cols)
    for i, c in enumerate(comp):
        ax.text(i, c[1], f"{c[1]:+.1f}", ha="center", va="bottom" if c[1] >= 0 else "top", fontsize=8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(comp)), ["spread\ncaptured", "rebate", "fees", "intraday\nprice move", "overnight\nmove",
                                     "end-of-day\nexit", "end-of-sample\nexit", "net"], fontsize=8)
    ax.set_ylabel("$ per name-day")
    ax.set_title(f"A1. Where the money goes: {frozen} (rivals empirical)")
    save(fig, FIG, "A1_pnl_components")

    # inventory paths for 3 typical name-days (median-|P&L| name-days with fills)
    g = base_r[base_r.fills > 0].copy()
    g["dist"] = (g.pnl - g.pnl.median()).abs()
    pick = g.sort_values("dist").head(3)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), sharey=False)
    for ax, (_, row) in zip(axes, pick.iterrows()):
        ff = base_f[(base_f.symbol == row.symbol) & (base_f.date == row.date)].sort_values("t")
        q = row.q_start + np.cumsum(ff.side * ff["size"])
        ax.step(np.r_[0, ff.t / 3600], np.r_[row.q_start, q], where="post", color=BLUE)
        ax.axhline(row.lot * row.q_lots, color=RED, ls="--", lw=1, label="cap")
        ax.set_title(f"{row.symbol} {row.date}: P&L ${row.pnl:+.1f}", fontsize=9)
        ax.set_xlabel("hours after the open")
        ax.set_ylabel("shares held")
        ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, FIG, "A1_inventory_paths")

    sp = REP / "summary.json"
    summ = json.loads(sp.read_text()) if sp.exists() else {}
    summ["stage1"] = {"reproduction_net120_c": repro, "reproduction_fills": int(len(rep)),
                      "table": tab.round(4).to_dict("records"), "gate_passed": gate,
                      "gate_variants": emp.index[emp.gate_ok].tolist(),
                      "best_variant": frozen, "best_twin": twin,
                      "best": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in fz.items()},
                      "sensitivity": st.reset_index().rename(columns={"index": "case"}).round(4).to_dict("records"),
                      "configs_examined": "32 variants x 3 rival settings (+ rebate-0 rerun of the 32 under empirical)"}
    sp.write_text(json.dumps(summ, indent=1, default=str))
    log.info("stage 1 done")


if __name__ == "__main__":
    main()
