"""R5-C: ahead of the rebalancers. Hold the index on days when 60/40 funds must buy stocks.

    .venv-arm\\Scripts\\python experiments/r5c_rebalancing_pressure/analysis.py dev    (C0 + C1; rows to 2023-03-17)
    .venv-arm\\Scripts\\python experiments/r5c_rebalancing_pressure/analysis.py test   (C2; needs a committed PREREG.md)

Input: data/r5/daily.parquet. Output: report/summary.json, report/figs/*.png, results/analysis.log.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import timing as T  # noqa: E402
from common.style import BLUE, ORANGE, GREEN, RED, INK2, VIOLET, plt, save, setup_logging  # noqa: E402

REP, RES = HERE / "report", HERE / "results"
FIG = REP / "figs"
DEV0, DEV1 = "1997-09-10", "2023-03-17"
TEST0, TEST1 = "2023-03-20", "2026-11-25"
DELTAS = np.round(np.arange(0, 0.02501, 0.001), 4)
THETAS = (0.10, 0.25, 0.50)
BLOCKS = [("1997-09 to 2002", "1997-09-10", "2002-12-31"), ("2003-07", "2003-01-01", "2007-12-31"),
          ("2008-12", "2008-01-01", "2012-12-31"), ("2013-17", "2013-01-01", "2017-12-31"),
          ("2018 to 2023-03", "2018-01-01", DEV1)]
PAPER = {"b1": (-0.37, 0.11), "b4": (-0.26, 0.07), "sharpe": 1.11, "sharpe_ex_crises": 0.90, "b4_t": -3.8,
         "stock_leg_bp_per_sd": {"Thr": 16, "Cal": 17}}
log = print


# ----------------------------------------------------------------------------- signals
def D(w, rs, rb):
    return w * (1 + rs) / (w * (1 + rs) + (1 - w) * (1 + rb))


def threshold_states(rs, rb, reading="as written"):
    """Returns (w_prev matrix: weight at the previous close for each delta, sig matrix, reset counts)."""
    n, m = len(rs), len(DELTAS)
    w = np.full(m, 0.60)
    wprev = np.zeros((n, m))
    sig = np.zeros((n, m))
    resets = np.zeros(m)
    for t in range(n):
        wprev[t] = w
        dr = D(w, rs[t], rb[t])
        sig[t] = dr - 0.60
        if reading == "as written":
            hit = np.abs(w - 0.60) >= DELTAS
        else:
            hit = np.abs(dr - 0.60) >= DELTAS
        resets += hit & (DELTAS > 0) & (np.abs((w if reading == "as written" else dr) - 0.60) > 0)
        w = np.where(hit, 0.60, dr)
    return wprev, sig, resets


def calendar_states(rs, rb, first_day):
    n = len(rs)
    w = 0.60
    wprev, cal = np.zeros(n), np.zeros(n)
    for t in range(n):
        wprev[t] = w
        dr = D(w, rs[t], rb[t])
        cal[t] = dr - 0.60
        w = 0.60 if first_day[t] else dr
    return wprev, cal


def momentum(rs, rb):
    x = pd.Series(np.log1p(rs) - np.log1p(rb))
    c = x.cumsum()
    parts = [np.sign(c.shift(10) - c.shift(20))]
    for h in (21, 42, 63, 126, 252):
        parts.append(np.sign(c - c.shift(h)))
    return pd.concat(parts, axis=1).mean(axis=1).values


def build(rs, rb, eom_k, reading, align):
    """All signals on one index. rs, rb: Series of daily stock and bond returns (close to close)."""
    idx = rs.index
    first = pd.Series(idx.to_period("M"), index=idx)
    first_day = (first != first.shift(1)).values.copy()
    first_day[0] = False
    wprev, sig, resets = threshold_states(rs.values, rb.values, reading)
    thr = sig.mean(axis=1)
    cwp, cal = calendar_states(rs.values, rb.values, first_day)
    k = eom_k.reindex(idx).values
    if align == "as written":
        wk4 = (k <= 4).astype(float)
        firstterm = first_day
    else:
        wk4 = ((k >= 1) & (k <= 5)).astype(float)
        firstterm = (k == 0)
    cal_s = pd.Series(cal, index=idx)
    calmod = np.where(wk4 == 1, np.sign(-cal), np.where(firstterm, np.sign(cal_s.shift(4).values), 0.0))
    calmod = np.nan_to_num(calmod)
    w = 0.5 * (-thr / 0.015 + calmod)
    f = pd.DataFrame({"rs": rs, "rb": rb, "thr": thr, "cal": cal, "wk4": wk4, "calmod": calmod, "w": w,
                      "mom": momentum(rs.values, rb.values), "first_day": first_day}, index=idx)
    yrs = len(idx) / 252
    counts = {f"{dl:.3f}": float(resets[i] / yrs) for i, dl in enumerate(DELTAS)}
    return f, {"wprev": wprev, "cwprev": cwp}, counts


def l15_weight(state, f, rs15, rb15, align):
    """Weight w_t at L15: today's drift uses the 15:50 returns from the previous close-based states."""
    wprev, cwp = state["wprev"], state["cwprev"]
    sig = D(wprev, rs15[:, None], rb15[:, None]) - 0.60
    thr = sig.mean(axis=1)
    cal = D(cwp, rs15, rb15) - 0.60
    calc = f.cal.values
    calmod = np.where(f.wk4.values == 1, np.sign(-cal),
                      np.where(f.calmod.values != 0, f.calmod.values, 0.0))      # first-day term uses Cal_{t-4}
    return pd.Series(0.5 * (-thr / 0.015 + np.nan_to_num(calmod)), index=f.index), thr, cal, calc


# ----------------------------------------------------------------------------- C0
def regress(f, y):
    X = np.column_stack([f.thr, f.cal, f.wk4, f.cal * f.wk4, f.mom, f.rs - f.rb])
    b, se = T.ols_hc(y.values, X)
    names = ["a", "b1_thr", "b2_cal", "b3_wk4", "b4_cal_wk4", "b5_mom", "b6_lag"]
    return {n: [float(b[i]), float(se[i]), float(b[i] / se[i])] for i, n in enumerate(names)}


def paper_strategy(f, rf=None):
    z = (f.w.shift(1) * (f.rs - f.rb)).dropna()
    ann = z.mean() * 252
    vol = z.std() * np.sqrt(252)
    return z, {"ann_return": float(ann), "ann_vol": float(vol), "sharpe": float(ann / vol), "days": int(len(z))}


def drop_crises(z):
    m = ~(((z.index >= "2008-09-01") & (z.index <= "2009-03-31")) | ((z.index >= "2020-03-01") & (z.index <= "2020-03-31")))
    return z[m]


def c0(d):
    rs, rb = d.mkt, d.tsy10
    start = "1962-01-02"
    rs, rb = rs.loc[start:DEV1].fillna(0), rb.loc[start:DEV1].fillna(0)
    out = {"readings": {}}
    for reading in ("as written", "reset on breach day"):
        f, _, counts = build(rs, rb, d.eom_k, reading, "as written")
        c = {k: counts[k] for k in ("0.011", "0.025")}
        out["readings"][reading] = c
    # choose the reading on the counts only: closest to 12 and 4 a year
    # "far off" (fixed before looking at any return): outside 8-16 a year at 1.1% or outside 2.5-6 at 2.5%
    aw = out["readings"]["as written"]
    far = not (8 <= aw["0.011"] <= 16 and 2.5 <= aw["0.025"] <= 6)
    reading = "reset on breach day" if far else "as written"
    out["reading"] = reading
    res = {}
    for align in ("as written", "one day earlier"):
        f, _, _ = build(rs, rb, d.eom_k, reading, align)
        y = (f.rs - f.rb).shift(-1)
        for per, (a, b) in {"1997-09-10..2023-03-17": (DEV0, DEV1), "1972..1997-09-09": ("1972-01-03", "1997-09-09")}.items():
            g = f.loc[a:b]
            res.setdefault(align, {})[per] = {"reg": regress(g.iloc[:-1], y.loc[g.index][:-1])}
            z, ps = paper_strategy(f.loc[:b])
            z = z.loc[a:b]
            ps = {"ann_return": float(z.mean() * 252), "ann_vol": float(z.std() * np.sqrt(252)),
                  "sharpe": float(z.mean() / z.std() * np.sqrt(252))}
            zc = drop_crises(z)
            ps["sharpe_ex_crises"] = float(zc.mean() / zc.std() * np.sqrt(252))
            res[align][per]["paper_strategy"] = ps
            ys = (f.rs - d.rf.reindex(f.index).fillna(0)).shift(-1)
            st = regress(g.iloc[:-1], ys.loc[g.index][:-1])
            sd_thr = g.thr.std()
            sd_cal4 = g.cal[g.wk4 == 1].std()
            res[align][per]["stock_leg_bp_per_sd"] = {"Thr": float(st["b1_thr"][0] * sd_thr * 1e4),
                                                      "Cal_in_wk4": float((st["b2_cal"][0] + st["b4_cal_wk4"][0]) * sd_cal4 * 1e4),
                                                      "b1_t": st["b1_thr"][2], "b4_t": st["b4_cal_wk4"][2]}
    out["by_alignment"] = res
    key = "1997-09-10..2023-03-17"
    align = min(res, key=lambda a: abs(res[a][key]["reg"]["b4_cal_wk4"][2] - PAPER["b4_t"]))
    out["alignment"] = align
    r = res[align][key]
    out["paper"] = PAPER
    out["gate"] = {"b1_t": r["reg"]["b1_thr"][2], "b4_t": r["reg"]["b4_cal_wk4"][2],
                   "sharpe": r["paper_strategy"]["sharpe"],
                   "pass": r["reg"]["b1_thr"][0] < 0 and r["reg"]["b1_thr"][2] <= -2.5 and r["reg"]["b4_cal_wk4"][0] < 0
                   and r["reg"]["b4_cal_wk4"][2] <= -2.5 and r["paper_strategy"]["sharpe"] >= 0.6}
    return out


# ----------------------------------------------------------------------------- C1
def r5a_signal(r):
    r = r.fillna(0)
    return -(4 * r + 3 * r.shift(1) + 2 * r.shift(2) + r.shift(3)) / 10


def c1(d, reading, align):
    rs, rb = d.mkt.loc["1990-01-02":DEV1].fillna(0), d.tsy10.loc["1990-01-02":DEV1].fillna(0)
    f, _, _ = build(rs, rb, d.eom_k, reading, align)
    idx = f.loc[DEV0:DEV1].index
    rf = d.rf.loc[idx]
    cst = T.research_cost(idx)
    S = r5a_signal(d.mkt.loc[:DEV1]).reindex(idx)
    out = {}
    for th in THETAS:
        pos = (f.w >= th).astype(float).loc[idx]
        df = T.run(pos, rs.loc[idx], costs=cst, rf=rf)
        st = T.stats(df, bench=rs.loc[idx])
        bl = T.blocks(df, BLOCKS)
        sub = df[~(((df.index >= "2008-09-01") & (df.index <= "2009-03-31")) | ((df.index >= "2020-03-01") & (df.index <= "2020-03-31")))]
        bb, se = T.ols_nw(sub.r.values, sub.w.values)
        ex_t = float(bb[1] / se[1])
        yj = rs.shift(-1).loc[idx]
        bj, sej = T.ols_nw(yj.values, np.column_stack([f.w.loc[idx].values, S.values]))
        dfi = T.run(pos, rs.loc[idx], costs=cst, rf=rf, idle=rf)
        sti = T.stats(dfi, bench=rs.loc[idx])
        gate = {"a": st["net_mean_per_invested_day_bp"] > 0 and st["mean_gross_per_rt_bp"] >= 15,
                "b": st["on_minus_off_bp"] > 0 and st["on_minus_off_t"] >= 2.5,
                "c": st["alpha_ann"] > 0 and st["alpha_t"] >= 2.5,
                "d": sum(v["alpha_ann"] > 0 for v in bl.values()) >= 4,
                "e": ex_t >= 1.5,
                "f": bj[1] > 0 and bj[1] / sej[1] >= 2.0}
        gate["all"] = all(gate.values())
        out[f"{th:.2f}"] = {"L0": st, "L1": T.stats(T.run(pos.shift(1).fillna(0), rs.loc[idx], costs=cst, rf=rf), bench=rs.loc[idx]),
                            "blocks_alpha": {k: (v["alpha_ann"], v["alpha_t"]) for k, v in bl.items()},
                            "on_minus_off_ex_crises_t": ex_t,
                            "joint_with_S": {"coef_w_bp": float(bj[1] * 1e4), "t_w": float(bj[1] / sej[1]),
                                             "coef_S": float(bj[2]), "t_S": float(bj[2] / sej[2])},
                            "info_idle_in_bills": {"alpha_ann": sti["alpha_ann"], "alpha_t": sti["alpha_t"]},
                            "components": T.components(df), "gate": gate}
    passing = [k for k in out if out[k]["gate"]["all"]]
    frozen = max(passing, key=lambda k: (round(out[k]["L0"]["alpha_t"], 6), float(k))) if passing else None
    only_f = [k for k in out if not out[k]["gate"]["all"] and all(v for kk, v in out[k]["gate"].items() if kk not in ("f", "all"))]
    corr = float(np.corrcoef(f.w.loc[idx], S)[0, 1])
    return {"thresholds": out, "passing": passing, "frozen": frozen, "only_f_fails": only_f,
            "corr_w_S": corr}, f


def main():
    global log
    stage = sys.argv[1]
    RES.mkdir(parents=True, exist_ok=True)
    log = setup_logging(RES / "analysis.log", "r5c").info
    d_all = pd.read_parquet("data/r5/daily.parquet")
    sp = REP / "summary.json"
    summ = json.loads(sp.read_text()) if sp.exists() else {}
    if stage == "dev":
        for need in ("r5b_month_end_treasuries/PREREG.md",):
            p = HERE.parent / need
            if not subprocess.run(["git", "log", "--format=%H", "--", str(p)], capture_output=True, text=True).stdout.strip():
                raise SystemExit(f"{need} not committed: R5-C may not read 2019-2023 yet")
        d = d_all.loc[:DEV1]
        summ["C0"] = c0(d)
        log(json.dumps(summ["C0"]["gate"], default=lambda x: x.item() if hasattr(x, "item") else str(x)))
        log(f"reading {summ['C0']['reading']} counts {summ['C0']['readings']} align {summ['C0']['alignment']}")
        c1o, f = c1(d, summ["C0"]["reading"], summ["C0"]["alignment"])
        summ["C1"] = c1o
        summ["configurations_examined"] = 2 + 2 + len(THETAS)
        log(json.dumps({k: v["gate"] for k, v in c1o["thresholds"].items()}, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
        log(f"frozen {c1o['frozen']}")
        if not summ["C0"]["gate"]["pass"]:
            summ["decision"] = "STOP at C0"
        elif not c1o["passing"]:
            summ["decision"] = "STOP at C1"
        figs_dev(d, f, summ)
        summ["stage_done"] = "dev"
    elif stage == "test":
        pre = HERE / "PREREG.md"
        tracked = subprocess.run(["git", "log", "--format=%H", "--", str(pre)], capture_output=True, text=True).stdout.split()
        if not pre.exists() or not tracked:
            raise SystemExit("PREREG.md is not committed: refusing to read test rows")
        summ["prereg_commit"] = tracked[-1]
        summ["C2"] = test(d_all, summ)
        summ["decision"] = summ["C2"]["verdict"]
        summ["stage_done"] = "test"
    elif stage == "info":
        th = max(summ["C1"]["thresholds"], key=lambda k: summ["C1"]["thresholds"][k]["L0"]["alpha_t"])
        summ["info_theta"] = th
        out = test(d_all, summ)
        out["note"] = "information only, after the C0 stop; not a test"
        summ["info_after_stop"] = out
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(summ, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def figs_dev(d, f, summ):
    g = f.loc[DEV0:DEV1]
    fig, axs = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    axs[0].plot(g.thr * 100, color=BLUE, lw=.6)
    axs[0].set_ylabel("Thr, % points")
    axs[0].set_title("Threshold signal: average drift of 26 threshold-rebalanced 60/40 portfolios above 60%")
    axs[1].plot(g.cal * 100, color=ORANGE, lw=.6)
    axs[1].set_ylabel("Cal, % points")
    axs[1].set_title("Calendar signal: drift of a 60/40 portfolio since the start of the month")
    save(fig, FIG, "C_signals")
    # calendar profile: stock-minus-bond by day relative to month-end, split by sign of Cal five days before
    calendar_fig(g, "C_calendar_dev", "development 1997-09 to 2023-03 (market minus 10-yr zero)")


def calendar_fig(g, name, title, extra=None):
    mon = pd.Series(g.index.to_period("M"))
    ends = np.where((mon != mon.shift(-1)).values)[0][:-1]          # last trading day of each complete month
    y = (g.rs - g.rb).values
    cal = g.cal.values
    prof = {"Cal > 0 (stocks ran ahead: funds must sell)": {}, "Cal < 0 (stocks lagged: funds must buy)": {}}
    for j in range(-8, 6):
        ii = ends + j
        ok = (ii >= 0) & (ii < len(g)) & (ends - 5 >= 0)
        sgn = cal[ends[ok] - 5]
        for lab, m in zip(prof, (sgn > 0, sgn < 0)):
            v = y[ii[ok]][m]
            prof[lab][j] = (v.mean(), v.std(ddof=1) / np.sqrt(len(v)))
    fig, ax = plt.subplots(figsize=(10, 4))
    for (lab, p), c, off in zip(prof.items(), (RED, GREEN), (-.18, .18)):
        js = sorted(p)
        ax.bar(np.array(js) + off, [p[j][0] * 1e4 for j in js], .36, yerr=[1.96 * p[j][1] * 1e4 for j in js],
               color=c, label=lab, capsize=2, ecolor=INK2)
    ax.axhline(0, color=INK2, lw=.8)
    ax.axvline(.5, color=INK2, ls="--", lw=1)
    ax.set_xlabel("trading day relative to month-end (0 = last day)")
    ax.set_ylabel("mean stock-minus-bond return, bp")
    ax.set_title(title)
    ax.legend(fontsize=8)
    save(fig, FIG, name)
    return prof


# ----------------------------------------------------------------------------- C2
def test(d, summ):
    reading, align = summ["C0"]["reading"], summ["C0"]["alignment"]
    theta = float(summ["C1"]["frozen"] or summ.get("info_theta"))
    # inputs: market and 10-yr zero to April 2018, SPY and IEF from May 2018
    rs = pd.concat([d.mkt.loc["1990-01-02":"2018-04-30"], d.spy_tr.loc["2018-05-01":TEST1]]).fillna(0)
    rb = pd.concat([d.tsy10.loc["1990-01-02":"2018-04-30"], d.ief_tr.loc["2018-05-01":TEST1]]).fillna(0)
    f, state, _ = build(rs, rb, d.eom_k, reading, align)
    idx = d.loc[TEST0:TEST1].index
    rs15 = ((d.spy_1550 + d.spy_div.fillna(0)) / d.spy_c.shift(1) - 1).reindex(f.index).fillna(0).values
    rb15 = ((d.ief_1550 + d.ief_div.fillna(0)) / d.ief_c.shift(1) - 1).reindex(f.index).fillna(0).values
    w15, thr15, cal15, _ = l15_weight(state, f, rs15, rb15, align)
    rf = d.rf.loc[idx].fillna(d.dtb3.ffill().loc[idx] / 100 / 252)
    spy, ief = d.spy_tr.loc[idx].fillna(0), d.ief_tr.loc[idx].fillna(0)
    out = {"theta": theta, "reading": reading, "alignment": align}
    # item 1: paper strategy at L15
    z = (w15.shift(1) * (rs - rb)).loc[idx].dropna()
    m, t = T.nw_mean(z.values)
    out["paper_strategy_L15"] = {"mean_bp": m * 1e4, "t": t, "ann_return": float(z.mean() * 252),
                                 "sharpe": float(z.mean() / z.std() * np.sqrt(252))}
    z0 = (f.w.shift(1) * (rs - rb)).loc[idx].dropna()
    out["paper_strategy_L0"] = {"mean_bp": float(z0.mean() * 1e4), "t": T.nw_mean(z0.values)[1]}
    # regression in the test period (L0 signals; for the coefficient plot)
    y = (f.rs - f.rb).shift(-1)
    g = f.loc[idx]
    out["regression_test"] = regress(g.iloc[:-1], y.loc[g.index][:-1])
    runs = {}
    for lm, w in (("L15", w15), ("L0", f.w), ("L1", f.w.shift(1))):
        pos = (w >= theta).astype(float).loc[idx]
        df = T.run(pos, spy, costs=T.research_cost(idx), rf=rf)
        out[lm] = T.stats(df)
        runs[lm] = df
    df = runs["L15"]
    st = out["L15"]
    st2 = T.stats(T.run((w15 >= theta).astype(float).loc[idx], spy, costs=T.research_cost(idx), mult=2.0, rf=rf))
    sub = df.drop(df.loc["2025-04-01":"2025-04-30"].index)
    bb, se = T.ols_nw(sub.r.values, sub.w.values)
    yrs = {int(yy): float((1 + gg.R).prod() - 1) for yy, gg in df.groupby(df.index.year)}
    full_years = {k: v for k, v in yrs.items() if k in (2023, 2024, 2025, 2026)}
    pos15 = (w15 >= theta).astype(float).loc[idx]
    pl = T.placebo(pos15, spy, lambda x: float((1 + x.R).prod() - 1), costs=T.research_cost(idx))
    real = float((1 + df.R).prod() - 1)
    ret = T.run(pos15, spy, costs=T.retail_cost(d.spy_c.loc[idx].ffill(), V=2500.0), rf=rf)
    reti = T.run(pos15, spy, costs=T.retail_cost(d.spy_c.loc[idx].ffill(), V=2500.0), rf=rf, idle=d.bil_tr.loc[idx].fillna(0))
    items = {"1": m > 0 and t >= 1.65,
             "2": st["net_mean_per_invested_day_bp"] > 0 and st.get("on_minus_off_bp", -1) > 0 and st.get("on_minus_off_t", 0) >= 1.65 and st["alpha_ann"] > 0,
             "3": st["mean_gross_per_rt_bp"] >= 15,
             "4": st2["alpha_ann"] > 0 and bb[1] > 0 and sum(v > 0 for v in full_years.values()) >= 3,
             "5": real > float(np.percentile(pl, 95)),
             "6": float(2500 * ((1 + ret.R).prod() - 1)) > 0,
             "7": T.max_dd(ret.R)[0] >= -0.25}
    out.update(costs_doubled=st2, on_minus_off_ex_apr2025=[float(bb[1] * 1e4), float(bb[1] / se[1])], calendar_years=yrs,
               placebo={"real_total": real, "p95": float(np.percentile(pl, 95)), "rank_pct": float((pl < real).mean())},
               retail={"profit_usd": float(2500 * ((1 + ret.R).prod() - 1)), "max_dd": T.max_dd(ret.R)[0],
                       "stats": T.stats(ret), "with_idle_in_BIL_profit_usd": float(2500 * ((1 + reti.R).prod() - 1)),
                       "entries_day_after_exit": T.next_day_after_exit(ret)},
               components=T.components(df), items=items)
    if not items["1"]:
        out["verdict"] = "FAIL at item 1"
    elif not (items["2"] and items["3"]):
        out["verdict"] = "FAIL at item " + ",".join(i for i in "23" if not items[i])
    elif all(items.values()):
        out["verdict"] = "PASS"
    else:
        out["verdict"] = "FAIL at item " + ",".join(i for i, v in items.items() if not v)
    # bond leg (information): hold IEF when w <= -theta
    posb = (w15 <= -theta).astype(float).loc[idx]
    out["bond_leg_info"] = T.stats(T.run(posb, ief, costs=T.research_cost(idx), rf=rf))
    # overlap with R5-A's signal
    tr, r15 = d.spy_tr, (d.spy_1550 + d.spy_div.fillna(0)) / d.spy_c.shift(1) - 1
    S = -(4 * r15.fillna(0) + 3 * tr.fillna(0).shift(1) + 2 * tr.fillna(0).shift(2) + tr.fillna(0).shift(3)) / 10
    S = S.reindex(idx)
    yj = spy.shift(-1)
    bj, sej = T.ols_nw(yj.values, np.column_stack([w15.loc[idx].values, S.values]))
    out["overlap"] = {"corr_w_S": float(np.corrcoef(w15.loc[idx], S)[0, 1]), "joint_coef_w_bp": float(bj[1] * 1e4),
                      "joint_t_w": float(bj[1] / sej[1]), "joint_t_S": float(bj[2] / sej[2])}
    figs_test(d, f, w15, idx, runs, pl, out, summ, S)
    return out


def figs_test(d, f, w15, idx, runs, pl, out, summ, S):
    # coefficients
    dev = summ["C0"]["by_alignment"][summ["C0"]["alignment"]]
    rows = [("1972-1997", dev["1972..1997-09-09"]["reg"]), ("1997-2023 (dev)", dev["1997-09-10..2023-03-17"]["reg"]),
            ("2023-03 to 2026-11 (test)", out["regression_test"])]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, lab in zip(axs, ("b1_thr", "b4_cal_wk4"), ("b1 (threshold signal)", "b4 (calendar signal x last week)")):
        for i, (n, r) in enumerate(rows):
            ax.errorbar(i, r[key][0], yerr=1.96 * r[key][1], fmt="o", color=[INK2, BLUE, ORANGE][i], capsize=4)
        ax.axhline(0, color=INK2, lw=.8)
        pk = "b1" if key == "b1_thr" else "b4"
        ax.axhline(PAPER[pk][0], color=RED, ls="--", lw=1, label="paper")
        ax.set_xticks(range(3), [r[0] for r in rows], rotation=15, fontsize=8)
        ax.set_title(lab)
        ax.legend(fontsize=8)
    fig.suptitle("Next-day stock-minus-bond return on the rebalancing signals (95% intervals)")
    save(fig, FIG, "C_coef")
    # signals over the whole span
    g = f.loc[DEV0:]
    fig, axs = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    axs[0].plot(g.thr * 100, color=BLUE, lw=.6)
    axs[1].plot(g.cal * 100, color=ORANGE, lw=.6)
    for ax in axs:
        ax.axvspan(pd.Timestamp(TEST0), pd.Timestamp(TEST1), color=INK2, alpha=.12)
    axs[0].set_ylabel("Thr, % pts")
    axs[1].set_ylabel("Cal, % pts")
    axs[0].set_title("Rebalancing signals (test period shaded)")
    save(fig, FIG, "C_signals")
    # profile in bins of w
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (lab, w, y) in zip(axs, (("development 1997-2023 (market)", f.w.loc[DEV0:DEV1], f.rs.shift(-1).loc[DEV0:DEV1]),
                                     ("test 2023-2026 (SPY, L15)", w15.loc[idx], d.spy_tr.shift(-1).loc[idx]))):
        j = pd.DataFrame({"w": w, "y": y}).dropna()
        j["bin"] = pd.qcut(j.w.rank(method="first"), 10, labels=False)
        q = j.groupby("bin").agg(w=("w", "mean"), m=("y", "mean"), se=("y", lambda x: x.std() / np.sqrt(len(x))))
        ax.errorbar(q.w, q.m * 1e4, yerr=1.96 * q.se * 1e4, fmt="o", color=BLUE, capsize=3)
        ax.axhline(0, color=INK2, lw=.8)
        ax.axvline(out["theta"], color=GREEN, ls="--", lw=1, label=f"threshold {out['theta']}")
        ax.set_xlabel("strategy weight w (positive: funds must buy stocks)")
        ax.set_ylabel("next-day stock return, bp")
        ax.set_title(lab)
        ax.legend(fontsize=8)
    save(fig, FIG, "C_profile")
    gt = f.loc[idx]
    out["calendar_test"] = {k: {j: [float(v[0]), float(v[1])] for j, v in p.items()} for k, p in
                            calendar_fig(gt, "C_calendar_test", "test 2023-03 to 2026-11 (SPY minus IEF)").items()}
    # equity, timing
    df = runs["L15"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot((1 + df.R).cumprod(), color=BLUE, label="rule, SPY, L15, net")
    ax.plot((1 + df.r).cumprod(), color=INK2, lw=1.2, label="SPY buy and hold")
    ax.fill_between(df.index, .9, .93, where=(df.w > 0).values, color=GREEN, step="mid", label="invested days")
    ax.legend(fontsize=8)
    ax.set_title("Test period: growth of $1")
    save(fig, FIG, "C_equity")
    fig, ax = plt.subplots(figsize=(10, 4))
    for lm, c in (("L0", GREEN), ("L15", BLUE), ("L1", ORANGE)):
        ax.plot((1 + runs[lm].R).cumprod(), color=c, label=f"{lm}: total {out[lm]['total_net']:+.1%}, alpha t {out[lm]['alpha_t']:.2f}")
    ax.legend(fontsize=8)
    ax.set_title("Signal timing, test period")
    save(fig, FIG, "C_timing")
    c = out["components"]
    fig, ax = plt.subplots(figsize=(7, 4))
    keys = ["ordinary", "timing", "costs", "net"]
    vals = [c[k] * 100 for k in keys]
    ax.bar(keys, vals, color=[INK2, BLUE, RED, GREEN])
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:+.1f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax.axhline(0, color=INK2, lw=.8)
    ax.set_title("Where the rule's return came from (test, L15)")
    save(fig, FIG, "C_components")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(pl * 100, bins=30, color=INK2, alpha=.7, label="200 shifted placebos")
    ax.axvline(out["placebo"]["real_total"] * 100, color=BLUE, lw=2.5, label="the rule")
    ax.axvline(out["placebo"]["p95"] * 100, color=RED, ls="--", lw=1.5, label="95th percentile")
    ax.legend(fontsize=8)
    ax.set_xlabel("total net return over the test, %")
    save(fig, FIG, "C_placebo")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(S * 100, w15.loc[idx], s=5, color=BLUE, alpha=.5)
    ax.set_xlabel("R5-A signal S (week-weighted fall), %")
    ax.set_ylabel("R5-C weight w")
    ax.set_title(f"Overlap with the rubber band (test): corr {out['overlap']['corr_w_S']:.2f}")
    save(fig, FIG, "C_overlap")


if __name__ == "__main__":
    main()
