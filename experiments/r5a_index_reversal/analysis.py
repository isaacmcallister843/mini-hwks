"""R5-A: the rubber band. Hold the index for a day after a week-weighted fall.

    .venv-arm\\Scripts\\python experiments/r5a_index_reversal/analysis.py dev    (A0 + A1; rows to 2018-12-31 only)
    .venv-arm\\Scripts\\python experiments/r5a_index_reversal/analysis.py test   (A2; refuses without a committed PREREG.md)

Input: data/r5/daily.parquet (Task 0). Output: report/summary.json, report/figs/*.png, results/analysis.log.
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
from common.style import BLUE, ORANGE, GREEN, RED, INK2, VIOLET, GRID, plt, save, setup_logging  # noqa: E402

REP, RES = HERE / "report", HERE / "results"
FIG = REP / "figs"
DEV0, DEV1 = "1999-03-03", "2018-12-31"
TEST0, TEST1 = "2019-01-02", "2026-11-25"
THETAS = (0.005, 0.010, 0.015)
BLOCKS_DEV = [("1999-2003", "1999-03-03", "2003-12-31"), ("2004-08", "2004-01-01", "2008-12-31"),
              ("2009-13", "2009-01-01", "2013-12-31"), ("2014-18", "2014-01-01", "2018-12-31")]
CRISIS_DEV = ("2008-09-01", "2009-03-31")
CRISIS_TEST = ("2020-02-20", "2020-04-30")
log = print


# ----------------------------------------------------------------------------- signal and rules
def wsum(r):
    """4 r_t + 3 r_{t-1} + 2 r_{t-2} + r_{t-3} (NaN-safe: a missing return counts as 0)."""
    r = r.fillna(0.0)
    return 4 * r + 3 * r.shift(1) + 2 * r.shift(2) + r.shift(3)


def signal(r, r_today=None):
    """S_t = -(4 r_t + 3 r_{t-1} + 2 r_{t-2} + r_{t-3}) / 10. ``r_today`` replaces r_t (L15: to 15:50)."""
    r = r.fillna(0.0)
    rt = r if r_today is None else r_today.fillna(0.0)
    return -(4 * rt + 3 * r.shift(1) + 2 * r.shift(2) + r.shift(3)) / 10


def mac5(r):
    """MAC(5) as the spec defines it, with a Newey-West t on the numerator, and VR(5)-1 (= 2x) for the paper."""
    x = r.values
    w = wsum(r).values
    num = x[1:] * w[:-1]
    num = num[np.isfinite(num)][3:]
    m, t = T.nw_mean(num)
    s2 = np.nanvar(x)
    return {"mac5": float(m / (5 * s2)), "t": float(t), "vr5_minus_1": float(2 * m / (5 * s2)),
            "ar1": float(pd.Series(x).autocorr(1)), "days": int(len(num))}


def research(r, S):
    """Research strategy: S_t r_{t+1} (long after falls, short after rises)."""
    z = (S.shift(1) * r).dropna()
    z = z.iloc[4:]
    m, t = T.nw_mean(z.values)
    return {"mean_bp": float(m * 1e4), "t": float(t), "sharpe": float(z.mean() / z.std() * np.sqrt(252)),
            "days": int(len(z))}, z


def rule(S, theta):
    return (S >= theta).astype(float)


def onoff_drop(df, a, b):
    sub = df.drop(df.loc[a:b].index)
    bb, se = T.ols_nw(sub.r.values, sub.w.values)
    return float(bb[1] * 1e4), float(bb[1] / se[1])


def calendar_years(df, min_rt=3):
    out = {}
    for y, g in df.groupby(df.index.year):
        L, _, _ = T.round_trips(g)
        out[int(y)] = {"net": float((1 + g.R).prod() - 1), "round_trips": int(len(L))}
    elig = [v for v in out.values() if v["round_trips"] >= min_rt]
    share = float(np.mean([v["net"] > 0 for v in elig])) if elig else np.nan
    return out, share, len(elig)


# ----------------------------------------------------------------------------- A0
def a0(d):
    out = {}
    for name, col in (("mkt", "mkt"), ("ndx", "ndx")):
        for per, (a, b) in {"1999-03-03..2016-12-30": ("1999-03-03", "2016-12-30"),
                            "1999-03-03..2018-12-31": (DEV0, DEV1),
                            "1962..1999-03-02": ("1962-01-02", "1999-03-02")}.items():
            r = d.loc[:b, col].dropna()
            S = signal(r)
            rr, Sr = r.loc[a:b], S.loc[a:b]
            if len(rr) < 300:
                continue
            res, _ = research(rr, Sr)
            out[f"{name} {per}"] = {**mac5(rr), "research": res}
    out["paper"] = {"S&P 500 after 1999-03-02, research Sharpe": 0.67, "all indexes Sharpe": 0.63,
                    "S&P 500 ETF MAC(5) since 1993 (their Table 3)": -0.087}
    ok = [k for k, v in out.items() if k != "paper" and "1999-03-03..2016" in k and v["mac5"] < 0 and v["t"] <= -2.0
          and v["research"]["sharpe"] >= 0.3]
    out["gate"] = {"series_passing": ok, "pass": bool(ok)}
    return out


# ----------------------------------------------------------------------------- A1
def a1(d):
    dd = d.loc[:DEV1]
    out, runs = {}, {}
    r_all = dd.mkt
    S = signal(r_all)
    Sn = signal(dd.ndx)
    idx = dd.loc[DEV0:DEV1].index
    cst = T.research_cost(idx)
    for th in THETAS:
        k = f"{th:.3f}"
        pos = rule(S, th).loc[idx]
        df = T.run(pos, r_all.loc[idx], costs=cst, rf=dd.rf.loc[idx])
        st = T.stats(df, bench=r_all.loc[idx])
        df1 = T.run(pos.shift(1).fillna(0), r_all.loc[idx], costs=cst, rf=dd.rf.loc[idx])
        bl = T.blocks(df, BLOCKS_DEV)
        ex_on, ex_t = onoff_drop(df, *CRISIS_DEV)
        posn = rule(Sn, th).loc[idx]
        dfn = T.run(posn, dd.ndx.loc[idx], costs=cst, rf=dd.rf.loc[idx])
        stn = T.stats(dfn)
        gate = {"a": st["net_mean_per_invested_day_bp"] > 0 and st["mean_gross_per_rt_bp"] >= 15,
                "b": st["on_minus_off_bp"] > 0 and st["on_minus_off_t"] >= 2.0,
                "c": st["alpha_ann"] > 0 and st["alpha_t"] >= 2.0,
                "d": st["round_trips"] >= 60,
                "e": sum(v["alpha_ann"] > 0 for v in bl.values()) >= 3,
                "f": ex_t >= 1.5,
                "g": stn.get("on_minus_off_bp", -1) > 0}
        gate["all"] = all(gate.values())
        dfi = T.run(pos, r_all.loc[idx], costs=cst, rf=dd.rf.loc[idx], idle=dd.rf.loc[idx])
        sti = T.stats(dfi, bench=r_all.loc[idx])
        out_info = {"alpha_ann": sti["alpha_ann"], "alpha_t": sti["alpha_t"], "sharpe": sti["sharpe"],
                    "note": "information only: idle cash earns the bill rate; does not enter the gate"}
        out[k] = {"info_idle_in_bills": out_info, "L0": st, "L1": T.stats(df1, bench=r_all.loc[idx]), "blocks_alpha": {b: (v["alpha_ann"], v["alpha_t"]) for b, v in bl.items()},
                  "on_minus_off_ex_crisis": [ex_on, ex_t], "ndx_L0": stn, "components": T.components(df), "gate": gate,
                  "vix_split": vix_split(df, dd.vix.loc[idx])}
        runs[k] = df
    passing = [k for k in out if out[k]["gate"]["all"]]
    frozen = None
    if passing:
        frozen = max(passing, key=lambda k: (round(out[k]["L0"]["alpha_t"], 6), float(k)))
    return {"thresholds": out, "passing": passing, "frozen": frozen,
            "configurations_examined": len(THETAS) * 2 + 6}, runs


def vix_split(df, vix):
    med = vix.rolling(252, min_periods=126).median()
    hi = (vix > med).reindex(df.index)
    o = {}
    for lab, m in (("vix_above_median", hi), ("vix_below_median", ~hi)):
        sub = df[m.shift(1).fillna(False).astype(bool)]        # VIX known at the decision close
        if sub.w.nunique() > 1:
            bb, se = T.ols_nw(sub.r.values, sub.w.values)
            o[lab] = [float(bb[1] * 1e4), float(bb[1] / se[1]), int(len(sub))]
    return o


# ----------------------------------------------------------------------------- A2 (test)
def etf_returns(d, s):
    """Close-to-close total returns and the L15 return of the decision day (previous close to 15:50 price)."""
    c = d[f"{s}_c"]
    tr = d[f"{s}_tr"].copy()
    div = d[f"{s}_div"] if f"{s}_div" in d else pd.Series(0.0, index=d.index)
    r15 = (d[f"{s}_1550"] + div.fillna(0)) / c.shift(1) - 1
    if f"{s}_exflag" in d:
        fl = d[f"{s}_exflag"].fillna(False).astype(bool)
        tr[fl] = np.nan
        r15[fl] = np.nan
    return tr, r15


def book_onoff(dfs):
    """Common slope of r on w across instruments with instrument intercepts; Driscoll-Kraay (NW on date-summed
    scores, 10 lags) standard error."""
    ys, Xs, ts = [], [], []
    for i, df in enumerate(dfs):
        X = np.zeros((len(df), len(dfs) + 1))
        X[:, i] = 1
        X[:, -1] = df.w.values
        ys.append(df.r.values), Xs.append(X), ts.append(np.arange(len(df)))
    y, X, t = np.concatenate(ys), np.vstack(Xs), np.concatenate(ts)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    n = t.max() + 1
    H = np.zeros((n, X.shape[1]))
    np.add.at(H, t, X * e[:, None])
    S = H.T @ H
    for L in range(1, 11):
        G = H[L:].T @ H[:-L]
        S += (1 - L / 11) * (G + G.T)
    Q = np.linalg.inv(X.T @ X)
    V = Q @ S @ Q
    return float(b[-1] * 1e4), float(b[-1] / np.sqrt(V[-1, -1]))


def book(dfs):
    R = sum(df.R for df in dfs) / len(dfs)
    out = pd.DataFrame({"R": R, "w": sum(df.w for df in dfs) / len(dfs), "r": sum(df.r for df in dfs) / len(dfs),
                        "cost": sum(df.cost for df in dfs) / len(dfs), "rf": dfs[0].rf})
    return out


def a2(d, theta, lag_mode="L15", cost_mult=1.0, rng=(TEST0, TEST1), retail=False, sleeve=2500.0, syms=("spy", "qqq"),
       idle=None):
    idx = d.loc[rng[0]:rng[1]].index
    dfs = {}
    for s in syms:
        tr, r15 = etf_returns(d, s)
        S = signal(tr, r15 if lag_mode == "L15" else None)
        pos = rule(S, theta)
        if lag_mode == "L1":
            pos = pos.shift(1).fillna(0)
        pos = pos.loc[idx]
        cst = T.retail_cost(d[f"{s}_c"].loc[idx].ffill(), V=sleeve) if retail else T.research_cost(idx)
        dfs[s] = T.run(pos, tr.loc[idx], costs=cst, mult=cost_mult, rf=d.rf.loc[idx].fillna(d.dtb3.loc[idx] / 100 / 252),
                       idle=idle)
    return dfs


def test(d, frozen):
    theta = float(frozen)
    out = {"theta": theta}
    idx = d.loc[TEST0:TEST1].index
    rf = d.rf.loc[idx].fillna(d.dtb3.loc[idx].ffill() / 100 / 252)
    d = d.copy()
    d.loc[idx, "rf"] = rf
    # item 1: research strategy and MAC(5)
    res, mac = {}, {}
    zs = []
    for s in ("spy", "qqq"):
        tr, r15 = etf_returns(d, s)
        S15 = signal(tr, r15)
        z = (S15.shift(1) * tr).loc[idx].dropna()
        zs.append(z)
        m, t = T.nw_mean(z.values)
        res[s] = {"mean_bp": m * 1e4, "t": t, "sharpe": float(z.mean() / z.std() * np.sqrt(252))}
        mac[s] = mac5(tr.loc[idx].dropna())
        res[s + "_L0"] = research(tr.loc[idx], signal(tr).loc[idx])[0]
    zb = (zs[0] + zs[1]).dropna() / 2
    m, t = T.nw_mean(zb.values)
    res["book"] = {"mean_bp": m * 1e4, "t": t, "sharpe": float(zb.mean() / zb.std() * np.sqrt(252))}
    out["research"], out["mac5"] = res, mac
    # item 2-3: frozen rule, L15, research costs
    runs = {}
    for lm in ("L15", "L0", "L1"):
        dfs = a2(d, theta, lm)
        bk = book(list(dfs.values()))
        bench = (d.spy_tr.loc[idx].fillna(0) + d.qqq_tr.loc[idx].fillna(0)) / 2
        st = T.stats(bk, bench=bench)
        L_s, g_s, _ = T.round_trips(dfs["spy"])
        L_q, g_q, _ = T.round_trips(dfs["qqq"])
        st["mean_gross_per_rt_bp"] = float(np.concatenate([g_s, g_q]).mean() * 1e4) if len(g_s) + len(g_q) else np.nan
        st["round_trips"] = int(len(L_s) + len(L_q))
        st["on_minus_off_bp"], st["on_minus_off_t"] = book_onoff(list(dfs.values()))
        on = sum(df.w for df in dfs.values()) > 0
        st["net_mean_per_invested_day_bp"] = float(sum(df.R[df.w > 0].sum() for df in dfs.values()) /
                                                   max(sum((df.w > 0).sum() for df in dfs.values()), 1) * 1e4)
        st["per_instrument"] = {s: T.stats(df) for s, df in dfs.items()}
        out[lm] = st
        runs[lm] = (dfs, bk)
    dfs, bk = runs["L15"]
    st = out["L15"]
    # item 4
    dfs2 = a2(d, theta, "L15", cost_mult=2.0)
    bk2 = book(list(dfs2.values()))
    bench = (d.spy_tr.loc[idx].fillna(0) + d.qqq_tr.loc[idx].fillna(0)) / 2
    st2 = T.stats(bk2, bench=bench)
    ex = [df.drop(df.loc[CRISIS_TEST[0]:CRISIS_TEST[1]].index) for df in dfs.values()]
    ex_on = book_onoff(ex)
    years = {}
    for s, df in dfs.items():
        years[s] = calendar_years(df)
    # calendar years of the book: round trips counted across both instruments
    yb = {}
    for y, g in bk.groupby(bk.index.year):
        n = sum(len(T.round_trips(dfs[s].loc[str(y)])[0]) for s in dfs)
        yb[int(y)] = {"net": float((1 + g.R).prod() - 1), "round_trips": int(n)}
    elig = [v for v in yb.values() if v["round_trips"] >= 3]
    share = float(np.mean([v["net"] > 0 for v in elig])) if elig else np.nan
    # item 5: placebo (both positions shifted together)
    pos_s, pos_q = dfs["spy"].w.shift(-1).fillna(0), dfs["qqq"].w.shift(-1).fillna(0)
    real = float((1 + bk.R).prod() - 1)
    pl = []
    for sh in range(21, 21 + 5 * 200, 5):
        rr = []
        for s, p in (("spy", pos_s), ("qqq", pos_q)):
            q = pd.Series(np.roll(p.values, sh % len(p)), index=p.index)
            rr.append(T.run(q, dfs[s].r, costs=T.research_cost(idx)).R)
        pl.append(float((1 + (rr[0] + rr[1]) / 2).prod() - 1))
    pl = np.array(pl)
    # item 6-7: retail SPY sleeve
    ret = a2(d, theta, "L15", retail=True, syms=("spy",))["spy"]
    retail_profit = float(2500 * ((1 + ret.R).prod() - 1))
    retail_dd = T.max_dd(ret.R)[0]
    # idle cash in a bill ETF (information)
    idle = d.bil_tr.loc[idx].fillna(0)
    ret_idle = a2(d, theta, "L15", retail=True, syms=("spy",), idle=idle)["spy"]
    items = {
        "1": res["book"]["mean_bp"] > 0 and res["book"]["t"] >= 1.65 and mac["spy"]["mac5"] < 0 and mac["qqq"]["mac5"] < 0,
        "2": st["net_mean_per_invested_day_bp"] > 0 and st["on_minus_off_bp"] > 0 and st["on_minus_off_t"] >= 1.65
        and st["alpha_ann"] > 0,
        "3": st["mean_gross_per_rt_bp"] >= 15,
        "4": st2["alpha_ann"] > 0 and ex_on[0] > 0 and share >= 0.6,
        "5": real > float(np.percentile(pl, 95)),
        "6": retail_profit > 0,
        "7": retail_dd >= -0.25 and st["max_dd"] >= -0.25,
    }
    out.update(costs_doubled=st2, on_minus_off_ex_mar2020=ex_on, calendar_years_book=yb, share_years_positive=share,
               eligible_years=len(elig), placebo={"real_total": real, "p95": float(np.percentile(pl, 95)),
                                                   "rank_pct": float((pl < real).mean())},
               retail={"profit_usd": retail_profit, "max_dd": retail_dd, "stats": T.stats(ret),
                       "with_idle_in_BIL_profit_usd": float(2500 * ((1 + ret_idle.R).prod() - 1)),
                       "entries_day_after_exit": T.next_day_after_exit(ret)},
               components=T.components(bk), items=items, passed=all(items.values()),
               blocks={s: {y: v for y, v in calendar_years(df)[0].items()} for s, df in dfs.items()},
               vix_split={s: vix_split(df, d.vix) for s, df in dfs.items()},
               exflag_days_dropped_qqq=int(d.loc[idx, "qqq_exflag"].sum()))
    return out, runs, pl


# ----------------------------------------------------------------------------- figures
def fig_profile(panels, name="A_profile"):
    fig, axs = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.2), squeeze=False)
    for ax, (title, S, rnext) in zip(axs[0], panels):
        j = pd.DataFrame({"S": S, "y": rnext}).dropna()
        j["bin"] = pd.qcut(j.S, 10, labels=False, duplicates="drop")
        g = j.groupby("bin").agg(S=("S", "mean"), m=("y", "mean"), se=("y", lambda x: x.std() / np.sqrt(len(x))))
        ax.errorbar(g.S * 100, g.m * 1e4, yerr=1.96 * g.se * 1e4, fmt="o", color=BLUE, capsize=3, label="mean next-day return")
        xs = np.linspace(j.S.min(), j.S.max(), 20)
        ax.plot(xs * 100, (j.y.mean() + 0.145 * (xs - j.S.mean())) * 1e4, color=ORANGE, lw=1.5, label="slope 0.145 (paper)")
        ax.axhline(0, color=INK2, lw=.8)
        ax.axvline(0, color=INK2, lw=.8)
        ax.set_xlabel("signal S (week-weighted fall), %")
        ax.set_ylabel("next-day return, bp")
        ax.set_title(title)
        ax.legend(fontsize=8)
    save(fig, FIG, name)


def fig_episodes(d, theta, eps, name="A_episodes", test_runs=None):
    n = len(eps)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(14, 3.2 * rows), squeeze=False)
    for ax, (lab, a, b, src) in zip(axs.flat, eps):
        if src == "mkt":
            r = d.mkt.loc[:b]
            pos = rule(signal(r), theta)
        else:
            tr, r15 = etf_returns(d, "spy")
            r = tr.loc[:b]
            pos = rule(signal(tr, r15), theta).loc[:b]
        lvl = (1 + r.loc[a:b].fillna(0)).cumprod()
        held = pos.shift(1).loc[a:b] > 0
        ax.plot(lvl.index, lvl.values, color=INK2, lw=1.4)
        for t in lvl.index[held.values]:
            ax.axvspan(t - pd.Timedelta(hours=12), t + pd.Timedelta(hours=12), color=GREEN, alpha=.25, lw=0)
        ax.set_title(f"{lab} ({'market' if src == 'mkt' else 'SPY, L15'})", fontsize=9)
        ax.tick_params(axis="x", labelsize=7, rotation=30)
    for ax in axs.flat[n:]:
        ax.axis("off")
    fig.suptitle(f"Index path with days the rule is invested shaded (threshold {theta:.1%})")
    save(fig, FIG, name)


def main():
    global log
    stage = sys.argv[1]
    RES.mkdir(parents=True, exist_ok=True)
    log = setup_logging(RES / "analysis.log", "r5a").info
    d_all = pd.read_parquet("data/r5/daily.parquet")
    sp = REP / "summary.json"
    summ = json.loads(sp.read_text()) if sp.exists() else {}
    if stage == "dev":
        d = d_all.loc[:DEV1]                                       # nothing below sees a 2019+ row
        summ["A0"] = a0(d)
        log(json.dumps(summ["A0"]["gate"]))
        if not summ["A0"]["gate"]["pass"]:
            summ["decision"] = "STOP at A0"
        a1o, runs = a1(d)
        summ["A1"] = a1o
        log(json.dumps({k: v["gate"] for k, v in a1o["thresholds"].items()}))
        log(f"frozen {a1o['frozen']}")
        if summ["A0"]["gate"]["pass"] and not a1o["passing"]:
            summ["decision"] = "STOP at A1"
        # figures (development only)
        S = signal(d.mkt)
        dev = d.loc[DEV0:DEV1]
        fig_profile([("development 1999-03 to 2018: market", S.loc[DEV0:DEV1], d.mkt.shift(-1).loc[DEV0:DEV1]),
                     ("development: Nasdaq-100", signal(d.ndx).loc[DEV0:DEV1], d.ndx.shift(-1).loc[DEV0:DEV1])],
                    "A_profile_dev")
        th = float(a1o["frozen"]) if a1o["frozen"] else 0.01
        fig_episodes(d, th, [("Oct 1987", "1987-09-25", "1987-11-13", "mkt"), ("Oct 2008", "2008-09-15", "2008-11-28", "mkt"),
                             ("Aug 2011", "2011-07-15", "2011-09-15", "mkt"), ("Feb 2018", "2018-01-15", "2018-03-15", "mkt")],
                     "A_episodes_dev")
        # 1987 replay
        r = d.mkt
        pos = rule(signal(r), th)
        summ["replay_1987"] = {"S_on_1987-10-16": float(signal(r).loc["1987-10-16"]),
                               "invested_for_1987-10-19": bool(pos.loc["1987-10-16"] > 0),
                               "mkt_1987-10-19": float(r.loc["1987-10-19"]),
                               "loss_on_2500_usd": float(2500 * r.loc["1987-10-19"] * pos.loc["1987-10-16"]),
                               "theta": th}
        # dev equity figure
        if a1o["frozen"]:
            df = T.run(pos.loc[dev.index], r.loc[dev.index], costs=T.research_cost(dev.index))
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot((1 + df.R).cumprod(), color=BLUE, label=f"rule (S >= {th:.1%}), net")
            ax.plot((1 + r.loc[dev.index]).cumprod(), color=INK2, lw=1.2, label="market, buy and hold")
            ax.set_yscale("log")
            ax.legend()
            ax.set_title("Development 1999-03 to 2018: growth of $1 (market return, L0, 2 bp a side)")
            save(fig, FIG, "A_equity_dev")
        summ["stage_done"] = "dev"
    elif stage == "test":
        pre = HERE / "PREREG.md"
        tracked = subprocess.run(["git", "log", "--format=%H", "--", str(pre)], capture_output=True, text=True).stdout.split()
        if not pre.exists() or not tracked:
            raise SystemExit("PREREG.md is not committed: refusing to read test rows")
        summ["prereg_commit"] = tracked[-1]
        frozen = summ["A1"]["frozen"]
        out, runs, pl = test(d_all, frozen)
        summ["A2"] = out
        log(json.dumps(out["items"]))
        summ["decision"] = "PASS" if out["passed"] else "FAIL at A2"
        figs_test(d_all, float(frozen), out, runs, pl)
        summ["stage_done"] = "test"
    elif stage == "info":
        # after the A1 stop, and after every round 5 PREREG is committed: the test years for information only,
        # threshold chosen by the spec's freeze rule (highest alpha t) among all three; no decision changes
        th = max(summ["A1"]["thresholds"], key=lambda k: summ["A1"]["thresholds"][k]["L0"]["alpha_t"])
        out, runs, pl = test(d_all, th)
        out["note"] = "information only, after the A1 stop; not a test"
        summ["info_after_stop"] = out
        figs_test(d_all, float(th), out, runs, pl)
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(summ, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def figs_test(d, theta, out, runs, pl):
    idx = d.loc[TEST0:TEST1].index
    tr, r15 = etf_returns(d, "spy")
    trq, r15q = etf_returns(d, "qqq")
    S = signal(d.mkt.loc[:DEV1])
    fig_profile([("development 1999-03 to 2018: market (L0)", S.loc[DEV0:DEV1], d.mkt.loc[:DEV1].shift(-1).loc[DEV0:DEV1]),
                 ("test 2019 to 2026-11: SPY (L15)", signal(tr, r15).loc[idx], tr.shift(-1).loc[idx]),
                 ("test: QQQ (L15)", signal(trq, r15q).loc[idx], trq.shift(-1).loc[idx])])
    # equity
    dfs, bk = runs["L15"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    bench = (d.spy_tr.loc[idx].fillna(0) + d.qqq_tr.loc[idx].fillna(0)) / 2
    ax.plot((1 + bk.R).cumprod(), color=BLUE, label=f"rule, half SPY half QQQ, L15, net of 2 bp a side")
    ax.plot((1 + bench).cumprod(), color=INK2, lw=1.2, label="buy and hold, half SPY half QQQ")
    held = bk.w > 0
    ax.fill_between(bk.index, 0.5, 0.55, where=held.values, color=GREEN, step="mid", label="invested days")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.set_title("Test period 2019 to 2026-11: growth of $1 (log scale)")
    save(fig, FIG, "A_equity")
    fig_episodes(d, theta, [("Oct 1987", "1987-09-25", "1987-11-13", "mkt"), ("Oct 2008", "2008-09-15", "2008-11-28", "mkt"),
                            ("Aug 2011", "2011-07-15", "2011-09-15", "mkt"), ("Feb 2018", "2018-01-15", "2018-03-15", "mkt"),
                            ("Mar 2020", "2020-02-10", "2020-04-30", "spy"), ("2022", "2022-01-01", "2022-10-31", "spy"),
                            ("Aug 2024", "2024-07-15", "2024-08-30", "spy"), ("Apr 2025", "2025-03-15", "2025-05-15", "spy")])
    # timing
    fig, ax = plt.subplots(figsize=(10, 4))
    for lm, c in (("L0", GREEN), ("L15", BLUE), ("L1", ORANGE)):
        ax.plot((1 + runs[lm][1].R).cumprod(), color=c, label=f"{lm}: total {out[lm]['total_net']:+.1%}, alpha t {out[lm]['alpha_t']:.2f}")
    ax.set_title("Signal timing, test period (L0 upper bound, L15 scored, L1 a day late)")
    ax.legend(fontsize=8)
    save(fig, FIG, "A_timing")
    # overnight split (SPY, invested days): open from the 09:30 one-minute bar
    b = pd.read_csv("data/e3/spy_ohlcv1m.csv.gz", usecols=["ts_event", "open"])
    ts = pd.to_datetime(b.ts_event, utc=True).dt.tz_convert("America/New_York")
    b["date"] = ts.dt.tz_localize(None).dt.normalize()
    b = b[(ts.dt.hour == 9) & (ts.dt.minute == 30)]
    op = b.groupby("date").open.first().reindex(idx)
    sp = dfs["spy"]
    div = d.spy_div.loc[idx].fillna(0)
    on_ = sp.w > 0
    night = ((op + div) / d.spy_c.shift(1).loc[idx] - 1)[on_]
    day = (d.spy_c.loc[idx] / op - 1)[on_]
    nightall = ((op + div) / d.spy_c.shift(1).loc[idx] - 1)[~on_]
    dayall = (d.spy_c.loc[idx] / op - 1)[~on_]
    out["overnight_split_bp"] = {"invested_close_to_open": float(night.mean() * 1e4), "invested_open_to_close": float(day.mean() * 1e4),
                                 "other_close_to_open": float(nightall.mean() * 1e4), "other_open_to_close": float(dayall.mean() * 1e4),
                                 "invested_days": int(on_.sum())}
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = np.arange(2)
    ax.bar(xs - .18, [night.mean() * 1e4, day.mean() * 1e4], .36, color=BLUE, label=f"invested days (n={on_.sum()})")
    ax.bar(xs + .18, [nightall.mean() * 1e4, dayall.mean() * 1e4], .36, color=INK2, label="other days")
    ax.set_xticks(xs, ["close to open (overnight)", "open to close (next day)"])
    ax.set_ylabel("mean return, bp")
    ax.axhline(0, color=INK2, lw=.8)
    ax.legend(fontsize=8)
    ax.set_title("SPY, test period: where the next day's return arrives")
    save(fig, FIG, "A_overnight")
    # components
    c = out["components"]
    fig, ax = plt.subplots(figsize=(7, 4))
    keys = ["ordinary", "timing", "costs", "net"]
    vals = [c[k] * 100 for k in keys]
    ax.bar(keys, vals, color=[INK2, BLUE, RED, GREEN])
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:+.1f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax.axhline(0, color=INK2, lw=.8)
    ax.set_ylabel("sum of daily returns over the test, %")
    ax.set_title("Where the book's return came from (test, L15)")
    save(fig, FIG, "A_components")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(pl * 100, bins=30, color=INK2, alpha=.7, label="200 shifted placebos")
    ax.axvline(out["placebo"]["real_total"] * 100, color=BLUE, lw=2.5, label="the rule")
    ax.axvline(out["placebo"]["p95"] * 100, color=RED, ls="--", lw=1.5, label="95th percentile")
    ax.set_xlabel("total net return over the test, %")
    ax.legend(fontsize=8)
    ax.set_title("Placebo: same on/off pattern, shifted in time")
    save(fig, FIG, "A_placebo")


if __name__ == "__main__":
    main()
