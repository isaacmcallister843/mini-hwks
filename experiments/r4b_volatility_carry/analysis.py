"""R4-B: volatility carry with an off switch. Hold SVXY only while VIX < VIX3M (variants V1-V3), else cash.

    .venv-arm\\Scripts\\python experiments/r4b_volatility_carry/analysis.py dev     (B0 + B1, development rows only)
    .venv-arm\\Scripts\\python experiments/r4b_volatility_carry/analysis.py test    (B2; refuses without PREREG.md)
    .venv-arm\\Scripts\\python experiments/r4b_volatility_carry/analysis.py info    (after a B1 stop: test period
                                                                                     shown for information only)
Inputs: data/r4/svxy/*.csv.zst (Databento XNAS.ITCH ohlcv-1h, EQUS.SUMMARY ohlcv-1d), data/r4/free/{VIXCLS,VXVCLS,DTB3}.csv
(FRED). Progress: results/analysis.log.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "r3_task0_panel"))
from common.style import BLUE, GREEN, INK2, ORANGE, RED, VIOLET, GRID, plt, save, setup_logging  # noqa: E402
from r3lib import newey_west_t  # noqa: E402

RES, REP = HERE / "results", HERE / "report"
FIG = REP / "figs"
D = Path("data/r4")
NY = "America/New_York"
DEV_END, TEST_START, TEST_END = "2022-12-30", "2023-01-03", "2026-11-27"
# 13:00 early closes, NYSE/Nasdaq holiday calendars 2018-2026
EARLY = {"2018-07-03", "2018-11-23", "2018-12-24", "2019-07-03", "2019-11-29", "2019-12-24", "2020-11-27",
         "2020-12-24", "2021-11-26", "2022-11-25", "2023-07-03", "2023-11-24", "2024-07-03", "2024-11-29",
         "2024-12-24", "2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27"}
# ProShares SVXY splits inside the data (ProShares press releases): 1-for-4 reverse effective 2018-09-18,
# 2-for-1 forward effective 2024-04-11. ratio = new shares per old share.
SPLITS = {"2018-09-18": 0.25, "2024-04-11": 2.0}
SPY_DIV = 0.014        # flat 1.4% a year (spec's fallback; SPY's own ex-date history not entered by hand)
PUBLISHED = {2019: 54.9, 2020: -36.9, 2021: 48.7, 2022: -4.6, 2023: 76.1}   # NAV, AAII table of ProShares data
VARIANTS = ("V1", "V2", "V3")
SLIP = 5e-4
log = None


# ----------------------------------------------------------------------------- data
def daily_close(sym):
    b = pd.read_csv(next((D / "svxy").glob(f"{sym}_ohlcv1h_*.csv.zst")))
    ts = pd.to_datetime(b.ts_event, utc=True).dt.tz_convert(NY)
    b["date"], b["h"] = ts.dt.strftime("%Y-%m-%d"), ts.dt.hour
    b = b[b.h >= 9]
    last_start = np.where(b.date.isin(EARLY), 12, 15)        # the bar that ends at the session close
    b = b[(b.h <= last_start) & (b.h >= 9)]
    rth_days = b[b.h >= 10].date.unique()                     # a regular-session bar exists
    b = b[b.date.isin(rth_days)]
    p = b.sort_values("ts_event").groupby("date").close.last()
    exact = b.assign(ls=np.where(b.date.isin(EARLY), 12, 15)).query("h == ls").date.nunique()
    return p, exact


def load():
    s, s_exact = daily_close("SVXY")
    q, q_exact = daily_close("SPY")
    px = pd.DataFrame({"S": s, "Q": q}).dropna()
    px.index.name = "date"
    adj = pd.Series(1.0, index=px.index)
    for d, ratio in SPLITS.items():
        adj[px.index >= d] *= ratio       # shares after the split; price falls by 1/ratio
    px["S_adj"] = px.S * adj / adj.iloc[-1]
    px["rS"] = px.S_adj.pct_change()
    px["rQ"] = px.Q.pct_change() + SPY_DIV / 252
    f = {}
    for k in ("VIXCLS", "VXVCLS", "DTB3"):
        x = pd.read_csv(D / "free" / f"{k}.csv")
        x.columns = ["date", k]
        f[k] = pd.to_numeric(x.set_index("date")[k], errors="coerce")
    fr = pd.DataFrame(f)
    px = px.join(fr, how="left")
    px["VIX"], px["VIX3M"] = px.VIXCLS.ffill(), px.VXVCLS.ffill()
    px["rf"] = (px.DTB3.ffill() / 100) / 252
    px["rho"] = px.VIX / px.VIX3M
    px["vix_med252"] = px.VIX.rolling(252, min_periods=126).median()
    px = px.iloc[1:]
    info = {"days": int(len(px)), "first": px.index[0], "last": px.index[-1], "svxy_exact_close_bar_days": int(s_exact),
            "spy_exact_close_bar_days": int(q_exact), "vix_missing_days_ffilled": int(px.VIXCLS.isna().sum()),
            "vix3m_missing_days_ffilled": int(px.VXVCLS.isna().sum())}
    return px, info


def switch(px, v):
    r = px.rho.values
    on = np.zeros(len(r), bool)
    if v == "V1":
        on = r < 1.00
    elif v == "V2":
        on = r < 0.95
    elif v == "V3":
        st = False
        for i, x in enumerate(r):
            if x < 0.95:
                st = True
            elif x >= 1.00:
                st = False
            on[i] = st
    elif v == "VIXmed":
        on = (px.VIX < px.vix_med252).values
    elif v == "BH":
        on = np.ones(len(r), bool)
    return pd.Series(on, index=px.index)


def cost_per_switch(px, V):
    """One-way cost as a fraction of the sleeve: commission, clearing, 5 bp slippage (+ SEC fee on sales, added in run)."""
    n = np.floor(V / px.S)
    com = np.minimum(np.maximum(0.35, 0.0035 * n), 0.01 * V)
    return (com + 0.0002 * n) / V + SLIP


def run(px, v, lag=2, V=10_000, cost_mult=1.0):
    on = switch(px, v)
    w = on.shift(lag).fillna(False).astype(float)
    if v == "BH":
        w[:] = 1.0
    dw = w.diff().abs().fillna(0.0)
    if v == "BH":
        dw[:] = 0.0
    k = cost_per_switch(px, V) + 0.0000206 * (w.diff() < 0)
    c = cost_mult * k * dw
    R = w * px.rS - c
    return pd.DataFrame({"w": w, "R": R, "cost": c, "rS": px.rS, "rQ": px.rQ, "rf": px.rf})


# ----------------------------------------------------------------------------- statistics
def ols_nw(y, x, lag=10):
    m = np.isfinite(y) & np.isfinite(x)
    y, x = y[m], x[m]
    X = np.column_stack([np.ones(len(y)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    n = len(y)
    S = (X * e[:, None]).T @ (X * e[:, None]) / n
    for L in range(1, lag + 1):
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None]) / n
        S += (1 - L / (lag + 1)) * (G + G.T)
    Q = np.linalg.inv(X.T @ X / n)
    V = Q @ S @ Q / n
    se = np.sqrt(np.diag(V))
    return b, se


def max_dd(R):
    eq = (1 + R).cumprod()
    dd = eq / eq.cummax() - 1
    return float(dd.min()), dd


def spells(w):
    s, out = 0, []
    for x in w.values:
        if x > 0:
            s += 1
        elif s:
            out.append(s)
            s = 0
    if s:
        out.append(s)
    return out


def stats(df):
    R, ex = df.R, df.R - df.rf
    n = len(R)
    yrs = n / 252
    eq = (1 + R).cumprod()
    b, se = ols_nw(ex.values, (df.rQ - df.rf).values)
    on = df.w > 0
    mdd, _ = max_dd(R)
    m = pd.Series(R.values, index=pd.to_datetime(R.index))
    w5 = (1 + m).rolling(5).apply(np.prod, raw=True) - 1
    mon = (1 + m).groupby(m.index.to_period("M")).prod() - 1
    out = {"days": n, "cagr": float(eq.iloc[-1] ** (1 / yrs) - 1), "ann_mean": float(R.mean() * 252),
           "ann_sd": float(R.std() * np.sqrt(252)), "sharpe": float(ex.mean() / ex.std() * np.sqrt(252)) if ex.std() > 0 else np.nan,
           "max_dd": mdd, "worst_day": float(R.min()), "worst_day_date": str(R.idxmin()),
           "worst_5d": float(w5.min()), "worst_month": float(mon.min()), "worst_month_id": str(mon.idxmin()),
           "share_invested": float(on.mean()), "switches_per_year": float((df.w.diff().abs() > 0).sum() / yrs),
           "median_spell_days": float(np.median(spells(df.w))) if on.any() else 0.0,
           "alpha_ann": float(b[0] * 252), "alpha_t": float(b[0] / se[0]), "beta": float(b[1]), "beta_t": float(b[1] / se[1]),
           "total_cost": float(df.cost.sum()), "growth_of_1": float(eq.iloc[-1])}
    if 0 < on.mean() < 1:
        bb, ss = ols_nw(df.rS.values, df.w.values)
        out.update(on_minus_off=float(bb[1]), on_minus_off_t=float(bb[1] / ss[1]),
                   mean_on=float(df.rS[on].mean()), mean_off=float(df.rS[~on].mean()))
        out.update(premium_earned=float(df.rS[on].sum()), losses_avoided=float(-df.rS[~on].sum()),
                   costs=float(-df.cost.sum()))
    return out


def placebo(px, v, df_index, lag=2):
    on = switch(px, v)
    base = on.shift(lag).fillna(False).astype(float)
    base = base.loc[df_index]
    rS, rf = px.rS.loc[df_index], px.rf.loc[df_index]
    k = cost_per_switch(px, 10_000).loc[df_index]
    sh = []
    for s in range(21, len(base) - 21, 5):
        w = pd.Series(np.roll(base.values, s), index=base.index)
        R = w * rS - k * w.diff().abs().fillna(0)
        ex = R - rf
        sh.append(float(ex.mean() / ex.std() * np.sqrt(252)))
    return np.array(sh)


def retail(px, v, idx, lag=2):
    df = run(px.loc[:idx[-1]], v, lag=lag, V=1250).loc[idx]
    eq = 1250 * (1 + df.R).cumprod()
    return float(eq.iloc[-1] - 1250), eq


# ----------------------------------------------------------------------------- B0
def b0(px, info):
    out = {"info": info, "splits_applied": SPLITS}
    chk = []
    for d, ratio in SPLITS.items():
        i = px.index.get_loc(d)
        prev = px.index[i - 1]
        chk.append({"date": d, "raw_ratio_close_to_close": float(px.S.iloc[i] / px.S.iloc[i - 1]),
                    "expected": 1 / ratio, "vix_change_pct": float((px.VIX.iloc[i] / px.VIX.iloc[i - 1] - 1) * 100),
                    "prev_date": prev})
    out["split_checks"] = chk
    yr = []
    S = px.S_adj
    for y, pub in PUBLISHED.items():
        a = S[S.index <= f"{y - 1}-12-31"].iloc[-1]
        b = S[S.index <= f"{y}-12-31"].iloc[-1]
        r = (b / a - 1) * 100
        yr.append({"year": y, "ours_pct": float(r), "published_nav_pct": pub, "gap_pp": float(r - pub), "ok": bool(abs(r - pub) <= 2)})
    out["calendar_years"] = yr
    e = pd.read_csv(next((D / "svxy").glob("eqsum_*.csv.zst")))
    e["date"] = pd.to_datetime(e.ts_event, utc=True).dt.strftime("%Y-%m-%d")
    gaps = {}
    for sym, col in (("SVXY", "S"), ("SPY", "Q")):
        o = e[e.symbol == sym].set_index("date").close
        j = px[[col]].join(o.rename("off"), how="inner")
        gaps[sym] = {"days": int(len(j)), "median_abs_gap_bp": float((np.log(j[col] / j.off).abs() * 1e4).median()),
                     "p90_abs_gap_bp": float((np.log(j[col] / j.off).abs() * 1e4).quantile(.9))}
    out["close_proxy_gap"] = gaps
    out["pass"] = all(r["ok"] for r in yr)
    return out


# ----------------------------------------------------------------------------- figures
def fig_equity(px, runs, name, test_mark=None, shade_on=None):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    cols = {"V1": BLUE, "V2": VIOLET, "V3": GREEN, "BH SVXY": RED, "SPY": INK2}
    for k, df in runs.items():
        eq = (1 + df.R).cumprod()
        ax.plot(pd.to_datetime(eq.index), eq.values, color=cols.get(k, ORANGE), lw=1.6 if k.startswith("V") else 1.2, label=k)
    if shade_on is not None:
        w = shade_on.w
        t = pd.to_datetime(w.index)
        ax.fill_between(t, 0, 1, where=w.values > 0, transform=ax.get_xaxis_transform(), color=BLUE, alpha=.07, lw=0)
    if test_mark:
        ax.axvline(pd.Timestamp(test_mark), color=INK2, ls="--", lw=1)
        ax.text(pd.Timestamp(test_mark), ax.get_ylim()[1], " test period →", va="top", fontsize=8, color=INK2)
    ax.set_yscale("log")
    ax.set_ylabel("growth of $1 (log scale)")
    ax.set_title("Growth of $1: switch variants (L1, research costs), buy-and-hold SVXY, SPY; shaded = invested")
    ax.legend(fontsize=8, ncol=5)
    save(fig, FIG, name)


def fig_ratio(px, end):
    p = px.loc[:end]
    t = pd.to_datetime(p.index)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
    a1.plot(t, p.rho, color=BLUE, lw=.9)
    for y, c in ((1.0, RED), (0.95, ORANGE)):
        a1.axhline(y, color=c, ls="--", lw=1, label=f"threshold {y:.2f}")
    a1.set_ylabel("ρ = VIX / VIX3M")
    a1.set_title("Term-structure ratio: below the lines = upward-sloping curve (contango), switch on")
    a1.legend(fontsize=8)
    a2.plot(t, p.VIX, color=INK2, lw=.9)
    a2.set_ylabel("VIX")
    save(fig, FIG, "B_ratio")


def fig_drawdown(runs, name):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    cols = {"V1": BLUE, "V2": VIOLET, "V3": GREEN, "BH SVXY": RED, "SPY": INK2}
    for k, df in runs.items():
        _, dd = max_dd(df.R)
        ax.plot(pd.to_datetime(dd.index), dd.values * 100, color=cols.get(k, ORANGE), lw=1.2, label=k)
    ax.set_ylabel("drawdown, % from peak")
    ax.legend(fontsize=8, ncol=5)
    ax.set_title("Drawdown: fall from the highest value so far")
    save(fig, FIG, name)


SPIKES = [("Dec 2018", "2018-12-03"), ("Feb-Mar 2020", "2020-02-18"), ("2022", "2022-04-19"),
          ("Aug 2024", "2024-07-24"), ("Apr 2025", "2025-03-25")]


def fig_spikes(px, df, end, name):
    sp = [s for s in SPIKES if s[1] <= end]
    fig, axes = plt.subplots(1, len(sp), figsize=(3.2 * len(sp), 3.2), squeeze=False)
    for ax, (lab, d0) in zip(axes[0], sp):
        i0 = px.index.get_indexer([d0], method="bfill")[0]
        idx = px.index[i0:i0 + 30]
        p = px.S_adj.loc[idx] / px.S_adj.loc[idx[0]]
        w = df.w.loc[idx]
        x = np.arange(len(idx))
        ax.plot(x, p.values, color=RED, lw=1.5)
        ax.bar(x, np.where(w.values > 0, p.max() * 1.05, 0), width=1, color=BLUE, alpha=.12)
        ax.set_ylim(p.min() * .95, p.max() * 1.05)
        ax.set_title(lab, fontsize=9)
        ax.set_xlabel(f"trading days from {idx[0]}", fontsize=8)
    axes[0, 0].set_ylabel("SVXY, start = 1 (blue = switch on)")
    save(fig, FIG, name)


def fig_components(st_by, name):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ks = list(st_by)
    x = np.arange(len(ks))
    for j, (comp, c) in enumerate((("premium_earned", GREEN), ("losses_avoided", BLUE), ("costs", RED))):
        ax.bar(x + (j - 1) * .27, [st_by[k].get(comp, 0) * 100 for k in ks], width=.27, color=c, label=comp.replace("_", " "))
    ax.set_xticks(x, ks)
    ax.axhline(0, color=INK2, lw=.8)
    ax.set_ylabel("sum of daily returns, % of sleeve")
    ax.set_title("P&L parts: premium earned while in, losses avoided while out, costs")
    ax.legend(fontsize=8)
    save(fig, FIG, name)


def fig_placebo(sh, real, name, title):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(sh, bins=30, color=GRID, edgecolor=INK2)
    ax.axvline(real, color=RED, lw=2, label=f"real {real:.2f}")
    ax.axvline(np.percentile(sh, 95), color=INK2, ls="--", label="placebo 95th pct")
    ax.set_xlabel("Sharpe ratio")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    save(fig, FIG, name)


# ----------------------------------------------------------------------------- main
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def table(px, idx, variants, lag=2):
    st = {}
    runs = {}
    for v in variants:
        df = run(px, v, lag=lag).loc[idx]
        runs[v] = df
        st[v] = stats(df)
    bh = run(px, "BH").loc[idx]
    runs["BH SVXY"] = bh
    st["BH SVXY"] = stats(bh)
    spy = bh.assign(R=bh.rQ, w=1.0, cost=0.0)
    runs["SPY"] = spy
    st["SPY"] = stats(spy)
    return st, runs


def main():
    global log
    stage = sys.argv[1]
    log = setup_logging(RES / "analysis.log", "r4b")
    px, info = load()
    sp = REP / "summary.json"
    summ = json.loads(sp.read_text()) if sp.exists() else {}
    dev = px.index[px.index <= DEV_END]
    test = px.index[(px.index >= TEST_START) & (px.index <= TEST_END)]
    if stage == "dev":
        summ["B0"] = b0(px, info)
        log.info("B0 %s", json.dumps(clean(summ["B0"]))[:600])
        if not summ["B0"]["pass"]:
            log.info("B0 FAILED: calendar-year check")
        pxd = px.loc[:DEV_END]            # nothing below this line sees a test-period row
        st1, runs1 = table(pxd, dev, VARIANTS + ("VIXmed",), lag=2)
        st0, _ = table(pxd, dev, VARIANTS + ("VIXmed",), lag=1)
        gate = {}
        for v in VARIANTS:
            s = st1[v]
            gate[v] = {"alpha_pos_t2": s["alpha_ann"] > 0 and s["alpha_t"] >= 2.0,
                       "sharpe_ge_bh_and_spy": s["sharpe"] >= st1["BH SVXY"]["sharpe"] and s["sharpe"] >= st1["SPY"]["sharpe"],
                       "max_dd_le_35": s["max_dd"] >= -0.35, "on_minus_off_pos": s.get("on_minus_off", -1) > 0}
            gate[v]["all"] = all(gate[v].values())
        passing = [v for v in VARIANTS if gate[v]["all"]]
        frozen = sorted(passing, key=lambda v: (-st1[v]["alpha_t"], st1[v]["switches_per_year"]))[0] if passing else None
        pl = {v: placebo(pxd, v, dev) for v in VARIANTS}
        retail_dev = {v: retail(pxd, v, dev)[0] for v in VARIANTS}
        summ["B1"] = {"L1": st1, "L0_upper_bound": st0, "gate": gate, "passing": passing, "frozen": frozen,
                      "placebo_dev": {v: {"real": st1[v]["sharpe"], "p95": float(np.percentile(pl[v], 95)),
                                          "share_above_real": float((pl[v] >= st1[v]["sharpe"]).mean())} for v in VARIANTS},
                      "retail_dev_usd": retail_dev}
        for v in VARIANTS + ("BH SVXY", "SPY", "VIXmed"):
            s = st1[v]
            log.info("dev %s: alpha %.1f%% t %.2f beta %.2f sharpe %.2f mdd %.1f%% on-off %s", v, s["alpha_ann"] * 100, s["alpha_t"],
                     s["beta"], s["sharpe"], s["max_dd"] * 100, s.get("on_minus_off"))
        log.info("B1 gate %s -> frozen %s", gate, frozen)
        fig_equity(pxd, {k: runs1[k] for k in VARIANTS + ("BH SVXY", "SPY")}, "B_equity", shade_on=runs1["V1"])
        fig_ratio(px, DEV_END)
        fig_drawdown({k: runs1[k] for k in VARIANTS + ("BH SVXY", "SPY")}, "B_drawdown")
        fig_spikes(pxd, runs1[frozen or "V1"], DEV_END, "B_spikes")
        fig_components({k: st1[k] for k in VARIANTS + ("VIXmed",)}, "B_components")
        v = frozen or max(VARIANTS, key=lambda v: st1[v]["alpha_t"])
        fig_placebo(pl[v], st1[v]["sharpe"], "B_placebo", f"Placebo (development): switch shifted in time, {v}")
        # 2018 replay: the closes of 1 and 2 February 2018 (FRED; before our SVXY data)
        f = {k: pd.read_csv(D / "free" / f"{k}.csv").set_index("observation_date" if "observation_date" in pd.read_csv(D / "free" / f"{k}.csv", nrows=1).columns else "DATE").iloc[:, 0] for k in ("VIXCLS", "VXVCLS")}
        rep = {d: {"VIX": float(f["VIXCLS"][d]), "VIX3M": float(f["VXVCLS"][d]), "rho": float(f["VIXCLS"][d] / f["VXVCLS"][d])}
               for d in ("2018-01-31", "2018-02-01", "2018-02-02")}
        summ["replay_2018"] = rep
        log.info("2018 replay %s", rep)
    elif stage in ("test", "info"):
        if stage == "test" and not (HERE / "PREREG.md").exists():
            raise SystemExit("PREREG.md missing")
        frozen = summ["B1"]["frozen"] if stage == "test" else None
        vs = [frozen] if frozen else list(VARIANTS)
        stT, runsT = table(px, test, vs, lag=2)
        stA, runsA = table(px, px.index[px.index <= TEST_END], vs, lag=2)
        st0T, _ = table(px, test, vs, lag=1)
        out = {"L1_test": stT, "L1_all": stA, "L0_test": st0T}
        for v in vs:
            dbl = stats(run(px, v, cost_mult=2).loc[px.index[px.index <= TEST_END]])
            pl = placebo(px, v, px.index[px.index <= TEST_END])
            rd, _ = retail(px.loc[:DEV_END], v, dev)
            rt, eqT = retail(px, v, test)
            aug = eqT.loc["2024-07-31":"2024-08-30"]
            out[v] = {"costs_doubled_all_alpha_t": dbl["alpha_t"], "placebo_all_p95": float(np.percentile(pl, 95)),
                      "placebo_all_real": stA[v]["sharpe"], "retail_dev_usd": rd, "retail_test_usd": rt,
                      "aug2024_retail_usd": {"start": float(aug.iloc[0]), "min": float(aug.min()), "end": float(aug.iloc[-1])}}
            if stage == "test":
                s, a = stT[v], stA[v]
                out["pass"] = {"1_alpha": s["alpha_ann"] > 0 and s["alpha_t"] >= 1.65 and a["alpha_t"] >= 3.0,
                               "2_sharpe": s["sharpe"] >= stT["BH SVXY"]["sharpe"] and s["sharpe"] >= stT["SPY"]["sharpe"],
                               "3_mdd": s["max_dd"] >= -0.35, "4_costs_doubled": dbl["alpha_t"] >= 2.5,
                               "5_placebo": a["sharpe"] > np.percentile(pl, 95), "6_retail": rd > 0 and rt > 0}
                fig_placebo(pl, a["sharpe"], "B_placebo_all", f"Placebo (whole period): {v}")
            log.info("%s %s: test alpha %.1f%% t %.2f sharpe %.2f mdd %.1f%%; all alpha t %.2f", stage, v,
                     stT[v]["alpha_ann"] * 100, stT[v]["alpha_t"], stT[v]["sharpe"], stT[v]["max_dd"] * 100, stA[v]["alpha_t"])
        allr = {k: runsA[k] for k in runsA}
        fig_equity(px.loc[:TEST_END], allr, "B_equity_all", test_mark=TEST_START, shade_on=runsA[vs[0]])
        fig_drawdown(allr, "B_drawdown_all")
        fig_spikes(px, runsA[vs[0]], TEST_END, "B_spikes_all")
        summ["B2" if stage == "test" else "info_after_stop"] = out
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(clean(summ), indent=1))
    log.info("done %s", stage)


if __name__ == "__main__":
    main()
