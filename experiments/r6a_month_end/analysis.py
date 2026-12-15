"""R6-A: the month-end bid abroad (A1, pre-registered in PREREG.md), why it exists (A2), breadth across US bond ETFs
(A3) and the account in dollars (A4). The frozen R5-B rule is not changed.

    .venv-arm\\Scripts\\python experiments/r6a_month_end/analysis.py

Inputs: data/r6/intl_daily.parquet, data/r6/bond_etfs.parquet, data/r5/daily.parquet.
Output: report/summary.json, report/figs/*.png.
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
from common.style import BLUE, ORANGE, GREEN, RED, INK2, VIOLET, AQUA, plt, save  # noqa: E402

FIG = HERE / "report" / "figs"
K = 5
NAMES = {"UK": "UK", "DE": "Germany", "JP": "Japan", "US": "US (tsy10)"}
PERIODS = [("1990-2004", "1990-01-01", "2004-12-31"), ("2005-2018", "2005-01-01", "2018-12-31"),
           ("2019-2026 (test years, read in R5-B)", "2019-01-01", "2026-10-31")]


def tt(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan, len(x)
    return float(x.mean()), float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))), int(len(x))


def bill_rate(d):
    rf = d.rf.copy()
    last = rf.last_valid_index()
    rf.loc[rf.index > last] = (d.dtb3.ffill() / 100 / 252).loc[rf.index > last]
    return rf


def eom_k(idx):
    s = pd.Series(np.arange(len(idx)), index=idx)
    return (s.groupby(idx.to_period("M")).transform("max") - s).values


# ============================================================================= A1
def d_series(r, k=K, min_obs=10):
    """Per month: mean of r on the last k observations minus the mean on the month's other days."""
    f = pd.DataFrame({"r": r})
    f["m"] = f.index.to_period("M")
    f["k"] = eom_k(f.index)
    out = {}
    for m, g in f.groupby("m"):
        if len(g) < min_obs:
            continue
        ins = g.k < k
        out[m] = g.r[ins].mean() - g.r[~ins].mean()
    return pd.Series(out)


def residualise(r, us):
    """r on US tsy10 of the same date (0 if not a US trading day) and of the previous US trading day."""
    same = us.reindex(r.index).fillna(0.0)
    pos = us.index.searchsorted(r.index, side="left") - 1
    prev = pd.Series(np.where(pos >= 0, us.values[np.clip(pos, 0, None)], 0.0), index=r.index)
    X = np.column_stack([np.ones(len(r)), same.values, prev.values])
    b = np.linalg.lstsq(X, r.values, rcond=None)[0]
    return pd.Series(r.values - X @ b, index=r.index), b


def profile(r, lo=-8, hi=5):
    f = pd.DataFrame({"r": r})
    f["m"] = f.index.to_period("M")
    f["i"] = np.arange(len(f))
    ends = f.groupby("m").i.max().values[:-1]
    out = {}
    for j in range(lo, hi + 1):
        idx = ends + j
        idx = idx[(idx >= 0) & (idx < len(f))]
        v = f.r.values[idx]
        out[j] = (float(v.mean() * 1e4), float(v.std(ddof=1) / np.sqrt(len(v)) * 1e4))
    return out


def a1(intl, us):
    res = {}
    D, Dres, coefs = {}, {}, {}
    for c, g in intl.groupby("country"):
        r = g.set_index("date").ret10.loc[:"2026-11-30"]
        start = "1990-01-01" if c != "DE" else "1997-09-01"
        r = r.loc[start:]
        D[c] = d_series(r)
        rr, b = residualise(r, us)
        Dres[c] = d_series(rr)
        coefs[c] = [float(x) for x in b]
    P = pd.DataFrame(D).mean(axis=1)
    Pres = pd.DataFrame(Dres).mean(axis=1)
    m1, t1 = T.nw_mean(P.values, 3)
    mres, tres = T.nw_mean(Pres.values, 3)
    p19 = P.loc[pd.Period("2019-01"):pd.Period("2026-11")]
    per_mkt = {c: dict(zip(("mean_bp", "t", "months"), tt(v.values * 1e4))) for c, v in D.items()}
    per_mkt_res = {c: dict(zip(("mean_bp", "t", "months"), tt(v.values * 1e4))) for c, v in Dres.items()}
    items = {"1": bool(m1 > 0 and t1 >= 2.0), "2": sum(v["mean_bp"] <= 0 for v in per_mkt.values()) <= 1,
             "3": bool(p19.mean() > 0), "4": bool(mres > 0 and tres >= 1.65)}
    res["pass_items"] = items
    res["pass"] = all(items.values())
    res["pooled"] = {"mean_bp_per_day": m1 * 1e4, "nw3_t": t1, "months": int(len(P)),
                     "mean_2019_2026_bp": float(p19.mean() * 1e4), "t_2019_2026": tt(p19.values)[1]}
    res["pooled_us_adjusted"] = {"mean_bp_per_day": mres * 1e4, "nw3_t": tres}
    res["per_market"] = per_mkt
    res["per_market_us_adjusted"] = per_mkt_res
    res["us_regression_coefs_[const,same,prev]"] = coefs
    usD = d_series(us.loc["1990":"2026-11-30"])
    res["us_same_statistic"] = dict(zip(("mean_bp", "t", "months"), tt(usD.values * 1e4)))
    # ungated: k=3, decades, profile
    D3 = {c: d_series(g.set_index("date").ret10.loc["1990":"2026-11-30"], 3) for c, g in intl.groupby("country")}
    P3 = pd.DataFrame(D3).mean(axis=1)
    m3, t3 = T.nw_mean(P3.values, 3)
    res["ungated_k3_pooled"] = {"mean_bp": m3 * 1e4, "nw3_t": t3}
    res["ungated_k3_per_market"] = {c: dict(zip(("mean_bp", "t", "months"), tt(v.values * 1e4))) for c, v in D3.items()}
    dec = {}
    for c, v in {**D, "pooled": P, "pooled_us_adjusted": Pres}.items():
        yrs = np.array([p.year for p in v.index])
        dec[c] = {f"{y}s": dict(zip(("mean_bp", "t", "months"), tt(v.values[(yrs // 10) * 10 == y] * 1e4)))
                  for y in (1990, 2000, 2010, 2020)}
    res["ungated_decades"] = dec
    res["ungated_profile_bp"] = {c: profile(g.set_index("date").ret10.loc["1990":"2026-11-30"])
                                 for c, g in intl.groupby("country")}
    res["ungated_profile_bp"]["US"] = profile(us.loc["1990":"2026-11-30"])
    return res, D, Dres, P, Pres, usD


def figs_a1(res, D, Dres, P, Pres, usD):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    labs = ["UK", "DE", "JP", "pooled", "US"]
    raw = [D["UK"], D["DE"], D["JP"], P, usD]
    adj = [Dres["UK"], Dres["DE"], Dres["JP"], Pres, None]
    x = np.arange(len(labs))
    for off, ser, col, name in ((-0.17, raw, BLUE, "raw"), (0.17, adj, ORANGE, "after removing the US move")):
        for i, s in enumerate(ser):
            if s is None:
                continue
            m, t, n = tt(s.values * 1e4)
            se = m / t
            ax.errorbar(x[i] + off, m, yerr=1.96 * se, fmt="o", color=col, capsize=4,
                        label=name if i == 0 else None)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, ["UK", "Germany", "Japan", "pooled (3)", "US tsy10\n(already known)"])
    ax.set_ylabel("last-5-day mean minus rest of month\n(bp a day, 95% band)")
    ax.set_title("A1: is the month-end bid in other countries' 10-year bonds?")
    ax.legend(frameon=False, fontsize=8)
    save(fig, FIG, "A1_markets")

    prof = res["ungated_profile_bp"]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, c in zip(axs, ["UK", "DE", "JP", "US"]):
        js = sorted(prof[c], key=int)
        m = [prof[c][j][0] for j in js]
        s = [prof[c][j][1] for j in js]
        cols = [ORANGE if -4 <= int(j) <= 0 else BLUE for j in js]
        ax.bar([int(j) for j in js], m, yerr=s, color=cols, capsize=2)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_title(NAMES[c], fontsize=10)
        ax.set_xlabel("trading day vs month's last (0)")
    axs[0].set_ylabel("mean daily return, bp (±1 se)")
    fig.suptitle("A1: day-by-day profile around month-end, 1990-2026 (orange = the 5-day window)", fontsize=10)
    save(fig, FIG, "A1_profile")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    dec = res["ungated_decades"]
    for i, (c, col) in enumerate((("pooled", BLUE), ("pooled_us_adjusted", ORANGE))):
        ys = [dec[c][f"{y}s"] for y in (1990, 2000, 2010, 2020)]
        m = [v["mean_bp"] for v in ys]
        se = [v["mean_bp"] / v["t"] if v["t"] else 0 for v in ys]
        ax.errorbar(np.arange(4) + (i - 0.5) * 0.2, m, yerr=se, fmt="o-", color=col, capsize=4,
                    label="pooled, raw" if i == 0 else "pooled, US move removed")
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(4), ["1990s", "2000s", "2010s", "2020s (to Nov 2026)"])
    ax.set_ylabel("bp a day (±1 se)")
    ax.set_title("A1: pooled UK/Germany/Japan month-end effect by decade")
    ax.legend(frameon=False, fontsize=8)
    save(fig, FIG, "A1_decades")


# ============================================================================= A2
def us_frame(d, col, rf):
    f = pd.DataFrame({"r": d[col], "rf": rf}).dropna(subset=["r"])
    f["ex"] = f.r - f.rf
    f["m"] = f.index.to_period("M")
    f["k"] = d.eom_k.reindex(f.index)
    f["i"] = np.arange(len(f))
    return f


def windows(f, k=5, shift=0):
    ends = f.groupby("m").i.max()
    ends = ends[f.groupby("m").k.min() == 0]
    r, rf = f.r.values, f.rf.values
    rows = []
    for m, e in ends.items():
        a, b = e - shift - k + 1, e - shift
        if a < 1:
            continue
        rows.append((m, np.prod(1 + r[a:b + 1]) - np.prod(1 + rf[a:b + 1]), f.ex.values[e], a, b))
    return pd.DataFrame(rows, columns=["m", "ex", "last_ex", "a", "b"]).set_index("m")


def a2(d, rf):
    out = {}
    f10 = us_frame(d, "tsy10", rf)
    # a. profile
    prof = {}
    for lab, a, b in PERIODS:
        g = f10.loc[a:b].copy()
        g["i"] = np.arange(len(g))
        prof[lab] = profile(g.ex)
    out["a_profile_bp"] = prof
    # b. kind of month
    kinds = {"refunding (Feb, May, Aug, Nov)": (2, 5, 8, 11), "quarter-end (Mar, Jun, Sep, Dec)": (3, 6, 9, 12),
             "other (Jan, Apr, Jul, Oct)": (1, 4, 7, 10)}
    out["b_kind_of_month"] = {}
    for lab, a, b in PERIODS:
        g = f10.loc[a:b].copy()
        g["i"] = np.arange(len(g))
        w = windows(g)
        mo = np.array([p.month for p in w.index])
        row = {}
        for kl, ms in kinds.items():
            sel = np.isin(mo, ms)
            m, t, n = tt(w.ex.values[sel] * 1e4)
            ml, tl, _ = tt(w.last_ex.values[sel] * 1e4)
            row[kl] = {"window_bp": m, "t": t, "months": n, "last_day_bp": ml, "last_day_t": tl}
        out["b_kind_of_month"][lab] = row
    # IEF, test years, for the same split
    fi = us_frame(d, "ief_tr", rf).loc["2019-01-01":"2026-10-31"].copy()
    fi["i"] = np.arange(len(fi))
    wi = windows(fi)
    mo = np.array([p.month for p in wi.index])
    out["b_kind_of_month_IEF_test"] = {kl: dict(zip(("window_bp", "t", "months"), tt(wi.ex.values[np.isin(mo, ms)] * 1e4)))
                                       for kl, ms in kinds.items()}
    # c. maturity
    mat = {}
    for lab, a, b in PERIODS:
        row = {}
        for col, ycol in (("tsy5", "y05"), ("tsy10", "y10"), ("tsy20", "y20")):
            g = us_frame(d, col, rf).loc[a:b].copy()
            g["i"] = np.arange(len(g))
            w = windows(g)
            y = d[ycol].reindex(g.index).values
            dy = np.array([(y[bb] - y[aa - 1]) * 1e4 for aa, bb in zip(w.a, w.b)])
            m, t, n = tt(w.ex.values * 1e4)
            row[col] = {"window_excess_bp": m, "t": t, "yield_change_bp": float(np.nanmean(dy)),
                        "yield_change_t": tt(dy)[1], "months": n}
        mat[lab] = row
    out["c_maturity"] = mat
    # d. rebalancing regression
    stock = d.mkt.copy()
    stock.loc[stock.index > d.mkt.last_valid_index()] = d.spy_tr.loc[stock.index > d.mkt.last_valid_index()]
    reg = {}
    for lab, a, b in PERIODS:
        g = f10.loc[a:b].copy()
        g["i"] = np.arange(len(g))
        w = windows(g)
        X, y = [], []
        for m, row in w.iterrows():
            pre = g.iloc[:int(row.a)]                                       # through the day before the window
            pre = pre[pre.m == m]
            if len(pre) < 5:
                continue
            s = stock.reindex(pre.index).fillna(0)
            ms = np.prod(1 + s) - 1
            mb = np.prod(1 + pre.r) - 1
            X.append([ms - mb, mb, d.vix.reindex([pre.index[-1]]).iloc[0]])
            y.append(row.ex)
        X, y = np.array(X), np.array(y)
        bb, se = T.ols_hc(y * 1e4, X)
        reg[lab] = {"months": int(len(y)), "const_bp": float(bb[0]),
                    "stocks_minus_bonds_mtd": [float(bb[1]), float(bb[1] / se[1])],
                    "bonds_mtd": [float(bb[2]), float(bb[2] / se[2])], "vix": [float(bb[3]), float(bb[3] / se[3])],
                    "units": "window excess in bp on month-to-date returns as decimals (coef/100 = bp per 1%) and VIX points"}
    out["d_rebalancing_regression"] = reg
    # e. shift test
    sh = {}
    for lab, a, b in PERIODS:
        g = f10.loc[a:b].copy()
        g["i"] = np.arange(len(g))
        means = {s: tt(windows(g, 5, s).ex.values * 1e4)[0] for s in [0] + list(range(5, 15))}
        rank = 1 + sum(v > means[0] for s, v in means.items() if s != 0)
        ends = g.groupby("m").i.max()[g.groupby("m").k.min() == 0].values
        nxt = {}
        for j in (1, 2, 3):
            idx = ends + j
            idx = idx[idx < len(g)]
            nxt[f"day+{j}"] = dict(zip(("mean_bp", "t", "n"), tt(g.ex.values[idx] * 1e4)))
        sh[lab] = {"window_means_bp_by_shift": means, "rank_of_real_among_11": rank, "next_month_days": nxt}
    out["e_shift"] = sh
    return out


def figs_a2(o):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.5), sharey=True)
    for ax, (lab, _, _) in zip(axs, PERIODS):
        p = o["a_profile_bp"][lab]
        js = sorted(p)
        ax.bar(js, [p[j][0] for j in js], yerr=[p[j][1] for j in js], capsize=2,
               color=[ORANGE if -4 <= j <= 0 else BLUE for j in js])
        ax.axhline(0, color=INK2, lw=1)
        ax.set_title(lab, fontsize=9)
        ax.set_xlabel("trading day vs month's last (0)")
    axs[0].set_ylabel("US 10-year zero, mean daily excess, bp")
    fig.suptitle("A2a: where in the month the US 10-year earns (orange = R5-B's window)", fontsize=10)
    save(fig, FIG, "A2_profile")

    fig, ax = plt.subplots(figsize=(9, 3.8))
    kinds = list(o["b_kind_of_month"][PERIODS[0][0]])
    cols = [BLUE, ORANGE, GREEN]
    for i, (lab, _, _) in enumerate(PERIODS):
        r = o["b_kind_of_month"][lab]
        m = [r[k]["window_bp"] for k in kinds]
        se = [r[k]["window_bp"] / r[k]["t"] for k in kinds]
        ax.bar(np.arange(3) + (i - 1) * 0.27, m, 0.27, yerr=se, capsize=3, color=cols[i], label=lab)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(3), kinds, fontsize=8)
    ax.set_ylabel("5-day window excess, bp (±1 se)")
    ax.set_title("A2b: refunding months, quarter-ends and the rest (US 10-year zero)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, FIG, "A2_months")

    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, (lab, _, _) in enumerate(PERIODS):
        m = o["e_shift"][lab]["window_means_bp_by_shift"]
        xs = [0] + list(range(5, 15))
        ax.plot(xs, [m[s] for s in xs], "o-", color=cols[i], label=f"{lab} (real window rank {o['e_shift'][lab]['rank_of_real_among_11']} of 11)")
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xlabel("window ends this many trading days before the month's last day (0 = R5-B's window)")
    ax.set_ylabel("mean 5-day excess, bp")
    ax.set_title("A2e: the shift test, repaired (windows that never overlap the real one)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, FIG, "A2_shift")


# ============================================================================= A3
def a3(d, rf, etf):
    px = etf.pivot(index="date", columns="symbol", values="tr")
    close = etf.pivot(index="date", columns="symbol", values="close")
    hasd = etf.groupby("symbol").has_dist_table.first()
    px["IEF"], px["TLT"] = d.ief_tr, d.tlt_tr
    hasd["IEF"] = hasd["TLT"] = True
    idx = d.loc["2019-01-01":"2026-10-31"].index
    px = px.reindex(idx)
    out = {}
    for s in px.columns:
        r = px[s]
        f = pd.DataFrame({"r": r, "rf": rf.reindex(idx)})
        f["ex"] = f.r - f.rf
        f["m"] = f.index.to_period("M")
        f["k"] = d.eom_k.reindex(idx)
        f["i"] = np.arange(len(f))
        w = windows(f)
        dropped = []
        if not hasd[s]:
            # price only: drop December windows and windows whose first day falls more than a typical monthly
            # distribution (proxy: the 10-year Treasury yield / 12, written down before computing)
            for m, row in w.iterrows():
                first = f.r.values[int(row.a)]
                if m.month == 12 or first < -d.y10.reindex(idx).values[int(row.a)] / 12:
                    dropped.append(str(m))
            w = w.drop([pd.Period(x) for x in dropped])
        iom = []
        for m, g in f.groupby("m"):
            if str(m) in dropped or g.k.min() != 0:
                continue
            ins = g.k < K
            iom.append(g.ex[ins].mean() - g.ex[~ins].mean())
        b, se = T.ols_nw(f.r.values, d.tsy10.reindex(idx).values, 5)
        m1, t1, n1 = tt(w.ex.values * 1e4)
        m2, t2, _ = tt(np.array(iom) * 1e4)
        out[s] = {"window_excess_bp": m1, "window_t": t1, "months": n1, "in_minus_out_bp_day": m2,
                  "in_minus_out_t": t2, "slope_on_tsy10": float(b[1]), "has_dist_table": bool(hasd[s]),
                  "months_dropped": dropped}
        if s in ("VCIT", "VCLT", "MBB", "EMB"):
            bi, _ = T.ols_nw(f.r.values, d.ief_tr.reindex(idx).values, 5)
            res = f.r - bi[1] * d.ief_tr.reindex(idx) - bi[0]
            fr = f.copy()
            fr["r"], fr["rf"] = res, 0.0
            fr["ex"] = res
            wr = windows(fr).drop([pd.Period(x) for x in dropped], errors="ignore")
            out[s]["residual_on_IEF"] = {"slope": float(bi[1]),
                                         **dict(zip(("window_bp", "t", "months"), tt(wr.ex.values * 1e4)))}
    return out


def fig_a3(o):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for s, v in o.items():
        col = BLUE if s in ("SHY", "IEI", "IEF", "VGIT", "VGLT", "TLT") else (GREEN if s == "BNDX" else ORANGE)
        ax.errorbar(v["slope_on_tsy10"], v["window_excess_bp"], yerr=v["window_excess_bp"] / v["window_t"],
                    fmt="o", color=col, capsize=3)
        ax.annotate(s, (v["slope_on_tsy10"], v["window_excess_bp"]), textcoords="offset points", xytext=(6, 3), fontsize=8)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xlabel("slope of the fund's daily return on the US 10-year zero (a duration proxy)")
    ax.set_ylabel("mean 5-day window excess, bp (±1 se)")
    ax.set_title("A3: month-end window across US bond ETFs, 2019-2026 (blue Treasury, orange credit/mortgage/EM, green BNDX)",
                 fontsize=9)
    save(fig, FIG, "A3_duration")


# ============================================================================= A4
def a4(d, rf):
    idx = d.loc["2019-01-01":"2026-10-31"].index
    k = d.eom_k.reindex(idx).values
    ief, bil = d.ief_tr.reindex(idx).fillna(0).values, d.bil_tr.reindex(idx).fillna(0).values
    kb_i, ks_i = T.retail_cost(d.ief_c.reindex(idx).ffill(), V=2500)
    kb_b, ks_b = T.retail_cost(d.bil_c.reindex(idx).ffill(), V=2500)
    kb_i, ks_i, kb_b, ks_b = (x.values for x in (kb_i, ks_i, kb_b, ks_b))
    n = len(idx)
    # positions held over day t (decided at close t-1); window = days with eom_k 0..4
    win = (k <= 4)
    first_of_month = np.r_[True, idx.month[1:] != idx.month[:-1]]
    w_ief_sleeve = win.astype(float)
    w_bil_sleeve3 = ((~win) & (~first_of_month) & (k != 5)).astype(float)

    def sleeve(w_i, w_b, V=2500.0):
        val, vals, orders = V, [], 0
        pi, pb = 0.0, 0.0
        for t in range(n):
            # trades at close t-1 to reach today's holdings; cost booked on day t
            c = 0.0
            if w_i[t] > pi:
                c += kb_i[t] * (w_i[t] - pi); orders += 1
            if w_i[t] < pi:
                c += ks_i[t] * (pi - w_i[t]); orders += 1
            if w_b[t] > pb:
                c += kb_b[t] * (w_b[t] - pb); orders += 1
            if w_b[t] < pb:
                c += ks_b[t] * (pb - w_b[t]); orders += 1
            val *= 1 + w_i[t] * ief[t] + w_b[t] * bil[t] - c
            pi, pb = w_i[t], w_b[t]
            vals.append(val)
        return pd.Series(vals, index=idx), orders

    ones, zeros = np.ones(n), np.zeros(n)
    bills_2500, o_b = sleeve(zeros, ones)
    bills_2500_nocost = pd.Series(2500 * np.cumprod(1 + bil), index=idx)
    s2, o2 = sleeve(w_ief_sleeve, zeros)
    s3, o3 = sleeve(w_ief_sleeve, w_bil_sleeve3)
    s4, o4 = sleeve(ones, zeros)
    accts = {"1. all in the bill ETF (BIL)": (2 * bills_2500, o_b * 2),
             "2. R5-B sleeve, idle days in cash at 0, + $2,500 BIL": (s2 + bills_2500, o2 + o_b),
             "3. R5-B sleeve, idle days in BIL (one cash day before each buy), + $2,500 BIL": (s3 + bills_2500, o3 + o_b),
             "4. $2,500 IEF held always + $2,500 BIL": (s4 + bills_2500, o4 + o_b)}
    yrs = len(idx) / 252
    out = {}
    for lab, (v, orders) in accts.items():
        yearly = v.groupby(v.index.year).last()
        prev = pd.concat([pd.Series([5000.0], index=[2018]), yearly]).shift(1).dropna()
        dy = (yearly - prev.reindex(yearly.index)).round(2)
        mon = v.groupby(v.index.to_period("M")).last()
        mprev = pd.concat([pd.Series([5000.0], index=[pd.Period("2018-12")]), mon]).shift(1).dropna()
        dm = mon - mprev.reindex(mon.index)
        out[lab] = {"end_value": float(v.iloc[-1]), "gain_total": float(v.iloc[-1] - 5000),
                    "gain_per_year": float((v.iloc[-1] - 5000) / yrs), "by_year": {int(a): float(b) for a, b in dy.items()},
                    "worst_month_usd": float(dm.min()), "worst_month": str(dm.idxmin()),
                    "orders_per_year": float(orders / yrs)}
    out["_note"] = ("BIL used throughout as the bill ETF (simpler than switching to SGOV in June 2020). Retail costs: "
                    "timing.retail_cost on a $2,500 position per side, plus 1 bp auction; the 'cash' sleeve earns 0. "
                    "IEF test months were read in R5-B; this is the account picture of an already-scored rule.")
    out["_sleeve_vs_bil_per_year"] = float((s3.iloc[-1] - bills_2500.iloc[-1]) / yrs)
    return out, accts


def fig_a4(accts):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for (lab, (v, _)), col in zip(accts.items(), (INK2, ORANGE, BLUE, GREEN)):
        ax.plot(v.index, v.values, color=col, lw=1.6, label=f"{lab}: ${v.iloc[-1]:,.0f}")
    ax.axhline(5000, color=INK2, lw=0.8, ls=":")
    ax.set_ylabel("account value, $")
    ax.set_title("A4: a $5,000 account, Jan 2019 to Oct 2026, retail costs (IEF months already read in R5-B)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    save(fig, FIG, "A4_account")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet("data/r5/daily.parquet")
    rf = bill_rate(d)
    intl = pd.read_parquet("data/r6/intl_daily.parquet")
    us = d.tsy10.dropna()
    head = subprocess.run(["git", "log", "--format=%h", "-1", "--", str(HERE / "PREREG.md")], capture_output=True,
                          text=True).stdout.strip()
    summ = {"prereg_commit": head}
    r1, D, Dres, P, Pres, usD = a1(intl, us)
    summ["A1"] = r1
    figs_a1(r1, D, Dres, P, Pres, usD)
    summ["A2"] = a2(d, rf)
    figs_a2(summ["A2"])
    etf = pd.read_parquet("data/r6/bond_etfs.parquet")
    summ["A3"] = a3(d, rf, etf)
    fig_a3(summ["A3"])
    summ["A4"], accts = a4(d, rf)
    fig_a4(accts)
    summ["configurations_examined"] = {"A1_gated": 1, "A1_ungated_views": 3, "A2_tables": 5, "A3_funds": 12,
                                       "A4_accounts": 4}
    (HERE / "report" / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps({"A1": {k: r1[k] for k in ("pass", "pass_items", "pooled", "pooled_us_adjusted", "per_market",
                                                "per_market_us_adjusted", "us_same_statistic", "ungated_k3_pooled")}},
                     indent=1))


if __name__ == "__main__":
    main()
