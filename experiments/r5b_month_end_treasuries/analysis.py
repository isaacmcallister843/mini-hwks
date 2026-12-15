"""R5-B: the month-end bid. Hold a Treasury ETF only over the last k trading days of each month.

    .venv-arm\\Scripts\\python experiments/r5b_month_end_treasuries/analysis.py dev    (B0 + B1; rows to 2018-12-31)
    .venv-arm\\Scripts\\python experiments/r5b_month_end_treasuries/analysis.py test   (B2; needs a committed PREREG.md)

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
from common.style import BLUE, ORANGE, GREEN, RED, INK2, plt, save, setup_logging  # noqa: E402

REP, RES = HERE / "report", HERE / "results"
FIG = REP / "figs"
DEV1 = "2018-12-31"
TEST0, TEST1 = "2019-01-01", "2026-10-31"
PAPER_T1 = {"last_k": {1: (0.14, 0.03), 2: (0.20, 0.04), 3: (0.25, 0.05), 4: (0.24, 0.06), 5: (0.28, 0.06)},
            "rest": {1: (0.19, 0.14), 2: (0.13, 0.13), 3: (0.07, 0.13), 4: (0.10, 0.13), 5: (0.06, 0.12)}}
PAPER_T4_K3 = {"1990-94": 0.15, "1995-2000": 0.25, "2000-04": 0.30, "2005-09": 0.21, "2010-14": 0.33, "2015-19": 0.27}
log = print


def tstat(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()), float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))), int(len(x))


def frame(d, ret, rf):
    """Per-day frame with month id, position relative to month-end (0 = last trading day), and the global index."""
    f = pd.DataFrame({"r": ret, "rf": rf}).dropna(subset=["r"])
    f["m"] = f.index.to_period("M")
    f["k"] = d.eom_k.reindex(f.index)
    f["i"] = np.arange(len(f))
    return f


def month_windows(f, k, shift=0):
    """Window of month m: the k trading days ending ``shift`` trading days before the month's last trading day
    (global trading-day positions, so a shifted window may start in the previous month). Returns per month:
    compounded return, compounded bill, and the excess."""
    ends = f.groupby("m").i.max()
    ends = ends[f.groupby("m").k.min() == 0]          # complete months only
    r, rf = f.r.values, f.rf.values
    rows = []
    for m, e in ends.items():
        a, b = e - shift - k + 1, e - shift
        if a < 1:
            continue
        g = np.prod(1 + r[a:b + 1]) - 1
        bill = np.prod(1 + rf[a:b + 1]) - 1
        rows.append((m, g, bill, g - bill, a, b))
    return pd.DataFrame(rows, columns=["m", "ret", "bill", "ex", "a", "b"]).set_index("m")


def rest_of_month(f, k):
    out = {}
    for m, g in f.groupby("m"):
        if g.k.min() != 0:
            continue
        x = g[g.k >= k]
        out[m] = (np.prod(1 + x.r) - 1) - (np.prod(1 + x.rf) - 1)
    return pd.Series(out)


def in_minus_out(f, k):
    """Per month: mean daily excess return inside the window minus the mean outside it (same month)."""
    out = {}
    for m, g in f.groupby("m"):
        if g.k.min() != 0:
            continue
        ex = g.r - g.rf
        ins = g.k < k
        out[m] = ex[ins].mean() - ex[~ins].mean()
    return pd.Series(out)


def rel_profile(f, lo=-10, hi=10):
    """Mean daily excess return by trading day relative to month-end (0 = last day, +1 = first day of next month)."""
    ends = f.groupby("m").i.max()[f.groupby("m").k.min() == 0].values
    ex = (f.r - f.rf).values
    res = {}
    for j in range(lo, hi + 1):
        idx = ends + j
        idx = idx[(idx >= 0) & (idx < len(f))]
        v = ex[idx]
        res[j] = (v.mean(), v.std(ddof=1) / np.sqrt(len(v)))
    return res


def b0(d):
    rf = d.rf
    f = frame(d, d.tsy10, rf)
    out = {}
    for per, (a, b) in {"1990-2018": ("1990-01-01", DEV1), "1972-1989": ("1972-01-01", "1989-12-31")}.items():
        g = f.loc[a:b].copy()
        g["i"] = np.arange(len(g))
        rows = {}
        for k in range(1, 6):
            w = month_windows(g, k)
            ro = rest_of_month(g, k)
            m, t, n = tstat(w.ex * 100)
            m2, t2, _ = tstat(ro * 100)
            rows[k] = {"window_mean_pct": m, "t": t, "months": n, "rest_mean_pct": m2, "rest_t": t2}
        out[per] = rows
    blocks = {}
    for lab, a, b in (("1972-74", "1972", "1974"), ("1975-79", "1975", "1979"), ("1980-84", "1980", "1984"),
                      ("1985-89", "1985", "1989"), ("1990-94", "1990", "1994"), ("1995-99", "1995", "1999"),
                      ("2000-04", "2000", "2004"), ("2005-09", "2005", "2009"), ("2010-14", "2010", "2014"),
                      ("2015-18", "2015", "2018")):
        g = f.loc[a:b].copy()
        g["i"] = np.arange(len(g))
        w = month_windows(g, 3)
        blocks[lab] = tstat(w.ex * 100)
    out["blocks_k3_pct"] = blocks
    out["paper_table1_10yr"] = PAPER_T1
    out["paper_table4_10yr_k3"] = PAPER_T4_K3
    g = out["1990-2018"][3]
    out["gate"] = {"k3_mean_pct": g["window_mean_pct"], "k3_t": g["t"], "pass": g["window_mean_pct"] >= 0.12 and g["t"] >= 3.0}
    return out


def b1(d, slopes):
    out = {}
    for inst, (col, slope) in {"IEF": ("tsy10", slopes["IEF"]), "TLT": ("tsy20", slopes["TLT"])}.items():
        # ETF proxy: slope x (zero-coupon excess return) + bill
        proxy = slope * (d[col] - d.rf) + d.rf
        f = frame(d, proxy, d.rf)
        for k in (3, 5):
            w = month_windows(f, k)
            a = tstat(w.ex.loc["1990-01":"2018-12"] * 100)
            b = tstat(w.ex.loc["2009-01":"2018-12"] * 100)
            dif = in_minus_out(f.loc["2009":"2018"], k)
            c = tstat(dif * 1e4)
            gross_bp = float(w.ret.loc["2009-01":"2018-12"].mean() * 1e4)
            # (e) the ETF's own windows May-December 2018 (no gate)
            col_tr = f"{inst.lower()}_tr"
            fe = frame(d.loc["2018-05-01":DEV1], d[col_tr].loc["2018-05-01":DEV1], d.rf.loc["2018-05-01":DEV1])
            we = month_windows(fe, k)
            gate = {"a": a[0] > 0 and a[1] >= 3.0, "b": b[0] > 0 and b[1] >= 2.0, "c": c[0] > 0 and c[1] >= 2.0,
                    "d": gross_bp >= 15}
            gate["all"] = all(gate.values())
            out[f"{inst} k={k}"] = {"1990_2018_pct": a, "2009_2018_pct": b, "in_minus_out_2009_2018_bp_per_day": c,
                                    "expected_gross_per_rt_bp_2009_2018": gross_bp,
                                    "etf_own_windows_2018_05_12_pct": [round(x * 100, 3) for x in we.ex.values],
                                    "etf_own_mean_2018_pct": float(we.ex.mean() * 100) if len(we) else None,
                                    "gate": gate}
    passing = [k for k, v in out.items() if v["gate"]["all"]]
    frozen = None
    if passing:
        frozen = sorted(passing, key=lambda k: (-out[k]["2009_2018_pct"][1], 0 if "k=3" in k else 1,
                                                0 if "IEF" in k else 1))[0]
    return {"configs": out, "passing": passing, "frozen": frozen, "slopes_used": slopes,
            "configurations_examined": 4 + 10}


def fig_profile(panels, name):
    fig, axs = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4), squeeze=False)
    for ax, (title, prof, k) in zip(axs[0], panels):
        js = sorted(prof)
        m = np.array([prof[j][0] for j in js]) * 1e4
        se = np.array([prof[j][1] for j in js]) * 1e4
        col = [GREEN if -k < j <= 0 else BLUE for j in js]
        ax.bar(js, m, color=col, yerr=1.96 * se, capsize=2, ecolor=INK2)
        ax.axhline(0, color=INK2, lw=.8)
        ax.axvline(0.5, color=RED, ls="--", lw=1)
        ax.set_xlabel("trading day relative to month-end (0 = last day)")
        ax.set_ylabel("mean daily excess return, bp")
        ax.set_title(title, fontsize=10)
    save(fig, FIG, name)


def main():
    global log
    stage = sys.argv[1]
    RES.mkdir(parents=True, exist_ok=True)
    log = setup_logging(RES / "analysis.log", "r5b").info
    d_all = pd.read_parquet("data/r5/daily.parquet")
    t0 = json.load(open(HERE.parent / "r5_task0_daily/report/summary.json"))
    slopes = {"IEF": t0["T4"]["ief_tr~tsy10"]["slope"], "TLT": t0["T4"]["tlt_tr~tsy20"]["slope"]}
    sp = REP / "summary.json"
    summ = json.loads(sp.read_text()) if sp.exists() else {}
    if stage == "dev":
        d = d_all.loc[:DEV1]
        summ["B0"] = b0(d)
        log(json.dumps(summ["B0"]["gate"]))
        summ["B1"] = b1(d, slopes)
        log(json.dumps({k: v["gate"] for k, v in summ["B1"]["configs"].items()}))
        log(f"frozen {summ['B1']['frozen']}")
        if not summ["B0"]["gate"]["pass"]:
            summ["decision"] = "STOP at B0"
        elif not summ["B1"]["passing"]:
            summ["decision"] = "STOP at B1"
        f = frame(d, d.tsy10, d.rf)
        fz = summ["B1"]["frozen"] or "IEF k=3"
        k = int(fz[-1])
        fig_profile([("development 1990-2018: 10-year zero", rel_profile(f.loc["1990":DEV1].assign(i=lambda x: np.arange(len(x)))), k),
                     ("development 2009-2018: 10-year zero", rel_profile(f.loc["2009":DEV1].assign(i=lambda x: np.arange(len(x)))), k)],
                    "B_profile_dev")
        summ["stage_done"] = "dev"
    elif stage == "test":
        pre = HERE / "PREREG.md"
        tracked = subprocess.run(["git", "log", "--format=%H", "--", str(pre)], capture_output=True, text=True).stdout.split()
        if not pre.exists() or not tracked:
            raise SystemExit("PREREG.md is not committed: refusing to read test rows")
        summ["prereg_commit"] = tracked[-1]
        summ["B2"] = test(d_all, summ["B1"]["frozen"], summ)
        log(json.dumps(summ["B2"]["items"]))
        summ["decision"] = summ["B2"]["verdict"]
        summ["stage_done"] = "test"
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(summ, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def etf_frame(d, sym, a, b):
    rf = d.rf.fillna(d.dtb3.ffill() / 100 / 360 * d.index.to_series().diff().dt.days.fillna(1))
    x = d.loc[:b]
    f = frame(x, x[f"{sym}_tr"], rf.loc[:b])
    return f


def test(d, frozen, summ):
    inst, k = frozen.split(" k=")
    k = int(k)
    sym = inst.lower()
    other = "tlt" if sym == "ief" else "ief"
    f = etf_frame(d, sym, TEST0, TEST1)
    w_all = month_windows(f, k)
    w = w_all.loc["2019-01":"2026-10"]
    cost = 4e-4                                               # 2 bp a side, one round trip a month
    net = w.ex - cost
    out = {"instrument": inst, "k": k, "months": int(len(w))}
    out["net_ex"] = tstat(net * 100)
    out["gross_ret_bp"] = float(w.ret.mean() * 1e4)
    out["gross_ex_bp"] = float(w.ex.mean() * 1e4)
    dif = in_minus_out(f.loc["2019-01-01":TEST1], k)
    out["in_minus_out_bp_per_day"] = tstat(dif * 1e4)
    yr = w.ex.groupby(w.index.year).mean()
    out["years_mean_ex_pct"] = {int(y): float(v * 100) for y, v in yr.items()}
    ex_mar = w.ex.drop(pd.Period("2020-03", "M"))
    out["mean_ex_without_mar2020_bp"] = float(ex_mar.mean() * 1e4)
    out["net_costs_doubled_bp"] = float((w.ex - 2 * cost).mean() * 1e4)
    shifts = {}
    for s in range(0, 21):
        ws = month_windows(f, k, shift=s).loc["2019-01":"2026-10"]
        shifts[s] = float(ws.ex.mean() * 1e4)
    out["shift_means_bp"] = shifts
    higher = sum(v > shifts[0] for s, v in shifts.items() if s > 0)
    # retail: $2,500 in the ETF for the window, real commissions
    px = d[f"{sym}_c"]
    kb, ks = T.retail_cost(px, V=2500.0)
    pl = []
    for m, row in w.iterrows():
        a, b = int(row.a), int(row.b)
        buy_day = f.index[a - 1]
        sell_day = f.index[b]
        pl.append(2500 * (row.ret - kb.loc[buy_day] - ks.loc[sell_day]))
    out["retail_profit_usd"] = float(np.sum(pl))
    out["retail_profit_per_year_usd"] = float(np.sum(pl) / (len(w) / 12))
    out["retail_worst_window_usd"] = float(np.min(pl))
    fo = etf_frame(d, other, TEST0, TEST1)
    wo = month_windows(fo, k).loc["2019-01":"2026-10"]
    out["other_etf_mean_ex_bp"] = float(wo.ex.mean() * 1e4)
    out["other_etf"] = tstat(wo.ex * 100)
    # item 8: ex-distribution dates inside windows
    exd = d.index[(d[f"{sym}_div"].fillna(0) > 0)]
    inside = []
    for m, row in w.iterrows():
        days = f.index[int(row.a):int(row.b) + 1]
        inside += [str(x.date()) for x in days if x in exd]
    out["ex_dates_inside_windows"] = inside
    dec = w[[p.month == 12 for p in w.index]]
    out["december_windows"] = {str(m): [str(f.index[int(r.a)].date()), str(f.index[int(r.b)].date())] for m, r in dec.iterrows()}
    qe = [p.month in (3, 6, 9, 12) for p in w.index]
    out["quarter_end_mean_ex_bp"] = float(w.ex[qe].mean() * 1e4)
    out["other_month_end_mean_ex_bp"] = float(w.ex[[not q for q in qe]].mean() * 1e4)
    items = {"1": out["net_ex"][0] > 0 and out["net_ex"][1] >= 2.0,
             "2": out["in_minus_out_bp_per_day"][0] > 0 and out["in_minus_out_bp_per_day"][1] >= 1.65,
             "3": out["gross_ret_bp"] >= 15,
             "4": sum(v > 0 for v in yr.values) >= 5 and out["mean_ex_without_mar2020_bp"] > 0 and out["net_costs_doubled_bp"] > 0,
             "5": higher <= 1,
             "6": out["retail_profit_usd"] > 0,
             "7": out["other_etf_mean_ex_bp"] > 0,
             "8": True}             # distributions are added on their ex-dates by construction (ief_tr / tlt_tr)
    out["items"] = items
    out["shifted_windows_higher"] = higher
    core = all(items[i] for i in "123456")
    if core and items["7"]:
        out["verdict"] = "PASS"
    elif core:
        out["verdict"] = "PASS with warning (item 7)"
    elif not items["1"]:
        out["verdict"] = "FAIL at item 1"
    else:
        out["verdict"] = "FAIL at item " + ",".join(i for i in "23456" if not items[i])
    figs_test(d, f, w, k, shifts, sym, out, summ)
    return out


def figs_test(d, f, w, k, shifts, sym, out, summ):
    dd = d.loc[:DEV1]
    fz = frame(dd, dd.tsy10, dd.rf).loc["1990":DEV1]
    fz["i"] = np.arange(len(fz))
    ft = f.loc["2019-01-01":TEST1].copy()
    ft["i"] = np.arange(len(ft))
    fe = frame(d.loc["2018-05-01":DEV1], d[f"{sym}_tr"].loc["2018-05-01":DEV1], d.rf.loc["2018-05-01":DEV1])
    fig_profile([("development 1990-2018: 10-year zero (synthetic)", rel_profile(fz), k),
                 (f"test 2019-2026: {sym.upper()} (ETF closes)", rel_profile(ft), k)], "B_profile")
    # blocks 1972-2026, k fixed
    rows = []
    fz2 = frame(d.loc[:DEV1], d.tsy10.loc[:DEV1], d.rf.loc[:DEV1])
    slope = summ["B1"]["slopes_used"][sym.upper()]
    for a in range(1972, 2027, 5):
        b = min(a + 4, 2026)
        if b <= 2018:
            g = fz2.loc[str(a):str(b)].copy()
            g["i"] = np.arange(len(g))
            x = month_windows(g, k).ex * slope * 1e4
            src = "dev"
        else:
            x = w.ex.loc[str(max(a, 2019)):str(b)] * 1e4
            if a < 2019:
                g = fz2.loc[str(a):"2018"].copy()
                g["i"] = np.arange(len(g))
                x = pd.concat([month_windows(g, k).ex * slope * 1e4, x])
            src = "test" if a >= 2019 else "mixed"
        rows.append((f"{a}-{str(b)[2:]}", x.mean(), x.std(ddof=1) / np.sqrt(len(x)), src))
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, (lab, m, se, src) in enumerate(rows):
        ax.bar(i, m, yerr=1.96 * se, color={"dev": BLUE, "test": ORANGE, "mixed": GREEN}[src], capsize=3, ecolor=INK2)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows], rotation=30)
    ax.axhline(0, color=INK2, lw=.8)
    ax.set_ylabel(f"mean window excess return, bp ({sym.upper()}-sized)")
    ax.set_title(f"Last {k} days of the month, by five-year block (blue: synthetic x {slope:.2f}; orange: ETF test; green: 2015-19 mixed)")
    save(fig, FIG, "B_blocks")
    out["blocks_bp"] = {r[0]: [float(r[1]), float(r[2]), r[3]] for r in rows}
    # histogram
    gz = month_windows(fz, k).ex * slope * 1e4
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].hist(gz, bins=40, color=BLUE, alpha=.8)
    axs[0].set_title(f"development 1990-2018 (synthetic, n={len(gz)}), mean {gz.mean():.1f} bp")
    tx = w.ex * 1e4
    axs[1].hist(tx, bins=30, color=ORANGE, alpha=.8)
    axs[1].set_title(f"test 2019-2026-10 ({sym.upper()}, n={len(tx)}), mean {tx.mean():.1f} bp\n"
                     f"worst {tx.idxmin()} {tx.min():.0f} bp, best {tx.idxmax()} {tx.max():.0f} bp", fontsize=9)
    for ax in axs:
        ax.axvline(0, color=INK2, lw=.8)
        ax.set_xlabel("window excess return, bp")
    out["worst_window"] = [str(tx.idxmin()), float(tx.min())]
    out["best_window"] = [str(tx.idxmax()), float(tx.max())]
    save(fig, FIG, "B_hist")
    # equity: window rule vs holding the ETF all month
    pos = pd.Series(0.0, index=f.index)
    for m, row in month_windows(f, k).iterrows():
        pos.iloc[int(row.a) - 1:int(row.b)] = 1.0
    idx = f.loc["2019-01-01":TEST1].index
    run = T.run(pos.loc[idx], f.r.loc[idx], costs=T.research_cost(idx))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot((1 + run.R).cumprod(), color=BLUE, label=f"last {k} days only, net of 2 bp a side")
    ax.plot((1 + f.r.loc[idx]).cumprod(), color=INK2, lw=1.2, label=f"{sym.upper()} held all month")
    ax.legend()
    ax.set_title("Test period: growth of $1")
    save(fig, FIG, "B_equity")
    out["equity_end"] = {"rule": float((1 + run.R).prod()), "hold": float((1 + f.r.loc[idx]).prod())}
    fig, ax = plt.subplots(figsize=(9, 4))
    xs = sorted(shifts)
    ax.bar(xs, [shifts[s] for s in xs], color=[GREEN if s == 0 else INK2 for s in xs])
    ax.axhline(0, color=INK2, lw=.8)
    ax.set_xlabel("window shifted this many trading days earlier (0 = the real window)")
    ax.set_ylabel("mean window excess return, bp")
    ax.set_title("Pass-rule item 5: the real window against 20 earlier ones (test)")
    save(fig, FIG, "B_shift")


if __name__ == "__main__":
    main()
