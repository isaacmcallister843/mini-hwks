"""R6-B: the turn of the month. Hold the market over the last trading day of a month and the first three of the next.

    .venv-arm\\Scripts\\python experiments/r6b_turn_of_month/analysis.py dev    (B0 + B1; rows to 2018-12-31)
    .venv-arm\\Scripts\\python experiments/r6b_turn_of_month/analysis.py test   (B2; refuses without a committed PREREG)
    .venv-arm\\Scripts\\python experiments/r6b_turn_of_month/analysis.py info   (after a STOP: information only, not a test)

Development: French daily market and bill rate, 1926-07-01 to 2018-12-31 (data/r5/free/ff3_daily.zip).
Output: report/summary_<mode>.json, report/figs/*.png.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import timing as T  # noqa: E402
from common.style import BLUE, ORANGE, GREEN, RED, INK2, VIOLET, plt, save  # noqa: E402

FIG = HERE / "report" / "figs"
DEV1 = "2018-12-31"
TEST0, TEST1 = "2019-01-01", "2026-11-25"


def french():
    raw = zipfile.ZipFile("data/r5/free/ff3_daily.zip").read("F-F_Research_Data_Factors_daily.csv").decode("latin1")
    rows = [ln for ln in raw.splitlines() if ln[:8].strip().isdigit() and len(ln.split(",")) == 5]
    d = pd.read_csv(io.StringIO("\n".join(rows)), header=None, names=["date", "mktrf", "smb", "hml", "rf"])
    d.index = pd.to_datetime(d.date.astype(str), format="%Y%m%d")
    return pd.DataFrame({"mkt": (d.mktrf + d.rf) / 100, "rf": d.rf / 100})


def tom_flags(idx):
    """1 on the last trading day of a month and the first three trading days of a month (the data's own dates)."""
    s = pd.Series(np.arange(len(idx)), index=idx)
    per = idx.to_period("M")
    first = s.groupby(per).transform("min")
    last = s.groupby(per).transform("max")
    pos_in = (s - first).values
    from_end = (last - s).values
    return pd.Series(((pos_in <= 2) | (from_end == 0)).astype(float), index=idx), pos_in, from_end


def windows(r, tom):
    """Compounded return of each 4-day TOM window (consecutive TOM days) and its first date."""
    out = []
    v, t = r.values, tom.values
    i = 0
    while i < len(v):
        if t[i] == 1:
            j = i
            while j < len(v) and t[j] == 1:
                j += 1
            out.append((r.index[i], float(np.prod(1 + v[i:j]) - 1), j - i))
            i = j
        else:
            i += 1
    w = pd.DataFrame(out, columns=["start", "ret", "days"]).set_index("start")
    return w[w.days == 4]


def core_stats(r, rf, tom, bench=None, cost_mult=1.0):
    """The four statistics: TOM and other-day means, inside minus outside (NW 10), window minus 4x other-day mean,
    alpha (research costs, idle cash at the bill rate)."""
    tom = tom.reindex(r.index)
    b, se = T.ols_nw(r.values, tom.values, 10)
    w = windows(r, tom)
    other = r[tom == 0].mean()
    pos = tom.shift(-1).fillna(0.0)                       # buy at the close before the first TOM day
    df = T.run(pos, r, costs=T.research_cost(r.index), mult=cost_mult, rf=rf, idle=rf)
    st = T.stats(df, bench=bench)
    return {"tom_mean_pct": float(r[tom == 1].mean() * 100), "other_mean_pct": float(other * 100),
            "in_minus_out_bp": float(b[1] * 1e4), "in_minus_out_t": float(b[1] / se[1]),
            "window_minus_4other_bp": float((w.ret.mean() - 4 * other) * 1e4), "windows": int(len(w)),
            "window_mean_bp": float(w.ret.mean() * 1e4), "window_sd_pct": float(w.ret.std() * 100),
            "alpha_ann_pct": st["alpha_ann"] * 100, "alpha_t": st["alpha_t"], "beta": st["beta"],
            "share_invested": st["share_invested"], "growth_of_1": st["growth_of_1"]}, df, w


def rel_profile(r, lo=-8, hi=8):
    f = pd.DataFrame({"r": r})
    f["i"] = np.arange(len(f))
    ends = f.groupby(f.index.to_period("M")).i.max().values[:-1]
    out = {}
    for j in range(lo, hi + 1):
        idx = ends + j
        idx = idx[(idx >= 0) & (idx < len(f))]
        v = f.r.values[idx]
        out[j] = (float(v.mean() * 1e4), float(v.std(ddof=1) / np.sqrt(len(v)) * 1e4))
    return out


DECADES = [(f"{y}s", f"{y}-01-01", f"{y + 9}-12-31") for y in range(1920, 2020, 10)]


def dev():
    ff = french().loc[:DEV1]
    tom, _, _ = tom_flags(ff.index)
    out = {}
    # B0
    b0 = {}
    for lab, a, b in (("1926-07..2005-12", "1926-07-01", "2005-12-31"), ("1926-07..1986-12", "1926-07-01", "1986-12-31"),
                      ("1987-01..2005-12", "1987-01-01", "2005-12-31")):
        s, _, _ = core_stats(ff.mkt.loc[a:b], ff.rf.loc[a:b], tom)
        b0[lab] = s
    g = b0["1926-07..2005-12"]
    b0["gate"] = {"tom_ge_0.12": g["tom_mean_pct"] >= 0.12, "other_within_0.02": abs(g["other_mean_pct"]) <= 0.02,
                  "t_ge_4": g["in_minus_out_t"] >= 4}
    b0["gate"]["pass"] = all(b0["gate"].values())
    b0["papers"] = {"McConnell-Xu 1926-2005 CRSP VW": "TOM 0.15% a day, other days about 0",
                    "secondary summary 1987-2005": "TOM 0.14%, other about -0.01%",
                    "Lakonishok-Smidt 1897-1986 Dow": "4 TOM days 0.47% vs 0.06% average 4 days"}
    out["B0"] = b0
    # B1
    r, rf = ff.mkt.loc["1987-01-01":], ff.rf.loc["1987-01-01":]
    s8718, df8718, w8718 = core_stats(r, rf, tom, bench=r)
    r2, rf2 = ff.mkt.loc["2006-01-01":], ff.rf.loc["2006-01-01":]
    s0618, _, _ = core_stats(r2, rf2, tom, bench=r2)
    ex = {}
    for lab, (a, b) in {"without Oct 1987": ("1987-10-01", "1987-10-31"),
                        "without Sep 2008 to Mar 2009": ("2008-09-01", "2009-03-31")}.items():
        rr = r.drop(r.loc[a:b].index)
        bb, se = T.ols_nw(rr.values, tom.reindex(rr.index).values, 10)
        ex[lab] = {"in_minus_out_bp": float(bb[1] * 1e4), "t": float(bb[1] / se[1])}
    gate = {"a": s8718["in_minus_out_bp"] >= 5 and s8718["in_minus_out_t"] >= 2.0,
            "b": s0618["in_minus_out_bp"] > 0 and s0618["in_minus_out_t"] >= 1.0 and s0618["alpha_ann_pct"] > 0,
            "c": s8718["alpha_t"] >= 2.0,
            "d": s8718["window_minus_4other_bp"] >= 15,
            "e": all(v["in_minus_out_bp"] >= 5 and v["t"] >= 2.0 for v in ex.values())}
    gate["all"] = all(gate.values())
    out["B1"] = {"1987-2018": s8718, "2006-2018": s0618, "exclusions": ex, "gate": gate}
    dec = {}
    for lab, a, b in DECADES:
        rr = ff.mkt.loc[a:b]
        if len(rr) < 500:
            continue
        s, _, _ = core_stats(rr, ff.rf.loc[a:b], tom, bench=rr)
        dec[lab] = {k: s[k] for k in ("tom_mean_pct", "other_mean_pct", "in_minus_out_bp", "in_minus_out_t",
                                      "window_minus_4other_bp", "alpha_ann_pct", "alpha_t", "beta")}
    out["by_decade"] = dec
    out["profiles_bp"] = {lab: rel_profile(ff.mkt.loc[a:b]) for lab, a, b in
                          (("1926-1986", "1926-07-01", "1986-12-31"), ("1987-2005", "1987-01-01", "2005-12-31"),
                           ("2006-2018", "2006-01-01", DEV1))}
    out["configurations_examined"] = 1
    return out


def fig_profile(profiles, name, title):
    n = len(profiles)
    fig, axs = plt.subplots(1, n, figsize=(4.3 * n, 3.4), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, (lab, p) in zip(axs, profiles.items()):
        js = sorted(p, key=int)
        ax.bar([int(j) for j in js], [p[j][0] for j in js], yerr=[p[j][1] for j in js], capsize=2,
               color=[ORANGE if int(j) in (0, 1, 2, 3) else BLUE for j in js])
        ax.axhline(0, color=INK2, lw=1)
        ax.set_title(lab, fontsize=9)
        ax.set_xlabel("trading day vs month's last (0); +1 = first of next")
    axs[0].set_ylabel("mean daily return, bp (±1 se)")
    fig.suptitle(title, fontsize=10)
    save(fig, FIG, name)


def fig_decades(dec):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    labs = list(dec)
    m = [dec[k]["in_minus_out_bp"] for k in labs]
    se = [dec[k]["in_minus_out_bp"] / dec[k]["in_minus_out_t"] for k in labs]
    ax.errorbar(range(len(labs)), m, yerr=se, fmt="o", color=BLUE, capsize=4, label="inside minus outside, bp a day")
    ax.plot(range(len(labs)), [dec[k]["alpha_ann_pct"] for k in labs], "s", color=ORANGE,
            label="alpha, % a year (idle cash at the bill rate)")
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(len(labs)), labs)
    ax.set_title("R6-B: the turn-of-the-month effect in the US market, by decade (French daily data)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, FIG, "B_decades")


def main(mode):
    FIG.mkdir(parents=True, exist_ok=True)
    if mode == "dev":
        out = dev()
        fig_profile(out["profiles_bp"], "B_profile", "R6-B development: US market return by day around month-end "
                    "(orange = the four turn-of-month days)")
        fig_decades(out["by_decade"])
        (HERE / "report" / "summary_dev.json").write_text(json.dumps(out, indent=1, default=str))
        print(json.dumps({k: out[k] for k in ("B0", "B1")}, indent=1, default=str))
        print(json.dumps(out["by_decade"], indent=0))
        return
    if mode in ("test", "info"):
        prereg = HERE / "PREREG.md"
        if mode == "test":
            ok = prereg.exists() and subprocess.run(["git", "log", "--format=%h", "-1", "--", str(prereg)],
                                                    capture_output=True, text=True).stdout.strip()
            if not ok:
                raise SystemExit("refused: PREREG.md is not committed")
        test(mode)


def test(mode):
    d = pd.read_parquet("data/r5/daily.parquet")
    rf = d.rf.copy()
    last = rf.last_valid_index()
    rf.loc[rf.index > last] = (d.dtb3.ffill() / 100 / 252).loc[rf.index > last]
    idx = d.loc[TEST0:TEST1].index
    r = d.spy_tr.loc[idx]
    tom, _, _ = tom_flags(d.loc["2018-12-01":TEST1].index)
    tom = tom.reindex(idx)
    # windows from the turn of Jan/Feb 2019: the first TOM day counted is 2019-01-31
    tom.loc[:"2019-01-30"] = 0.0
    s, df, w = core_stats(r, rf.loc[idx], tom, bench=r)
    s2, _, _ = core_stats(r, rf.loc[idx], tom, bench=r, cost_mult=2.0)
    ex = df.drop(df.loc["2020-02-26":"2020-04-06"].index)       # turns Feb/Mar and Mar/Apr 2020 (whole windows)
    ste = T.stats(ex, bench=r.reindex(ex.index))
    other = r[tom == 0].mean()
    yrs = {}
    for y in range(2019, 2027):
        ry, ty = r.loc[str(y)], tom.loc[str(y)]
        wy = windows(ry, ty)
        yrs[y] = float((wy.ret.mean() - 4 * ry[ty == 0].mean()) * 1e4) if len(wy) else np.nan
    # shifts: 4-day windows starting 4..14 trading days after the real one starts
    pos_all = np.where(tom.values == 1)[0]
    starts = [i for i in pos_all if i == 0 or tom.values[i - 1] == 0]
    real = np.mean([np.prod(1 + r.values[i:i + 4]) - 1 for i in starts if i + 4 <= len(r)])
    shifts = {}
    for k in range(4, 15):
        v = [np.prod(1 + r.values[i + k:i + k + 4]) - 1 for i in starts if i + k + 4 <= len(r)]
        shifts[k] = float(np.mean(v) * 1e4)
    n_higher = sum(v > real * 1e4 for v in shifts.values())
    # retail
    cst = T.retail_cost(d.spy_c.loc[idx].ffill(), V=2500)
    dfr = T.run(tom.shift(-1).fillna(0), r, costs=cst, rf=rf.loc[idx], idle=None)
    bills = float((1 + rf.loc[idx]).prod() * 2500)
    retail_end = float((1 + dfr.R).prod() * 2500)
    q = d.qqq_tr.loc[idx]
    bq, seq = T.ols_nw(q.values, tom.values, 10)
    items = {"1": s["alpha_ann_pct"] > 0 and s["alpha_t"] >= 2.0,
             "2": s["in_minus_out_bp"] > 0 and s["in_minus_out_t"] >= 1.65,
             "3": s["window_minus_4other_bp"] >= 15,
             "4": sum(v > 0 for v in yrs.values()) >= 5 and ste["alpha_ann"] > 0 and s2["alpha_ann_pct"] > 0,
             "5": n_higher <= 1, "6": retail_end > bills, "7": bq[1] > 0}
    out = {"mode": mode, "label": "TEST (pre-registered)" if mode == "test" else "INFORMATION ONLY, NOT A TEST",
           "stats": s, "costs_doubled_alpha_pct": s2["alpha_ann_pct"], "alpha_ex_2020_pct": ste["alpha_ann"] * 100,
           "years_window_minus_4other_bp": yrs, "shift_means_bp": shifts, "real_window_bp": float(real * 1e4),
           "shifts_higher": int(n_higher), "retail_end_usd": retail_end, "bills_end_usd": bills,
           "retail_usd_per_year": (retail_end - 2500) / (len(idx) / 252), "qqq_in_minus_out_bp": float(bq[1] * 1e4),
           "qqq_t": float(bq[1] / seq[1]), "items": items, "pass": all(items.values()),
           "worst_window": [str(w.ret.idxmin().date()), float(w.ret.min() * 2500)],
           "best_window": [str(w.ret.idxmax().date()), float(w.ret.max() * 2500)], "windows": int(len(w)),
           "profile_bp": rel_profile(r)}
    (HERE / "report" / f"summary_{mode}.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "profile_bp"}, indent=1, default=str))
    tag = "test" if mode == "test" else "info"
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot((1 + df.R).cumprod(), color=BLUE, label="rule: SPY 4 days a month, idle cash at the bill rate, 2 bp a side")
    ax.plot((1 + r).cumprod(), color=INK2, label="buy and hold SPY")
    ax.plot((1 + rf.loc[idx]).cumprod(), color=GREEN, label="bills")
    ax.set_yscale("log")
    ax.set_title(f"R6-B, 2019-2026 ({out['label'].lower()})")
    ax.legend(frameon=False, fontsize=8)
    save(fig, FIG, f"B_equity_{tag}")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(list(shifts), list(shifts.values()), color=BLUE)
    ax.axhline(real * 1e4, color=ORANGE, lw=2, label=f"real window: {real * 1e4:.1f} bp")
    ax.set_xlabel("window starts this many trading days after the real one")
    ax.set_ylabel("mean 4-day return, bp")
    ax.set_title(f"R6-B shift check, SPY 2019-2026 ({out['label'].lower()})")
    ax.legend(frameon=False, fontsize=8)
    save(fig, FIG, f"B_shift_{tag}")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.hist(w.ret * 2500, bins=30, color=BLUE)
    ax.set_xlabel("dollars per window on a $2,500 sleeve")
    ax.set_title(f"R6-B window returns ({out['label'].lower()}); worst {out['worst_window'][0]}: "
                 f"${out['worst_window'][1]:.0f}, best {out['best_window'][0]}: ${out['best_window'][1]:.0f}", fontsize=9)
    save(fig, FIG, f"B_hist_{tag}")


if __name__ == "__main__":
    main(sys.argv[1])
