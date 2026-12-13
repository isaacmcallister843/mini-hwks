"""E3 stage A: is last-half-hour index momentum still there? (SPY 1-minute bars, 2019-2026)

    .venv-arm\\Scripts\\python experiments/e3_intraday_momentum/stage_a.py

Writes results/stage_a_days.csv (one row per kept day), report/figs/A*.png and
the stage A block of report/summary.json. See docs/experiments/03_*.md.

Deviation from the spec, stated: C_prev is the close of the last regular-session
bar of the previous *trading* day (even if that day is itself dropped), because
using the previous *kept* day would carry the dividend drop of a dropped ex-dividend
day into the next day's r_ROD.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.style import (BLUE, GREEN, INK, INK2, ORANGE, RED, VIOLET, mean_se_t, plt,  # noqa: E402
                          save, setup_logging)

HERE = Path(__file__).resolve().parent
RES, REP = HERE / "results", HERE / "report"
FIGS = REP / "figs"
BARS = Path("data/e3/spy_ohlcv1m.csv.gz")


def third_friday(y, m):
    d = pd.Timestamp(y, m, 15)
    return d + pd.Timedelta(days=(4 - d.weekday()) % 7)


def build_days(bars: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(bars["ts_event"], utc=True).dt.tz_convert("America/New_York")
    bars = bars.assign(date=ts.dt.date, hm=ts.dt.hour * 100 + ts.dt.minute)
    reg = bars[(bars.hm >= 930) & (bars.hm < 1600)]
    rows = []
    for d, g in reg.groupby("date", sort=True):
        g = g.set_index("hm")
        last_close = float(g["close"].iloc[-1])

        def close_at(hm):  # last bar at or before hm
            s = g.loc[:hm, "close"]
            return float(s.iloc[-1]) if len(s) else np.nan

        def open_from(hm):  # first bar at or after hm
            s = g.loc[hm:, "open"]
            return float(s.iloc[0]) if len(s) else np.nan
        v_am = g.loc[:1259, "volume"].median()
        v_pm = g.loc[1305:, "volume"].median() if len(g.loc[1305:]) else 0.0
        rows.append({"date": pd.Timestamp(d), "last_hm": int(g.index.max()), "n_bars": len(g),
                     "pm_volume_ratio": float(v_pm / v_am) if v_am > 0 else np.nan,
                     "c0959": close_at(959), "c1529": close_at(1529), "o1531": open_from(1531),
                     "c1559": close_at(1559), "has1559": 1559 in g.index, "last_close": last_close})
    df = pd.DataFrame(rows)
    df["C_prev"] = df["last_close"].shift(1)
    exdiv = {third_friday(y, m) for y in range(2018, 2027) for m in (3, 6, 9, 12)}
    # Half days close at 13:00; Nasdaq still prints after-hours trades, so detect
    # them by the collapse of volume after 13:05 rather than by missing bars.
    # 0.32 separates all 16 calendar half days 2019-2026 (Jul 3, day after
    # Thanksgiving, Dec 24) from every full day (next lowest ratio 0.36).
    df["half_day"] = (df["last_hm"] < 1505) | (df["pm_volume_ratio"] < 0.32)
    df["ex_div"] = df["date"].isin(exdiv)
    df["prev_half_day"] = df["half_day"].shift(1, fill_value=False)
    keep = ~df.half_day & ~df.ex_div & df.C_prev.notna() & df.has1559
    df["kept"] = keep
    df["r_ROD"] = df.c1529 / df.C_prev - 1
    df["r_FH"] = df.c0959 / df.C_prev - 1
    df["r_LH"] = df.c1559 / df.o1531 - 1
    df["cost"] = 0.5 / (10 * df.c1529)
    return df


def rule_returns(k: pd.DataFrame, cost_mult=1.0) -> dict:
    absmed = k["r_ROD"].abs().rolling(60, min_periods=60).median().shift(1)
    pos = {
        "A1": np.sign(k.r_ROD),
        "A2": np.sign(k.r_FH),
        "A3": np.sign(k.r_ROD).where(k.r_ROD.abs() > absmed, 0.0).where(absmed.notna(), np.nan),
    }
    out = {}
    for name, p in pos.items():
        gross = p * k.r_LH
        cost = p.abs() * k.cost * cost_mult
        out[name] = pd.DataFrame({"pos": p, "gross": gross, "cost": cost, "net": gross - cost})
    return out


def stats(r: pd.DataFrame) -> dict:
    r = r.dropna()
    bp = 1e4
    gm, _, gt = mean_se_t(r.gross * bp)
    nm, _, nt = mean_se_t(r.net * bp)
    traded = r.pos != 0
    return {"days": int(len(r)), "share_traded": float(traded.mean()),
            "gross_bp": gm, "gross_t": gt, "cost_bp": float((r.cost * bp).mean()),
            "net_bp": nm, "net_t": nt,
            "sharpe": float(r.net.mean() / r.net.std(ddof=1) * np.sqrt(252)),
            "hit_rate": float((r.gross[traded] > 0).mean()),
            "worst_day_bp": float(r.net.min() * bp),
            "worst_month_bp": float(r.net.groupby(r.index.to_period("M")).sum().min() * bp)}


def main():
    log = setup_logging(RES / "stage_a.log", "e3a")
    bars = pd.read_csv(BARS)
    log.info("loaded %d bars", len(bars))
    df = build_days(bars)
    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES / "stage_a_days.csv", index=False)
    k = df[df.kept].set_index("date")
    log.info("%d days, %d kept (%d half days, %d ex-div dropped)", len(df), len(k),
             df.half_day.sum(), df.ex_div.sum())

    res = {"n_days_total": int(len(df)), "n_days_kept": int(len(k)),
           "n_half_days": int(df.half_day.sum()), "n_ex_div": int(df.ex_div.sum()),
           "first_day": str(k.index.min().date()), "last_day": str(k.index.max().date()),
           "mean_cost_bp": float(k.cost.mean() * 1e4), "sd_r_LH_bp": float(k.r_LH.std() * 1e4)}
    rr = rule_returns(k)
    rr2 = rule_returns(k, cost_mult=2.0)
    res["rules"] = {n: stats(r) for n, r in rr.items()}
    res["rules_cost_x2"] = {n: stats(r) for n, r in rr2.items()}
    by_year = {}
    for n, r in rr.items():
        g = r.dropna().groupby(r.dropna().index.year)
        by_year[n] = {int(y): {"gross_bp": float(x.gross.mean() * 1e4), "net_bp": float(x.net.mean() * 1e4),
                               "days": int(len(x))} for y, x in g}
    res["by_year"] = by_year
    for x in ("r_ROD", "r_FH"):
        c = np.corrcoef(k[x], k.r_LH)[0, 1]
        b = np.polyfit(k[x], k.r_LH, 1)
        res[f"corr_{x}_rLH"] = float(c)
        res[f"r2_{x}_rLH"] = float(c ** 2)
        res[f"slope_{x}_rLH"] = float(b[0])
    # sign agreement: is r_ROD's sign predictive beyond chance?
    a1, a2 = res["rules"]["A1"], res["rules"]["A2"]
    res["stop_condition_1_triggered"] = bool(a1["gross_bp"] <= 0 and a2["gross_bp"] <= 0)
    res["tradeable_without_model"] = {n: bool(s["net_t"] >= 3) for n, s in res["rules_cost_x2"].items()}
    log.info(json.dumps(res["rules"], indent=1))

    # ---------------------------------------------------------- figures
    fig, ax = plt.subplots(figsize=(10, 4.2))
    cols = {"A1": BLUE, "A2": ORANGE, "A3": VIOLET}
    for n, r in rr.items():
        r = r.dropna()
        ax.plot(r.index, r.net.cumsum() * 1e4, color=cols[n], lw=1.6,
                label=f"{n} net (mean {res['rules'][n]['net_bp']:+.2f} bp/day, t {res['rules'][n]['net_t']:.1f})")
        ax.plot(r.index, r.gross.cumsum() * 1e4, color=cols[n], lw=0.8, ls=":")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("cumulative return, basis points")
    ax.set_title("Last-half-hour momentum on SPY: cumulative net (solid) and gross (dotted)")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, FIGS, "A1_cumulative")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, x, lab in [(axes[0], "r_ROD", "day so far at 15:30 (r_ROD)"),
                       (axes[1], "r_FH", "first half hour incl. overnight (r_FH)")]:
        xs, ys = k[x] * 1e4, k.r_LH * 1e4
        ax.scatter(xs, ys, s=5, alpha=0.35, color=BLUE, lw=0)
        b = np.polyfit(xs, ys, 1)
        g = np.linspace(xs.quantile(0.005), xs.quantile(0.995), 50)
        ax.plot(g, np.polyval(b, g), color=RED, lw=1.5)
        ax.set_xlim(xs.quantile(0.005), xs.quantile(0.995))
        ax.set_ylim(ys.quantile(0.005), ys.quantile(0.995))
        ax.set_xlabel(f"{lab}, bp")
        ax.set_title(f"R-squared {res[f'r2_{x}_rLH'] * 100:.2f}%  (published 1993-2013: about 1.6%)", fontsize=9)
    axes[0].set_ylabel("last half hour 15:31-16:00, bp")
    fig.suptitle("Does the day so far predict the last half hour?", y=1.02)
    fig.tight_layout()
    save(fig, FIGS, "A2_scatter")

    fig, ax = plt.subplots(figsize=(10, 3.8))
    years = sorted(by_year["A1"])
    w = 0.27
    for i, n in enumerate(["A1", "A2", "A3"]):
        v = [by_year[n].get(y, {}).get("net_bp", np.nan) for y in years]
        ax.bar(np.arange(len(years)) + (i - 1) * w, v, width=w, color=cols[n], label=n)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(years)), years)
    ax.set_ylabel("mean net, bp per day")
    ax.set_title("By year: is the effect stable or did it fade?")
    ax.legend(fontsize=8)
    save(fig, FIGS, "A3_by_year")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    names = ["A1", "A2", "A3"]
    for j, (lab, src, c) in enumerate([("costs x1", res["rules"], GREEN), ("costs x2", res["rules_cost_x2"], RED)]):
        ax.bar(np.arange(3) + (j - 0.5) * 0.35, [src[n]["net_bp"] for n in names], width=0.35, color=c, label=lab)
    ax.bar(np.arange(3) - 0.7, [res["rules"][n]["gross_bp"] for n in names], width=0.35, color=INK2, label="gross")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(np.arange(3) - 0.35, names)
    ax.set_ylabel("bp per day")
    ax.set_title("Gross, net and net with doubled costs")
    ax.legend(fontsize=8)
    save(fig, FIGS, "A4_cost_sensitivity")

    REP.mkdir(parents=True, exist_ok=True)
    sp = REP / "summary.json"
    summ = json.loads(sp.read_text()) if sp.exists() else {}
    summ["stage_a"] = res
    sp.write_text(json.dumps(summ, indent=1, default=float))
    log.info("stop condition 1 triggered: %s", res["stop_condition_1_triggered"])


if __name__ == "__main__":
    main()
