"""Figures and summary numbers for the direction 1 report.

    python experiments/d1_markout/make_report_figures.py \
        --results experiments/d1_markout/results --data-dir data/mbo/XNAS.ITCH \
        --venues data/raw --out experiments/d1_markout/report

Reads the output of run_full_study.py plus the cached day pickles (for the
markout curves) and, if present, other venues' top of book (for the NBBO check).
Every statistic is clustered by symbol-day: a day's fills are not independent,
so the unit of evidence is one symbol-day mean, not one fill.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Reference categorical palette (dataviz skill), fixed order.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CALM, TOXIC = BLUE, ORANGE
SCORERS = {"hawkes": "Hawkes flow forecast", "trade_imbalance": "Trade imbalance (baseline)"}
LAGS = (0.0, 0.2, 0.5, 1.0, 2.0)
TYPE_NAMES = ["Mkt buy", "Mkt sell", "Add bid", "Add ask", "Cancel bid", "Cancel ask"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.titlesize": 11,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2,
})


def cents(x):
    return 100 * np.asarray(x, float)


def day_means(f, col, mask=None):
    g = f if mask is None else f[mask]
    return g.groupby(["symbol", "date"])[col].mean()


def mean_ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    return m, se, m / se if se > 0 else np.nan


def gap_by_day(f, scorer, lag, col):
    """Per symbol-day: mean(col | calm) - mean(col | toxic). Positive = filter helps."""
    tox = f[f"toxic_{scorer}_{lag}"].astype(bool)
    calm = day_means(f, col, ~tox)
    toxic = day_means(f, col, tox)
    return (calm - toxic).dropna()


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------- figures
def fig_universe(stats, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    order = stats.groupby("symbol")["time_weighted_spread_ticks"].median().sort_values().index
    ax = axes[0]
    data = [stats.loc[stats.symbol == s, "time_weighted_spread_ticks"] for s in order]
    bp = ax.boxplot(data, orientation="horizontal", widths=0.5, patch_artist=True, medianprops={"color": INK})
    for b in bp["boxes"]:
        b.set_facecolor(BLUE + "55"); b.set_edgecolor(BLUE)
    ax.set_yticks(range(1, len(order) + 1), order)
    ax.axvline(3, color=INK2, ls="--", lw=1)
    ax.text(3.1, 0.6, "quote rule needs\n>= 3 ticks", color=INK2, fontsize=8, va="bottom")
    ax.set_xlabel("Nasdaq spread, ticks (time-weighted daily mean; 1 tick = $0.01)")
    ax.set_title("How wide the Nasdaq spread is, per stock (15 days)")
    ax = axes[1]
    fills = stats.groupby("symbol")["n_fills"].mean().reindex(order)
    ev = stats.groupby("symbol")["n_events"].mean().reindex(order)
    ax.barh(range(len(order)), fills, color=BLUE, height=0.55)
    ax.set_yticks(range(len(order)), order)
    for i, (fv, e) in enumerate(zip(fills, ev)):
        ax.text(fv + 5, i, f"{fv:.0f} fills  ({e / 1000:.0f}k events)", va="center", fontsize=8, color=INK2)
    ax.set_xlabel("Simulated fills per day (mean)")
    ax.set_title("How often our inside quote would have traded")
    ax.set_xlim(0, fills.max() * 1.6)
    fig.tight_layout()
    save(fig, out, "01_universe")


def fig_anatomy(days_dir, f, out, sym="ATAT"):
    date = sorted(f.loc[f.symbol == sym, "date"].unique())[0]
    day = pickle.loads((days_dir / sym / f"{date}.day.pkl").read_bytes())
    tl = day.timeline
    fl = f[(f.symbol == sym) & (f.date == date)]
    # Pick the 4-minute window with the most fills.
    w = 240.0
    tt = fl["t"].to_numpy()
    starts = tt[(tt > 1800)]
    best = max(starts, key=lambda s: ((tt >= s) & (tt < s + w)).sum())
    t0, t1 = best - 20, best - 20 + w
    seg = tl[(tl.t >= t0) & (tl.t <= t1)]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.step(seg.t - t0, seg.bid_px, where="post", color=BLUE, lw=1.4, label="Nasdaq best bid")
    ax.step(seg.t - t0, seg.ask_px, where="post", color=RED, lw=1.4, label="Nasdaq best ask")
    ax.step(seg.t - t0, seg.mid, where="post", color=INK2, lw=0.8, ls=":", label="mid = (bid+ask)/2")
    ff = fl[(fl.t >= t0) & (fl.t <= t1)]
    for side, mk, lab in [(1, "^", "we buy (someone sold into our bid)"), (-1, "v", "we sell (someone bought our ask)")]:
        g = ff[ff.side == side]
        tox = g["toxic_hawkes_0.2"].astype(bool)
        ax.scatter(g.t[~tox] - t0, g.px[~tox], marker=mk, s=60, color=AQUA, edgecolor="white", lw=1, zorder=5)
        ax.scatter(g.t[tox] - t0, g.px[tox], marker=mk, s=60, color=ORANGE, edgecolor="white", lw=1, zorder=5)
    ax.scatter([], [], marker="^", color=INK2, label="our buy fill")
    ax.scatter([], [], marker="v", color=INK2, label="our sell fill")
    ax.scatter([], [], marker="s", color=AQUA, label="Hawkes says calm")
    ax.scatter([], [], marker="s", color=ORANGE, label="Hawkes says toxic")
    ax.set_xlabel("seconds")
    ax.set_ylabel("price ($)")
    ax.set_title(f"{sym}, {date}: four minutes of the simulation")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    save(fig, out, "02_anatomy")


def fig_waterfall(f, out, summary):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, h in zip(axes, (5, 30, 120)):
        comps = [("Spread\ncapture", f["spread_capture"]), (f"Adverse\nmove ({h}s)", f[f"adverse_{h}"]),
                 ("Rebate", f["rebate"]), ("Fees", f["fees"])]
        vals = [mean_ci(day_means(f.assign(_x=c), "_x"))[0] for _, c in comps]
        vals = [100 * v for v in vals]
        net, net_se, net_t = mean_ci(cents(day_means(f, f"net_{h}")))
        summary[f"net_{h}_c"] = net
        summary[f"net_{h}_t"] = net_t
        run = 0.0
        for i, ((lab, _), v) in enumerate(zip(comps, vals)):
            ax.bar(i, v, bottom=run, color=GREEN if v >= 0 else RED, width=0.6)
            ax.text(i, run + v + (0.08 if v >= 0 else -0.08), f"{v:+.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8, color=INK)
            run += v
        ax.bar(4, net, color=INK, width=0.6)
        ax.errorbar(4, net, yerr=1.96 * net_se, color=INK2, capsize=4, lw=1)
        ax.text(4.35, net, f"{net:+.2f}", va="center", fontsize=8, color=INK)
        ax.set_ylim(min(0, net - 2 * net_se, vals[0] + vals[1]) - 0.4, vals[0] + 0.5)
        ax.set_xticks(range(5), [c[0] for c in comps] + ["Net"], fontsize=8)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"Hold for {h} s")
    axes[0].set_ylabel("cents per share (all test fills)")
    fig.suptitle("Where the money goes on an average fill, before any filter", y=1.02)
    fig.tight_layout()
    save(fig, out, "03_waterfall")


def markout_curves(days_dir, f, grid):
    """Mean side*(mid(t+h) - mid_at_fill) on a fine grid, from the cached timelines."""
    rows = []
    for (sym, date), g in f.groupby(["symbol", "date"]):
        day = pickle.loads((days_dir / sym / f"{date}.day.pkl").read_bytes())
        tl_t, mid = day.timeline["t"].to_numpy(float), day.timeline["mid"].to_numpy(float)
        t = g["t"].to_numpy(float)
        M = np.full((len(g), len(grid)), np.nan)
        for j, h in enumerate(grid):
            idx = np.searchsorted(tl_t, t + h, side="right") - 1
            M[:, j] = np.where(t + h <= tl_t[-1], mid[np.clip(idx, 0, len(mid) - 1)], np.nan)
        adv = g["side"].to_numpy()[:, None] * (M - g["mid_at_fill"].to_numpy()[:, None])
        rows.append(pd.DataFrame(adv, index=g.index, columns=grid))
    return pd.concat(rows).reindex(f.index)


def fig_markout_curves(curves, f, out, grid, summary):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    sc = cents(f["spread_capture"].mean())
    for ax, s in zip(axes, SCORERS):
        for lag, ls in [(0.0, "-"), (2.0, "--")]:
            tox = f[f"toxic_{s}_{lag}"].astype(bool).to_numpy()
            for mask, col, lab in [(~tox, CALM, "calm"), (tox, TOXIC, "toxic")]:
                ax.plot(grid, cents(curves[mask].mean()), color=col, ls=ls,
                        label=f"{lab}, decided {lag:g}s early")
        ax.plot(grid, cents(curves.mean()), color=INK2, lw=1, label="all fills")
        ax.axhline(-sc, color=INK2, lw=0.8, ls=":")
        ax.text(grid[0], -sc + 0.05, f"break-even before costs: -{sc:.2f}c", fontsize=8, color=INK2)
        ax.set_xscale("log")
        ax.set_title(SCORERS[s])
        ax.set_xlabel("seconds after the fill (log scale)")
    axes[0].set_ylabel("mid move in our favour, cents/share")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.suptitle("Markout curves: how the price moves after we are filled", y=1.02)
    fig.tight_layout()
    save(fig, out, "04_markout_curves")
    summary["adverse_curve_all_c"] = {str(h): float(v) for h, v in zip(grid, cents(curves.mean()))}


def fig_when_lost(days_dir, f, curves, out, summary):
    """Split the 30 s markout into: the fill trade's own impact on Nasdaq's mid,
    the market's reaction in the next 0.1 s, and the drift from 0.1 s to 30 s.
    Also: the same P&L if the trade's own impact is credited back whenever the
    trade was small enough (<= 100 shares) that our quote would have absorbed it."""
    jump, size = [], []
    for (sym, date), g in f.groupby(["symbol", "date"]):
        day = pickle.loads((days_dir / sym / f"{date}.day.pkl").read_bytes())
        t, mid = day.timeline["t"].to_numpy(float), day.timeline["mid"].to_numpy(float)
        i = np.searchsorted(t, g["t"].to_numpy(float), side="right") - 1
        jump.append(pd.Series(g["side"].to_numpy() * (mid[i] - g["mid_at_fill"].to_numpy()), index=g.index))
        size.append(pd.Series(day.events["size"].to_numpy()[g["event_idx"].to_numpy()], index=g.index))
    f = f.assign(jump=pd.concat(jump), trade_size=pd.concat(size))
    small = f["trade_size"] <= 100
    a01 = curves[0.1]
    parts = [("Spread\ncapture", f["spread_capture"]), ("Trade's own\nimpact", f["jump"]),
             ("Reaction in\nnext 0.1 s", a01 - f["jump"]), ("Drift\n0.1 s to 30 s", f["adverse_30"] - a01),
             ("Rebate +\nfees", f["rebate"] + f["fees"])]
    vals = [float(cents(day_means(f.assign(_x=v), "_x").mean())) for _, v in parts]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    run = 0.0
    for i, ((lab, _), v) in enumerate(zip(parts, vals)):
        ax.bar(i, v, bottom=run, color=GREEN if v >= 0 else RED, width=0.6)
        ax.text(i, run + v + (0.06 if v >= 0 else -0.06), f"{v:+.2f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=8)
        run += v
    ax.bar(len(parts), run, color=INK, width=0.6)
    ax.text(len(parts), run - 0.06, f"{run:+.2f}", ha="center", va="top", fontsize=8)
    ax.set_xticks(range(len(parts) + 1), [p[0] for p in parts] + ["Net\n(30 s)"], fontsize=8)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(min(run, vals[0] + vals[1] + vals[2] + vals[3]) - 0.5, vals[0] + 0.5)
    ax.set_ylabel("cents per share")
    ax.set_title("When the money disappears (all test fills)")
    ax = axes[1]
    opt = f["net_30"] - f["jump"] * small
    rows = [("As simulated", day_means(f, "net_30")),
            ("Credit back own impact\nof small trades", day_means(f.assign(_x=opt), "_x"))]
    for i, (lab, dm) in enumerate(rows):
        m, se, t = mean_ci(cents(dm))
        ax.barh(i, m, color=[INK, INK2][i], height=0.5)
        ax.errorbar(m, i, xerr=1.96 * se, color=INK2, capsize=4, lw=1)
        ax.text(m - 1.96 * se - 0.04, i, f"{m:+.2f}c  (t = {t:.0f})", ha="right", va="center", fontsize=9, color=INK)
        summary[f"net30_{['sim', 'optimistic'][i]}"] = {"c": m, "t": t}
    ax.set_yticks(range(2), [r[0] for r in rows], fontsize=8)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-1.75, 0.1)
    ax.set_xlabel("net P&L, 30 s hold, cents/share")
    ax.set_title("Is the loss an artefact of the simulation?")
    fig.tight_layout()
    save(fig, out, "04b_when_lost")
    summary["when_lost_c"] = dict(zip([p[0].replace("\n", " ") for p in parts], vals))
    summary["share_fills_small_trade"] = float(small.mean())


def fig_per_symbol(f, out, h=30, lag=0.2):
    syms = sorted(f.symbol.unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, s in zip(axes, SCORERS):
        tox = f[f"toxic_{s}_{lag}"].astype(bool)
        for k, (mask, col, lab) in enumerate([(~tox, CALM, "calm half"), (tox, TOXIC, "toxic half")]):
            m, e = [], []
            for sym in syms:
                dm = cents(day_means(f[f.symbol == sym], f"net_{h}", mask[f.symbol == sym]))
                mu, se, _ = mean_ci(dm)
                m.append(mu); e.append(1.96 * se)
            x = np.arange(len(syms)) + (k - 0.5) * 0.36
            ax.bar(x, m, width=0.34, color=col, label=lab)
            ax.errorbar(x, m, yerr=e, fmt="none", color=INK2, lw=1, capsize=2)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(range(len(syms)), syms)
        ax.set_title(f"{SCORERS[s]}  (decided {lag}s early)")
    axes[0].set_ylabel(f"net P&L after costs, {h}s hold\n(cents/share, 95% CI over days)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Stop condition 1: does the calm half make money after costs?", y=1.02)
    fig.tight_layout()
    save(fig, out, "05_per_symbol")


def fig_lag_sweep(f, out, summary):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    cols = {"hawkes": VIOLET, "trade_imbalance": YELLOW}
    for s in SCORERS:
        for ax, h in zip(axes, (5, 30, 120)):
            m, e = [], []
            for lag in LAGS:
                mu, se, t = mean_ci(cents(gap_by_day(f, s, lag, f"net_{h}")))
                m.append(mu); e.append(1.96 * se)
                summary.setdefault("lag_gap", {}).setdefault(s, {})[f"{h}s_lag{lag}"] = {"gap_c": mu, "t": t}
            ax.errorbar(LAGS, m, yerr=e, color=cols[s], marker="o", ms=6, capsize=3, label=SCORERS[s])
            ax.axhline(0, color=INK, lw=0.8)
            ax.set_xlabel("decision lag (s): how stale the information is")
            ax.set_title(f"{h} s hold")
    axes[0].set_ylabel("calm minus toxic, net cents/share\n(> 0 means the filter helps)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Stop condition 2 / lag sweep: how much the filter separates good from bad fills", y=1.03)
    fig.tight_layout()
    save(fig, out, "06_lag_sweep")


def fig_deciles(f, out, h=30, lag=0.2):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, s in zip(axes, SCORERS):
        sc = f[f"score_{s}_{lag}"]
        # Rank within each symbol-day, so the deciles do not just sort symbols by volatility.
        r = sc.groupby([f.symbol, f.date]).rank(pct=True, method="first")
        dec = np.minimum((r * 10).astype(int), 9)
        g = f.assign(dec=dec, adv=cents(f[f"adverse_{h}"]))
        per = g.groupby(["dec", "symbol", "date"])["adv"].mean().groupby("dec")
        m, se = per.mean(), per.std() / np.sqrt(per.count())
        ax.bar(m.index + 1, m.values, color=VIOLET if s == "hawkes" else YELLOW, width=0.7)
        ax.errorbar(m.index + 1, m.values, yerr=1.96 * se.values, fmt="none", color=INK2, capsize=2, lw=1)
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("score decile within the day (1 = calmest, 10 = most toxic)")
        ax.set_title(SCORERS[s])
        rho = g.groupby(["symbol", "date"]).apply(
            lambda x: x[f"score_{s}_{lag}"].rank().corr(x["adv"].rank()), include_groups=False)
        mu, se_, t = mean_ci(rho)
        ax.text(0.02, 0.04, f"rank corr(score, move) = {mu:+.3f} (t = {t:.1f})", transform=ax.transAxes,
                fontsize=8, color=INK2)
    axes[0].set_ylabel(f"adverse move over {h}s, cents/share\n(more negative = worse for us)")
    fig.suptitle(f"Does a higher toxicity score predict a worse price move? (decided {lag}s early)", y=1.02)
    fig.tight_layout()
    save(fig, out, "07_deciles")


def fig_daily_scatter(f, out, h=30, lag=0.2):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharex=True, sharey=True)
    syms = sorted(f.symbol.unique())
    palette = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
    for ax, s in zip(axes, SCORERS):
        tox = f[f"toxic_{s}_{lag}"].astype(bool)
        calm = 100 * day_means(f, f"net_{h}", ~tox)
        toxic = 100 * day_means(f, f"net_{h}", tox)
        d = pd.concat([calm.rename("calm"), toxic.rename("toxic")], axis=1).dropna().reset_index()
        for sym, col in zip(syms, palette):
            g = d[d.symbol == sym]
            ax.scatter(g.toxic, g.calm, s=34, color=col, edgecolor="white", lw=1, label=sym)
        lo, hi = min(d.calm.min(), d.toxic.min()) - 0.3, max(d.calm.max(), d.toxic.max()) + 0.3
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
        ax.axhline(0, color=INK, lw=0.6)
        ax.axvline(0, color=INK, lw=0.6)
        share = (d.calm > d.toxic).mean()
        ax.set_title(f"{SCORERS[s]}\ncalm beat toxic on {share:.0%} of {len(d)} symbol-days", fontsize=10)
        ax.set_xlabel("toxic half, net c/share")
    axes[0].set_ylabel("calm half, net c/share")
    axes[1].legend(fontsize=7, ncol=2, loc="lower right")
    fig.suptitle(f"Each dot is one out-of-sample day ({h}s hold, decided {lag}s early)", y=1.03)
    fig.tight_layout()
    save(fig, out, "08_daily_scatter")


def fig_stability(dparams, wparams, out, summary):
    syms = sorted(dparams)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    palette = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
    ax = axes[0]
    for sym, col in zip(syms, palette):
        dates = sorted(dparams[sym])
        ax.plot(range(len(dates)), [dparams[sym][d]["radius"] for d in dates], color=col, marker="o", ms=4, lw=1.4, label=sym)
    ax.axhline(1, color=INK2, ls="--", lw=1)
    ax.set_xlabel("trading day (3-21 March 2025)")
    ax.set_ylabel("branching ratio (spectral radius)")
    ax.set_title("Endogeneity: share of events caused\nby earlier events, fitted day by day")
    ax.legend(fontsize=7, ncol=2)
    # Coefficient of variation of the branching matrix entries across days, averaged over names.
    cvs, means = [], []
    for sym in syms:
        B = np.stack([dparams[sym][d]["branching"] for d in sorted(dparams[sym])])
        means.append(B.mean(0))
        cvs.append(B.std(0) / np.maximum(B.mean(0), 1e-9))
    meanB, cvB = np.mean(means, 0), np.median(cvs, 0)
    for ax, M, title, cmap, fmt in [(axes[1], meanB, "Average branching matrix n[i, j]\n(children of type i per type-j event)", "Blues", "{:.2f}"),
                                    (axes[2], cvB, "Day-to-day variability of each entry\n(coefficient of variation, median over names)", "Oranges", "{:.0%}")]:
        im = ax.imshow(M, cmap=cmap, vmin=0)
        ax.set_xticks(range(6), TYPE_NAMES, rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(6), TYPE_NAMES, fontsize=8)
        ax.set_xlabel("parent type j"); ax.set_ylabel("child type i")
        ax.grid(False)
        for i in range(6):
            for j in range(6):
                v = M[i, j]
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7,
                        color="white" if v > 0.6 * M.max() else INK)
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    save(fig, out, "09_stability")
    r = np.array([[dparams[s][d]["radius"] for d in sorted(dparams[s])] for s in syms])
    summary["radius_mean"] = float(r.mean()); summary["radius_day_sd_mean"] = float(r.std(1).mean())
    summary["branching_cv_median"] = float(np.median(cvB))
    big = meanB > 0.1
    summary["branching_cv_median_big_entries"] = float(np.median(cvB[big])) if big.any() else None
    summary["n_iter_max"] = int(max(dparams[s][d]["n_iter"] for s in syms for d in dparams[s]))
    # Window fits: does the model forecast a different flow from day to day?
    mus = np.array([[dparams[s][d]["mu"] for d in sorted(dparams[s])] for s in syms])
    summary["mu_cv_median"] = float(np.median(mus.std(1) / mus.mean(1)))


def fig_costs(f, out, summary, h=30, lag=0.2):
    """Net P&L of the calm half under different per-share cost assumptions."""
    fees = np.linspace(-0.3, 0.5, 9)   # net cost per share in cents (negative = we earn net rebate)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    base = {}
    for s, col in [("hawkes", VIOLET), ("trade_imbalance", YELLOW)]:
        tox = f[f"toxic_{s}_{lag}"].astype(bool)
        gross = cents(day_means(f, f"gross_{h}", ~tox))
        base[s] = float(np.mean(gross))
        ax.plot(fees, [np.mean(gross) - c for c in fees], color=col, marker="o", ms=5, label=f"calm half, {SCORERS[s]}")
    allg = cents(day_means(f, f"gross_{h}"))
    ax.plot(fees, [np.mean(allg) - c for c in fees], color=INK2, lw=1.4, ls="--", label="all fills")
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(0.17, color=INK2, lw=0.8, ls=":")
    ax.text(0.18, ax.get_ylim()[0] * 0.15 if ax.get_ylim()[0] < 0 else 0.1, "stand-in\nretail costs", fontsize=8, color=INK2)
    ax.axvline(-0.2, color=INK2, lw=0.8, ls=":")
    ax.text(-0.19, ax.get_ylim()[0] * 0.15 if ax.get_ylim()[0] < 0 else 0.1, "top-tier\nrebate", fontsize=8, color=INK2)
    ax.set_xlabel("net cost per share, cents (fees minus rebate)")
    ax.set_ylabel(f"net P&L, {h}s hold, cents/share")
    ax.set_title("Would cheaper execution rescue it?")
    ax.legend(fontsize=8)
    summary["gross_30_all_c"] = float(np.mean(allg))
    summary["gross_30_calm_c"] = base
    save(fig, out, "10_costs")


# ------------------------------------------------------------- NBBO check
def nbbo_check(f, days_dir, venues_dir, out, summary):
    """Rebuild a 4-venue best bid/offer (Nasdaq + Cboe BZX + NYSE Arca + NYSE)
    and ask, at each simulated fill: was our price at least as good as the
    other venues' best? How much of the measured spread capture survives
    when the mid is the 4-venue mid instead of Nasdaq's?"""
    paths = {v: venues_dir / v / "mbp1_top.csv.zst" for v in ("BATS.PITCH", "ARCX.PILLAR", "XNYS.PILLAR")}
    paths = {v: p for v, p in paths.items() if p.exists()}
    if not paths:
        return None
    other = pd.concat([pd.read_csv(p).assign(venue=v) for v, p in paths.items()], ignore_index=True)
    rows = []
    for (sym, date), g in f.groupby(["symbol", "date"]):
        day = pickle.loads((days_dir / sym / f"{date}.day.pkl").read_bytes())
        # Recover the clock origin: day t=0 is the first record's ts.
        t0_ns = int(day.timeline["ts"].iloc[0] - day.timeline["t"].iloc[0] * 1e9)
        fill_ns = (t0_ns + g["t"].to_numpy() * 1e9).astype("int64")
        o = other[other.symbol == sym]
        best_bid = np.full(len(g), -np.inf)
        best_ask = np.full(len(g), np.inf)
        for v, ov in o.groupby("venue"):
            ts = ov["ts_recv"].to_numpy("int64")
            order = np.argsort(ts, kind="stable")
            ts = ts[order]
            bid = ov["bid_px_00"].to_numpy(float)[order]
            ask = ov["ask_px_00"].to_numpy(float)[order]
            idx = np.searchsorted(ts, fill_ns, side="left") - 1    # strictly before the fill
            okk = idx >= 0
            b = np.where(okk, bid[np.maximum(idx, 0)], np.nan)
            a = np.where(okk, ask[np.maximum(idx, 0)], np.nan)
            best_bid = np.fmax(best_bid, np.where(np.isfinite(b), b, -np.inf))
            best_ask = np.fmin(best_ask, np.where(np.isfinite(a), a, np.inf))
        tl = day.timeline
        idx = np.searchsorted(tl["t"].to_numpy(float), g["t"].to_numpy(float), side="left") - 1
        nb = tl["bid_px"].to_numpy(float)[np.maximum(idx, 0)]
        na = tl["ask_px"].to_numpy(float)[np.maximum(idx, 0)]
        bb = np.fmax(best_bid, nb)
        ba = np.fmin(best_ask, na)
        side, px = g["side"].to_numpy(), g["px"].to_numpy(float)
        ours_ok = np.where(side == 1, px >= bb - 1e-9, px <= ba + 1e-9)
        ours_strict = np.where(side == 1, px > best_bid + 1e-9, px < best_ask - 1e-9)
        mid4 = (bb + ba) / 2
        rows.append(pd.DataFrame({
            "symbol": sym, "date": date, "at_or_better_than_others": ours_ok,
            "strictly_better_than_others": ours_strict,
            "spread_capture_nasdaq": g["spread_capture"].to_numpy(),
            "spread_capture_4venue": side * (mid4 - px),
            "spread_nasdaq": na - nb, "spread_4venue": ba - bb,
        }, index=g.index))
    nb = pd.concat(rows)
    s = {
        "share_fills_at_or_better": float(nb.at_or_better_than_others.mean()),
        "share_fills_strictly_better": float(nb.strictly_better_than_others.mean()),
        "spread_capture_nasdaq_c": float(cents(nb.spread_capture_nasdaq.mean())),
        "spread_capture_4venue_c": float(cents(nb.spread_capture_4venue.mean())),
        "median_spread_nasdaq_ticks": float(np.nanmedian(nb.spread_nasdaq) / 0.01),
        "median_spread_4venue_ticks": float(np.nanmedian(nb.spread_4venue) / 0.01),
        "venues": sorted(paths),
    }
    summary["nbbo"] = s
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    bins = np.arange(0, 31) - 0.5
    ax.hist(np.clip(nb.spread_nasdaq / 0.01, 0, 30), bins=bins, color=BLUE, alpha=0.75, label="Nasdaq only")
    ax.hist(np.clip(nb.spread_4venue / 0.01, 0, 30), bins=bins, color=ORANGE, alpha=0.75, label="best of 4 venues")
    ax.set_xlabel("spread just before our fill, ticks")
    ax.set_ylabel("fills")
    ax.set_title("The spread we see vs the spread the market sees")
    ax.legend(fontsize=8)
    ax = axes[1]
    per = nb.groupby("symbol")[["spread_capture_nasdaq", "spread_capture_4venue"]].mean() * 100
    x = np.arange(len(per))
    ax.bar(x - 0.18, per.spread_capture_nasdaq, width=0.34, color=BLUE, label="vs Nasdaq mid")
    ax.bar(x + 0.18, per.spread_capture_4venue, width=0.34, color=ORANGE, label="vs 4-venue mid")
    ax.set_xticks(x, per.index)
    ax.set_ylabel("spread capture, cents/share")
    ax.set_title("Spread capture measured against each mid")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, out, "11_nbbo")
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("experiments/d1_markout/results"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/mbo/XNAS.ITCH"))
    ap.add_argument("--venues", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("experiments/d1_markout/report"))
    args = ap.parse_args()
    figs = args.out / "figs"
    figs.mkdir(parents=True, exist_ok=True)

    f = pd.read_csv(args.results / "scored_fills.csv")
    stats = pd.read_csv(args.results / "day_stats.csv")
    dparams = pickle.loads((args.results / "day_params.pkl").read_bytes())
    wparams = pickle.loads((args.results / "window_params.pkl").read_bytes())
    summary = {"n_test_fills": len(f), "n_symbol_days": int(f.groupby(["symbol", "date"]).ngroups),
               "symbols": sorted(f.symbol.unique())}

    fig_universe(stats, figs)
    fig_anatomy(args.data_dir, f, figs)
    fig_waterfall(f, figs, summary)
    grid = np.array([0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300], float)
    curves = markout_curves(args.data_dir, f, grid)
    fig_markout_curves(curves, f, figs, grid, summary)
    fig_when_lost(args.data_dir, f, curves, figs, summary)
    fig_per_symbol(f, figs)
    fig_lag_sweep(f, figs, summary)
    fig_deciles(f, figs)
    fig_daily_scatter(f, figs)
    fig_stability(dparams, wparams, figs, summary)
    fig_costs(f, figs, summary)
    nbbo_check(f, args.data_dir, args.venues, figs, summary)

    # Calm-half net per scorer and lag (stop condition 1), clustered by day.
    for s in SCORERS:
        for lag in LAGS:
            for h in (5, 30, 120):
                tox = f[f"toxic_{s}_{lag}"].astype(bool)
                m, se, t = mean_ci(cents(day_means(f, f"net_{h}", ~tox)))
                summary.setdefault("calm_net", {}).setdefault(s, {})[f"{h}s_lag{lag}"] = {"c": m, "t": t}
    comp = {c: float(cents(f[c].mean())) for c in ["spread_capture", "adverse_5", "adverse_30", "adverse_120", "rebate", "fees"]}
    summary["components_c"] = comp
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
