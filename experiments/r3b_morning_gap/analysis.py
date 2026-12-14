"""R3-B: the morning gap. B1 descriptive, B2 24-rule grid, gate, freeze; B3 test (after PREREG).

    .venv-arm\\Scripts\\python experiments/r3b_morning_gap/analysis.py --half dev
    .venv-arm\\Scripts\\python experiments/r3b_morning_gap/analysis.py --half test   (only after PREREG.md is committed)

Inputs: data/r3/panel/panel_{half}.parquet (Task 0). Progress: results/analysis.log.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "r3_task0_panel"))
from common.style import BLUE, GREEN, INK2, ORANGE, PALETTE, RED, VIOLET, plt, save, setup_logging  # noqa: E402
import r3lib  # noqa: E402

RES, REP = HERE / "results", HERE / "report"
FIG = REP / "figs"
BANDS = {"B1": (-0.04, -0.02), "B2": (-0.07, -0.04), "B3": (-np.inf, -0.07)}
HOLDS = [0, 1, 3, 5]
log = None


# ----------------------------------------------------------------------------- data
def prepare(x):
    x = x.sort_values(["symbol", "date"]).copy()
    days = sorted(x.date.unique())
    dix = {d: i for i, d in enumerate(days)}
    x["di"] = x.date.map(dix)
    g = x.groupby("symbol")
    x["brk_prev"] = g.brk.shift(1).fillna(False).astype(bool)
    x["spy1600_prev"] = x.date.map(x.groupby("date").spy1600.first().shift(1))
    x["g"] = np.log(x.mid0927 / x.C_prev) - np.log(x.spy0927 / x.spy1600_prev)
    x["g25"] = np.log(x.mid0925 / x.C_prev) - np.log(x.spy0925 / x.spy1600_prev) if "mid0925" in x else np.nan
    x["gstar"] = x.rN - x.spyN
    if "pm_vol" in x:
        med = g.pm_vol.transform(lambda s: s.shift(1).rolling(20, min_periods=10).median())
        mea = g.pm_vol.transform(lambda s: s.shift(1).rolling(20, min_periods=10).mean())
        base = med.where(med > 0, mea)
        x["v"] = x.pm_vol / base.replace(0, np.nan)
        x.loc[(x.pm_vol == 0) & (base == 0), "v"] = 0.0
    else:
        x["v"] = np.nan
    # forward closes and break flags for holds; universe mean span returns
    mD = x.groupby("date").mD.first()
    mND = (x.groupby("date").mN.first() + mD)
    for h in HOLDS[1:]:
        x[f"C_h{h}"] = g.C.shift(-h)
        x[f"di_h{h}"] = g.di.shift(-h)
        fb = sum(g.brk.shift(-k).fillna(True).astype(int) for k in range(1, h + 1))
        x[f"brk_h{h}"] = fb > 0
        cm = mND.rolling(h).sum().shift(-h)        # sum over t+1..t+h
        x[f"mspan_h{h}"] = x.date.map(mD) + x.date.map(cm)
        x[f"exit_h{h}"] = x.date.map(dict(zip(days[:-h], days[h:]))) if h < len(days) else None
    x["C_h0"], x["mspan_h0"], x["brk_h0"], x["exit_h0"] = x.C, x.date.map(mD), False, x.date
    # SPY 20-day realised volatility (earlier days only), terciles
    sp = x.groupby("date")[["spyN", "spyD"]].first()
    rv = (sp.spyN + sp.spyD).rolling(20).std().shift(1) * np.sqrt(252)
    x["spy_rv20"] = x.date.map(rv)
    x["month"] = x.date.str[:7]
    return x


def candidates(x, band, quiet, h, sel="g", mirror=False):
    lo, hi = BANDS[band]
    s = x[sel]
    if mirror:
        m = (s >= -hi) & (s < -lo) if np.isfinite(lo) else (s >= -hi)
    else:
        m = (s > lo) & (s <= hi)
    if quiet == "quiet":
        m &= x.v <= 3
    elif quiet == "loud":
        m &= x.v > 3
    m &= ~x.brk & ~x.brk_prev & x[sel].notna() & x.O.notna()
    c = x[m].copy()
    c["exit_px"] = c[f"C_h{h}"]
    c["exit_date"] = c[f"exit_h{h}"]
    dropped = int((c[f"brk_h{h}"] | c.exit_px.isna()).sum()) if h else 0
    c = c[~c[f"brk_h{h}"] & c.exit_px.notna()] if h else c[c.exit_px.notna()]
    return c, dropped


def score(c, h, V=2500.0, fee_mult=1.0, entry_px="O"):
    p_in = c[entry_px]
    lr = np.log(c.exit_px / p_in)
    k = r3lib.costs(p_in, c.exit_px, "open", "close", V=V, fee_mult=fee_mult)
    c = c.copy()
    c["gross_plain_bp"] = lr * 1e4
    c["mkt_bp"] = c[f"mspan_h{h}"] * 1e4
    c["gross_bp"] = c.gross_plain_bp - c.mkt_bp
    for col in k.columns:
        c[col] = k[col].values
    c["cost_bp"] = k.commission.values + k.clearing.values + k.auction_fee.values + k.regulatory.values
    c["net_bp"] = c.gross_bp - c.cost_bp
    c["plain_net_bp"] = c.gross_plain_bp - c.cost_bp
    return c[c.shares >= 1]


def book_t(c, h, x):
    """t-stat: H0 day-clustered (day means); H>0 Newey-West on the daily return of the open book, lag h."""
    if h == 0:
        d = r3lib.day_stats(c, "net_bp")
        return d["mean"], d["t"], d.get("se")
    days = sorted(x.date.unique())
    dix = {d: i for i, d in enumerate(days)}
    piv_eD = x.pivot(index="date", columns="symbol", values="eD")
    piv_eND = x.pivot(index="date", columns="symbol", values="eN") + piv_eD
    contrib = {}
    for r in c.itertuples():
        i0 = dix[r.date]
        seq = [piv_eD.at[r.date, r.symbol]] + [piv_eND.at[days[i0 + k], r.symbol] for k in range(1, h + 1)]
        seq = [s * 1e4 for s in seq]
        seq[-1] -= r.cost_bp
        for k, s in enumerate(seq):
            contrib.setdefault(i0 + k, []).append(s)
    ser = pd.Series({k: np.nanmean(v) for k, v in contrib.items()}).reindex(range(len(days)))
    ser = ser.dropna()
    return r3lib.newey_west_t(ser.values, h)


def summarize(c, h, x, with_t=True):
    if not len(c):
        return {"trades": 0}
    d = r3lib.day_stats(c, "net_bp")
    out = {"trades": int(len(c)), "days_with_trades": d["days"], "trades_per_day": len(c) / x.date.nunique(),
           "gross_excess_bp": float(c.gross_bp.mean()), "gross_plain_bp": float(c.gross_plain_bp.mean()),
           "market_bp": float(c.mkt_bp.mean()),
           "commission_bp": float(c.commission.mean()), "clearing_bp": float(c.clearing.mean()),
           "auction_fee_bp": float(c.auction_fee.mean()), "regulatory_bp": float(c.regulatory.mean()),
           "cost_bp": float(c.cost_bp.mean()), "net_excess_bp": float(c.net_bp.mean()),
           "net_plain_bp": float(c.plain_net_bp.mean()), "median_net_bp": float(c.net_bp.median()),
           "share_pos_days": d.get("share_pos_days"), "worst_day_bp": d.get("worst_day"),
           "worst_trade_bp": float(c.net_bp.min()), "day_mean_net_bp": d.get("mean")}
    if with_t:
        out["book_mean_bp"], out["t"], out["se_bp"] = book_t(c, h, x)
    return out


def retail(c, h, slots=2):
    t = r3lib.retail_book(c.assign(rank=c.g), "rank", True, slots=slots, hold=h)
    if not len(t):
        return {"trades": 0}
    w = r3lib.weekly(t, "pnl_net")
    return {"trades": int(len(t)), "pnl_net_usd": float(t.pnl_net.sum()), "return_pct": float(t.pnl_net.sum() / 5000 * 100),
            "pnl_excess_usd": float(t.pnl_excess.sum()), "share_pos_weeks": w["share_pos_weeks"],
            "worst_week_usd": w["worst_week"], "trades_per_week": len(t) / max(w["weeks"], 1)}, t


# ----------------------------------------------------------------------------- B1
def decile_table(x, col, ycol):
    v = x[~x.brk & ~x.brk_prev & x[col].notna() & x[ycol].notna()].copy()
    v["dec"] = v.groupby("date")[col].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    dm = v.groupby(["date", "dec"])[ycol].mean().unstack() * 1e4
    xm = v.groupby("dec")[col].mean() * 1e4
    m, se = dm.mean(), dm.std() / np.sqrt(dm.notna().sum())
    return pd.DataFrame({"x_mean_bp": xm, "mean_bp": m, "se_bp": se}), dm


def b1(x, half):
    out = {}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for k, col in enumerate(("gstar", "g")):
        tab, dm = decile_table(x, col, "eD")
        out[f"decile_{col}"] = tab.reset_index().to_dict("records")
        ax[k].bar(tab.index + 1, tab.mean_bp, color=[RED if v < 0 else BLUE for v in tab.mean_bp], alpha=.8)
        ax[k].errorbar(tab.index + 1, tab.mean_bp, yerr=2 * tab.se_bp, fmt="none", color=INK2)
        ax[k].set_xlabel(f"decile of {'realised' if col == 'gstar' else 'indicated (09:27)'} gap (1 = fell most)")
        ax[k].set_title(f"{'Realised' if col == 'gstar' else 'Indicated'} gap: same-day open-to-close excess")
        ax[k].axhline(0, color=INK2, lw=.8)
    ax[0].set_ylabel("mean intraday excess return e^D (bp), ±2 se")
    save(fig, FIG, f"B1_intraday_by_gap{'' if half == 'dev' else '_' + half}")
    # paper's long-short with auction prices
    v = x[~x.brk & ~x.brk_prev & x.gstar.notna()].copy()
    v["dec"] = v.groupby("date").gstar.transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    ls = (v[v.dec == 0].groupby("date").rD.mean() - v[v.dec == 9].groupby("date").rD.mean()) * 1e4
    out["long_short"] = {"mean_bp_per_day": float(ls.mean()), "t": float(ls.mean() / (ls.std() / np.sqrt(len(ls)))),
                         "paper_bp_per_day": 168.0, "share_of_paper": float(ls.mean() / 168.0),
                         "long_leg_bp": float(((v[v.dec == 0].groupby("date").eD.mean()) * 1e4).mean()),
                         "short_leg_bp": float((-(v[v.dec == 9].groupby("date").eD.mean()) * 1e4).mean())}
    # event path days 0..5
    days = sorted(x.date.unique())
    piv_eD = x.pivot(index="date", columns="symbol", values="eD")
    piv_eND = x.pivot(index="date", columns="symbol", values="eN") + piv_eD
    brk = x.pivot(index="date", columns="symbol", values="brk").fillna(True)
    A_D, A_ND, B = piv_eD.values, piv_eND.values, brk.values
    cols = {s: j for j, s in enumerate(piv_eD.columns)}
    dix = {d: i for i, d in enumerate(days)}
    paths = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ai, q in enumerate(("quiet", "loud")):
        for bi, band in enumerate(BANDS):
            for mir in (False, True):
                c, _ = candidates(x, band, q, 0, sel="g", mirror=mir)
                mat = []
                for r in c.itertuples():
                    i0, j = dix[r.date], cols[r.symbol]
                    if i0 + 5 >= len(days) or B[i0 + 1:i0 + 6, j].any():
                        continue
                    seq = np.r_[A_D[i0, j], A_ND[i0 + 1:i0 + 6, j]]
                    mat.append(np.cumsum(seq))
                if not mat:
                    continue
                mat = np.array(mat) * 1e4
                key = f"{band}{'_mirror' if mir else ''}_{q}"
                paths[key] = {"n": len(mat), "mean_bp": mat.mean(0).tolist(), "se_bp": (mat.std(0) / np.sqrt(len(mat))).tolist()}
                axes[ai].plot(range(6), mat.mean(0), color=PALETTE[bi], ls="--" if mir else "-",
                              label=f"{band}{' mirror (gap up)' if mir else ''} n={len(mat)}")
        axes[ai].set_title(f"{q} gaps (pre-market volume {'≤' if q == 'quiet' else '>'} 3x normal)")
        axes[ai].axhline(0, color=INK2, lw=.8)
        axes[ai].set_xlabel("closes after entry at the open (0 = same day)")
        axes[ai].legend(fontsize=7)
    axes[0].set_ylabel("cumulative excess return from the open (bp)")
    save(fig, FIG, f"B1_event_path{'' if half == 'dev' else '_' + half}")
    out["event_path"] = paths
    # indication table
    ind = []
    for band in BANDS:
        c, _ = candidates(x, band, "all", 0)
        lo, hi = BANDS[band]
        same = ((c.gstar > lo) & (c.gstar <= hi)).mean()
        row = {"band": band, "per_day": len(c) / x.date.nunique(), "same_band_share": float(same),
               "median_abs_g_minus_gstar_bp": float((c.g - c.gstar).abs().median() * 1e4),
               "mean_log_O_over_mid0927_bp": float(np.log(c.O / c.mid0927).mean() * 1e4),
               "quiet_per_day": float((c.v <= 3).sum() / x.date.nunique()),
               "loud_per_day": float((c.v > 3).sum() / x.date.nunique())}
        ind.append(row)
    v = x[x.g.notna() & x.gstar.notna() & ~x.brk]
    out["indication"] = {"all_names_median_abs_g_minus_gstar_bp": float((v.g - v.gstar).abs().median() * 1e4),
                         "by_band": ind}
    log.info("B1 long-short %.1f bp/day (t %.1f); indication %s", out["long_short"]["mean_bp_per_day"], out["long_short"]["t"], ind)
    return out


# ----------------------------------------------------------------------------- B2
def grid(x):
    rows, trades = [], {}
    for band in BANDS:
        for q in ("all", "quiet", "loud"):
            for h in HOLDS:
                c, dropped = candidates(x, band, q, h)
                c = score(c, h)
                s = summarize(c, h, x)
                rb = retail(c, h) if len(c) else ({"trades": 0}, None)
                rr = rb[0] if isinstance(rb, tuple) else rb
                rows.append({"rule": f"{band}-{q}-H{h}", "band": band, "volume": q, "H": h, "in_grid": q != "loud",
                             "dropped_break_in_hold": dropped, **s, **{f"retail_{k}": v for k, v in rr.items()}})
                trades[(band, q, h)] = c
                log.info("%s: n=%d net %.1f t %.2f", rows[-1]["rule"], s.get("trades", 0), s.get("net_excess_bp", np.nan), s.get("t", np.nan))
    return pd.DataFrame(rows), trades


def robustness(c, h, x, band, q):
    out = {}
    out["by_month"] = c.groupby("month").net_bp.agg(["mean", "count"]).reset_index().to_dict("records")
    terc = pd.qcut(x.groupby("date").spy_rv20.first(), 3, labels=["low", "mid", "high"])
    cc = c.assign(vt=c.date.map(terc))
    out["by_vol_tercile"] = cc.groupby("vt", observed=True).net_bp.agg(["mean", "count"]).reset_index().astype({"vt": str}).to_dict("records")
    lo, hi = c.net_bp.quantile(0.01), c.net_bp.quantile(0.99)
    out["drop_worst_1pct"] = float(c[c.net_bp > lo].net_bp.mean())
    out["drop_best_1pct"] = float(c[c.net_bp < hi].net_bp.mean())
    for V in (1000, 5000):
        cv = candidates(x, band, q, h)[0]
        out[f"net_at_{V}"] = float(score(cv, h, V=V).net_bp.mean())
    cv = candidates(x, band, q, h)[0]
    out["fees_doubled"] = float(score(cv, h, fee_mult=2).net_bp.mean())
    t100 = c[c["rank"] <= 100]
    out["top100"] = {"trades": int(len(t100)), "net_bp": float(t100.net_bp.mean()) if len(t100) else None}
    c25 = score(candidates(x, band, q, h, sel="g25")[0], h)
    out["select_0925"] = summarize(c25, h, x)
    return out


def gate_and_freeze(tab):
    g = tab[tab.in_grid].copy()
    g["pass_t"] = (g.book_mean_bp > 0) & (g.t >= 2)
    g["pass_cost"] = g.gross_excess_bp >= 2 * g.cost_bp
    g["pass_retail"] = g.retail_pnl_net_usd > 0
    g["passes"] = g.pass_t & g.pass_cost & g.pass_retail
    p = g[g.passes].sort_values(["t", "H"], ascending=[False, True])
    return g, (p.iloc[0].rule if len(p) else None)


# ----------------------------------------------------------------------------- figures
def fig_rules(tab):
    g = tab[tab.in_grid]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for k, band in enumerate(BANDS):
        for j, q in enumerate(("all", "quiet")):
            s = g[(g.band == band) & (g.volume == q)].sort_values("H")
            xs = np.arange(len(s)) + (j - .5) * .3
            axes[k].bar(xs, s.book_mean_bp, width=.3, color=[BLUE, ORANGE][j], label=f"{q}: net excess (research book)")
            axes[k].errorbar(xs, s.book_mean_bp, yerr=2 * s.se_bp, fmt="none", color=INK2)
            axes[k].scatter(xs, s.net_plain_bp, marker="_", s=200, color=INK2, label="plain long-only net" if j == 0 else None)
        axes[k].set_xticks(range(4), [f"H{h}" for h in HOLDS])
        axes[k].set_title(f"{band}: {'−4% < g ≤ −2%' if band == 'B1' else '−7% < g ≤ −4%' if band == 'B2' else 'g ≤ −7%'}")
        axes[k].axhline(0, color=INK2, lw=.8)
    axes[0].set_ylabel("per trade, bp (±2 se)")
    axes[0].legend(fontsize=7)
    save(fig, FIG, "B2_rules")


def fig_components(row, name):
    comps = {"gross excess": row["gross_excess_bp"], "market move": row["market_bp"], "commission": -row["commission_bp"],
             "clearing": -row["clearing_bp"], "auction fees": -row["auction_fee_bp"], "regulatory": -row["regulatory_bp"],
             "net excess": row["net_excess_bp"]}
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(list(comps), list(comps.values()), color=[GREEN if v >= 0 else RED for v in comps.values()])
    ax.axhline(0, color=INK2, lw=.8)
    ax.set_ylabel("bp per trade")
    ax.set_title(f"{name}: where the P&L comes from (market move is not part of the excess)")
    save(fig, FIG, "B2_components")


def fig_month(c, name):
    m = c.groupby("month").agg(net=("net_bp", "mean"), plain=("plain_net_bp", "mean"), n=("net_bp", "size"))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar(m.index, m.net, color=[BLUE if v >= 0 else RED for v in m.net], label="net excess")
    ax.plot(m.index, m.plain, "o", color=INK2, label="plain net")
    ax.axhline(0, color=INK2, lw=.8)
    ax.tick_params(axis="x", rotation=60)
    ax.set_ylabel("bp per trade")
    ax.set_title(f"{name}: by entry month")
    ax.legend(fontsize=8)
    save(fig, FIG, "B2_by_month")


# ----------------------------------------------------------------------------- main
def main():
    global log
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", default="dev")
    a = ap.parse_args()
    log = setup_logging(RES / "analysis.log", "r3b")
    if a.half == "test" and not (HERE / "PREREG.md").exists():
        raise SystemExit("PREREG.md missing: test half may not be read")
    x = prepare(r3lib.load(a.half))
    log.info("panel %s: %d rows, %d days", a.half, len(x), x.date.nunique())
    summ_path = REP / "summary.json"
    summ = json.loads(summ_path.read_text()) if summ_path.exists() else {}
    if a.half == "dev":
        out = {"B1": b1(x, "dev")}
        tab, trades = grid(x)
        tab.to_csv(RES / "dev_rules.csv", index=False)
        g, frozen = gate_and_freeze(tab)
        out["rules"] = tab.to_dict("records")
        out["gate"] = {"passing_rules": g[g.passes].rule.tolist(), "frozen": frozen,
                       "best_by_t": g.sort_values("t", ascending=False).head(5)[["rule", "net_excess_bp", "t", "gross_excess_bp", "cost_bp", "retail_pnl_net_usd"]].to_dict("records")}
        fig_rules(tab)
        best = frozen or g.sort_values("t", ascending=False).iloc[0].rule
        band, q, h = best.split("-")[0], best.split("-")[1], int(best.split("-")[2][1:])
        c = trades[(band, q, h)]
        out["best_rule"] = best
        out["best_robustness"] = robustness(c, h, x, band, q)
        # limit-on-open row: fills only if O <= mid0927
        lo = c[c.O <= c.mid0927]
        out["best_limit_on_open"] = {"fill_rate": float(len(lo) / len(c)), **summarize(lo, h, x)}
        missed = c[c.O > c.mid0927]
        out["best_limit_on_open"]["missed_net_bp"] = float(missed.net_bp.mean()) if len(missed) else None
        rr, rt = retail(c, h)
        out["best_retail"] = rr
        fig_components(tab.set_index("rule").loc[best], best)
        fig_month(c, best)
        summ["dev"] = out
    summ_path.parent.mkdir(parents=True, exist_ok=True)
    summ_path.write_text(json.dumps(summ, indent=1, default=lambda o: None if (isinstance(o, float) and not np.isfinite(o)) else str(o)))
    log.info("done %s", a.half)


if __name__ == "__main__":
    main()
