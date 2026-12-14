"""R3-A: the night shift. A1 descriptive, A2 14 rules, gates, freeze; A3 test (after PREREG).

    .venv-arm\\Scripts\\python experiments/r3a_night_shift/analysis.py --half dev
    .venv-arm\\Scripts\\python experiments/r3a_night_shift/analysis.py --half test   (only after PREREG.md)

Inputs: data/r3/panel/panel_{half}.parquet (Task 0), letf_list.csv, data/r3/letf/*.csv.zst (fund daily bars).
Progress: results/analysis.log.
"""
from __future__ import annotations

import argparse
import glob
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
log = None


# ----------------------------------------------------------------------------- data
def letf_F(x):
    """F_{i,t} = sum over live funds on i of |L^2-L| DV20_fund / DV20_i (DV20 = 20-day median ending t-1)."""
    lst = pd.read_csv(HERE / "letf_list.csv")
    f = sorted(glob.glob("data/r3/letf/*.csv.zst"))
    if not f:
        return pd.Series(0.0, index=x.index), lst, pd.DataFrame()
    b = pd.concat([pd.read_csv(p) for p in f])
    b["date"] = pd.to_datetime(b.ts_event, utc=True).dt.strftime("%Y-%m-%d")
    b = b.drop_duplicates(["symbol", "date"]).sort_values(["symbol", "date"])
    b["dv"] = b.close * b.volume
    b["dv20"] = b.groupby("symbol").dv.transform(lambda s: s.shift(1).rolling(20, min_periods=5).median())
    b = b.merge(lst[["ticker", "underlying", "abs_L2_minus_L"]], left_on="symbol", right_on="ticker")
    b["w"] = b.abs_L2_minus_L * b.dv20
    agg = b.groupby(["underlying", "date"]).agg(wsum=("w", "sum"), nfunds=("ticker", "nunique")).reset_index()
    m = x[["date", "symbol", "dv20"]].merge(agg, left_on=["symbol", "date"], right_on=["underlying", "date"], how="left")
    F = (m.wsum / m.dv20).fillna(0.0).values
    nf = m.nfunds.fillna(0).values
    first = b.groupby("symbol").date.min().rename("first_bar")
    return pd.Series(F, index=x.index), lst.merge(first, left_on="ticker", right_index=True, how="left"), pd.Series(nf, index=x.index)


def prepare(x):
    x = x.sort_values(["symbol", "date"]).copy()
    days = sorted(x.date.unique())
    dix = {d: i for i, d in enumerate(days)}
    x["di"] = x.date.map(dix)
    g = x.groupby("symbol")
    nxt_ok = g.di.shift(-1) == x.di + 1
    for c in ("eN", "rN", "eD", "rD", "O", "brk", "spyN", "mN"):
        x[f"{c}_n"] = g[c].shift(-1).where(nxt_ok)
    x["brk_n"] = x.brk_n.fillna(True).astype(bool)
    x["brk_prev"] = g.brk.shift(1).fillna(False).astype(bool)
    x["xm"] = np.log(x.mid1550 / x.O) - np.log(x.spy1550 / x.spy0930)
    x["z"] = x["xm"] / x.sdD20
    x["y"] = np.log(x.mid1550 / x.C_prev)
    x["push"] = np.log(x.C / x.mid1550)
    eNv = x.eN.where(~x.brk)
    for n in (20, 60):
        S, St = pd.Series(np.nan, index=x.index), pd.Series(np.nan, index=x.index)
        for _, s in eNv.groupby(x.symbol):
            v = s.dropna()          # the last n VALID nights, up to and including this morning's
            m = v.rolling(n, min_periods=n).mean()
            sd = v.rolling(n, min_periods=n).std()
            S.loc[s.index] = m.reindex(s.index).ffill().values
            St.loc[s.index] = (m * np.sqrt(n) / sd).reindex(s.index).ffill().values
        x[f"S{n}"], x[f"St{n}"] = S, St
    F, lst, nf = letf_F(x)
    x["F"], x["nfunds"] = F, nf
    x["letf"] = x.nfunds > 0
    sp = x.groupby("date")[["spyN", "spyD"]].first()
    rv = (sp.spyN + sp.spyD).rolling(20).std().shift(1) * np.sqrt(252)
    x["spy_rv20"] = x.date.map(rv)
    x["month"] = x.date.str[:7]
    x["spread1550_bp"] = (x.ask1550 - x.bid1550) / ((x.ask1550 + x.bid1550) / 2) * 1e4
    x["tradable"] = (~x.brk & ~x.brk_prev & ~x.brk_n & x.mid1550.notna() & (x.spread1550_bp <= 100)
                     & x.C.notna() & x.O_n.notna() & x.ask1550.notna())
    return x, lst


# ----------------------------------------------------------------------------- rules
def rule_mask(x, rule):
    fam, name = rule.split(":")
    if name == "x<=-3":
        return x["xm"] <= -0.03, x["xm"], True
    if name == "x<=-5":
        return x["xm"] <= -0.05, x["xm"], True
    if name == "z<=-2":
        return x.z <= -2, x.z, True
    if name == "letf y<=-3":
        return x.letf & (x.y <= -0.03), x.y, True
    if name == "letf y<=-5":
        return x.letf & (x.y <= -0.05), x.y, True
    if name == "letf y<=-3 F>med":
        med = x[x.letf].groupby("date").F.transform("median").reindex(x.index)
        return x.letf & (x.y <= -0.03) & (x.F > med), x.y, True
    # T rules: "S20 top10 raw" etc.
    n, top, form = name.split()
    col = f"{'S' if form == 'raw' else 'St'}{n[1:]}"
    q = 0.9 if top == "top10" else 0.98
    v = x[col].where(x.tradable)
    thr = v.groupby(x.date).transform(lambda s: s.quantile(q))
    return (v >= thr) & v.notna(), x[col], False


RULES = (["P:x<=-3", "P:x<=-5", "P:z<=-2", "P:letf y<=-3", "P:letf y<=-5", "P:letf y<=-3 F>med"]
         + [f"T:{n} {t} {f}" for n in ("S20", "S60") for t in ("top10", "top2") for f in ("raw", "tstat")])


def trades_for(x, rule, V=2500.0, fee_mult=1.0, short=False):
    m, sig, asc = rule_mask(x, rule)
    c = x[m & x.tradable].copy()
    c["signal"] = sig[c.index]
    limit = c.ask1550 * 1.02
    c["filled"] = c.C <= limit
    fill_rate = float(c.filled.mean()) if len(c) else np.nan
    c = c[c.filled]
    k = r3lib.costs(c.C, c.O_n, "close", "open", V=V, fee_mult=fee_mult)
    for col in k.columns:
        c[col] = k[col].values
    sgn = -1 if short else 1
    c["gross_bp"] = sgn * c.eN_n * 1e4
    c["gross_plain_bp"] = sgn * c.rN_n * 1e4
    c["mkt_bp"] = c.mN_n * 1e4
    c["spy_hedged_bp"] = sgn * (c.rN_n - c.spyN_n) * 1e4
    c["cost_bp"] = k.commission.values + k.clearing.values + k.auction_fee.values + k.regulatory.values
    c["net_bp"] = c.gross_bp - c.cost_bp
    c["plain_net_bp"] = c.gross_plain_bp - c.cost_bp
    c["exit_date"] = c.date      # overnight: the slot is free again for the next evening
    return c[c.shares >= 1], fill_rate, asc


def summarize(c, x):
    if not len(c):
        return {"trades": 0}
    d = r3lib.day_stats(c, "net_bp")
    return {"trades": int(len(c)), "days_with_trades": d["days"], "trades_per_day": len(c) / x.date.nunique(),
            "gross_excess_bp": float(c.gross_bp.mean()), "gross_plain_bp": float(c.gross_plain_bp.mean()),
            "market_bp": float(c.mkt_bp.mean()), "spy_hedged_gross_bp": float(c.spy_hedged_bp.mean()),
            "commission_bp": float(c.commission.mean()), "clearing_bp": float(c.clearing.mean()),
            "auction_fee_bp": float(c.auction_fee.mean()), "regulatory_bp": float(c.regulatory.mean()),
            "cost_bp": float(c.cost_bp.mean()), "net_excess_bp": float(c.net_bp.mean()),
            "net_plain_bp": float(c.plain_net_bp.mean()), "median_net_bp": float(c.net_bp.median()),
            "day_mean_net_bp": d.get("mean"), "t": d.get("t"), "se": d.get("se"), "share_pos_days": d.get("share_pos_days"),
            "worst_day_bp": d.get("worst_day"), "worst_trade_bp": float(c.net_bp.min())}


def retail(c, asc, sleeves=False):
    if not len(c):
        return {"trades": 0}, c
    cc = c.assign(rank=c.signal)
    t = r3lib.retail_book(cc, "rank", asc, slots=2, hold=0, sleeves=sleeves)
    if sleeves:     # one $2,500 sleeve a night
        t["pnl_net"] = 2500 * (np.exp(t.plain_net_bp / 1e4) - 1)
        t["pnl_excess"] = 2500 * t.net_bp / 1e4
    w = r3lib.weekly(t, "pnl_net", "date")
    return {"trades": int(len(t)), "pnl_net_usd": float(t.pnl_net.sum()), "return_pct": float(t.pnl_net.sum() / 50),
            "pnl_excess_usd": float(t.pnl_excess.sum()), "share_pos_weeks": w["share_pos_weeks"],
            "worst_week_usd": w["worst_week"]}, t


def robustness(x, rule, c):
    out = {"by_month": c.groupby("month").net_bp.agg(["mean", "count"]).reset_index().to_dict("records")}
    terc = pd.qcut(x.groupby("date").spy_rv20.first(), 3, labels=["low", "mid", "high"])
    out["by_vol_tercile"] = (c.assign(vt=c.date.map(terc)).groupby("vt", observed=True).net_bp.agg(["mean", "count"])
                             .reset_index().astype({"vt": str}).to_dict("records"))
    thr = x.rN_n.abs().quantile(0.99)
    out["drop_tail_nights"] = summarize(c[c.rN_n.abs() < thr], x)
    for V in (1000, 5000):
        out[f"net_at_{V}"] = float(trades_for(x, rule, V=V)[0].net_bp.mean())
    out["fees_doubled"] = float(trades_for(x, rule, fee_mult=2)[0].net_bp.mean())
    out["top100"] = summarize(c[c["rank"] <= 100], x)
    out["spy_hedged_net_bp"] = float((c.spy_hedged_bp - c.cost_bp).mean())
    return out


# ----------------------------------------------------------------------------- A1
def cluster_ols(y, X, g):
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X, g = y[m], X[m], np.asarray(g)[m]
    X = np.column_stack([np.ones(len(y)), X])
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    meat = np.zeros((X.shape[1],) * 2)
    for k in np.unique(g):
        s = X[g == k].T @ e[g == k]
        meat += np.outer(s, s)
    G = len(np.unique(g))
    V = XtXi @ meat @ XtXi * G / (G - 1)
    return b, np.sqrt(np.diag(V)), int(len(y))


def deciles(v, col, ycol):
    v = v[v[col].notna() & v[ycol].notna()].copy()
    v["dec"] = v.groupby("date")[col].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    dm = v.groupby(["date", "dec"])[ycol].mean().unstack() * 1e4
    return pd.DataFrame({"x_mean": v.groupby("dec")[col].mean(), "mean_bp": dm.mean(), "se_bp": dm.std() / np.sqrt(dm.notna().sum())})


def a1(x, half):
    out = {}
    v = x[x.tradable]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for i, ycol in enumerate(("eN_n", "push")):
        for j, col in enumerate(("xm", "z")):
            t = deciles(v, col, ycol)
            out[f"dec_{col}_{ycol}"] = t.reset_index().to_dict("records")
            ax = axes[i, j]
            ax.bar(t.index + 1, t.mean_bp, color=[RED if m < 0 else BLUE for m in t.mean_bp], alpha=.85)
            ax.errorbar(t.index + 1, t.mean_bp, yerr=2 * t.se_bp, fmt="none", color=INK2)
            ax.axhline(0, color=INK2, lw=.8)
            ax.set_title(f"{'next night excess e^N(t+1)' if ycol == 'eN_n' else 'push into close log(C/mid15:50)'} by decile of {col if col == 'z' else 'x'}", fontsize=9)
            ax.set_xlabel(f"decile of {'x (move since open vs SPY)' if col == 'xm' else 'z = x / 20-day sd'}; 1 = fell most")
    axes[0, 0].set_ylabel("bp, ±2 se (day-clustered)")
    axes[1, 0].set_ylabel("bp, ±2 se")
    fig.subplots_adjust(hspace=0.5)
    save(fig, FIG, f"A1_overnight_by_x{'' if half == 'dev' else '_' + half}")
    # LETF regressions
    regs = {}
    for ycol in ("eN_n", "push"):
        b, se, n = cluster_ols(v[ycol].values * 1e4, np.column_stack([v.y.values * 100, v.y.values * 100 * v.F.values]), v.date.values)
        regs[ycol] = {"a": b[0], "b": b[1], "c": b[2], "se_a": se[0], "se_b": se[1], "se_c": se[2], "n": n,
                      "units": "left side in bp; y in percent; F dimensionless"}
    out["letf_regression"] = regs
    out["F_distribution"] = {"letf_namedays": int(v.letf.sum()), "letf_names": int(v[v.letf].symbol.nunique()),
                             "quantiles": v[v.letf].F.quantile([.1, .25, .5, .75, .9, .99]).to_dict()}
    top100 = v[v["rank"] <= 100]
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, (lab, s) in enumerate((("LETF names", top100[top100.letf]), ("other top-100 names", top100[~top100.letf]))):
        s = s.assign(t=s.groupby("date").y.transform(lambda q: pd.qcut(q.rank(method="first"), 3, labels=False) if len(q) >= 3 else np.nan))
        s = s[s.t.notna()]
        dm = s.groupby(["date", "t"]).eN_n.mean().unstack() * 1e4
        m, se = dm.mean(), dm.std() / np.sqrt(dm.notna().sum())
        ax.bar(np.arange(3) + (k - .5) * .35, m, width=.35, color=[BLUE, ORANGE][k], label=lab)
        ax.errorbar(np.arange(3) + (k - .5) * .35, m, yerr=2 * se, fmt="none", color=INK2)
        out[f"letf_terciles_{'letf' if k == 0 else 'other'}"] = {"mean_bp": m.tolist(), "se_bp": se.tolist()}
    ax.set_xticks(range(3), ["fell most today (y)", "middle", "rose most"])
    ax.axhline(0, color=INK2, lw=.8)
    ax.set_ylabel("next night excess return (bp), ±2 se")
    ax.set_title("Top 100 names: names with leveraged ETFs vs the rest")
    ax.legend(fontsize=8)
    save(fig, FIG, f"A1_letf{'' if half == 'dev' else '_' + half}")
    # tug of war
    vv = x[~x.brk & ~x.brk_n]
    tN, tD = deciles(vv, "S20", "eN_n"), deciles(vv, "S20", "eD_n")
    out["tug_deciles"] = {"night": tN.reset_index().to_dict("records"), "day": tD.reset_index().to_dict("records")}
    out["tug_top_minus_bottom_night_bp"] = float(tN.mean_bp.iloc[-1] - tN.mean_bp.iloc[0])
    out["tug_top_minus_bottom_day_bp"] = float(tD.mean_bp.iloc[-1] - tD.mean_bp.iloc[0])
    out["tug_paper_bp_per_night"] = 10.0
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(tN.index + 1, tN.mean_bp, "o-", color=BLUE, label="next night e^N")
    ax.fill_between(tN.index + 1, tN.mean_bp - 2 * tN.se_bp, tN.mean_bp + 2 * tN.se_bp, color=BLUE, alpha=.15)
    ax.plot(tD.index + 1, tD.mean_bp, "o-", color=ORANGE, label="next day e^D")
    ax.fill_between(tD.index + 1, tD.mean_bp - 2 * tD.se_bp, tD.mean_bp + 2 * tD.se_bp, color=ORANGE, alpha=.15)
    ax.axhline(0, color=INK2, lw=.8)
    ax.set_xlabel("decile of S(20): past 20 nights' mean excess overnight return (10 = gained most overnight)")
    ax.set_ylabel("bp per name-day")
    ax.set_title("Tug of war: does an overnight habit persist?")
    ax.legend(fontsize=8)
    save(fig, FIG, f"A1_tug{'' if half == 'dev' else '_' + half}")
    dr = x.groupby("month").agg(mean_overnight_bp=("mN", lambda s: s.groupby(x.date).first().mean() * 1e4),
                                mean_intraday_bp=("mD", lambda s: s.groupby(x.date).first().mean() * 1e4))
    out["drift_by_month"] = dr.reset_index().to_dict("records")
    log.info("A1 regs %s; tug night %.1f day %.1f", regs, out["tug_top_minus_bottom_night_bp"], out["tug_top_minus_bottom_day_bp"])
    return out


# ----------------------------------------------------------------------------- figures
def fig_rules(tab):
    fig, ax = plt.subplots(figsize=(12, 4.2))
    xs = np.arange(len(tab))
    se = tab.se
    ax.bar(xs - .2, tab.day_mean_net_bp, width=.4, color=[BLUE if r.startswith("P") else VIOLET for r in tab.rule], label="net excess (research book, per day)")
    ax.errorbar(xs - .2, tab.day_mean_net_bp, yerr=2 * se, fmt="none", color=INK2)
    ax.bar(xs + .2, tab.net_plain_bp, width=.4, color="#bbbbbb", label="plain long-only net")
    ax.set_xticks(xs, tab.rule, rotation=55, ha="right", fontsize=8)
    ax.axhline(0, color=INK2, lw=.8)
    ax.set_ylabel("bp per trade (±2 se on the day mean)")
    ax.set_title("A2: 14 rules, in at the closing auction, out at the next opening auction")
    ax.legend(fontsize=8)
    save(fig, FIG, "A2_rules")


def fig_components(rows):
    fig, axes = plt.subplots(1, len(rows), figsize=(6 * len(rows), 3.6), squeeze=False)
    for ax, row in zip(axes[0], rows):
        comps = {"gross excess": row["gross_excess_bp"], "market drift": row["market_bp"], "commission": -row["commission_bp"],
                 "clearing": -row["clearing_bp"], "auction fees": -row["auction_fee_bp"], "regulatory": -row["regulatory_bp"],
                 "net excess": row["net_excess_bp"]}
        ax.bar(list(comps), list(comps.values()), color=[GREEN if v >= 0 else RED for v in comps.values()])
        ax.axhline(0, color=INK2, lw=.8)
        ax.tick_params(axis="x", rotation=40)
        ax.set_title(row["rule"], fontsize=9)
    axes[0, 0].set_ylabel("bp per trade")
    save(fig, FIG, "A2_components")


def fig_month(cs):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for k, (rule, c) in enumerate(cs.items()):
        m = c.groupby("month").net_bp.mean()
        ax.plot(m.index, m.values, "o-", color=PALETTE[k], label=rule)
    ax.axhline(0, color=INK2, lw=.8)
    ax.tick_params(axis="x", rotation=60)
    ax.set_ylabel("net excess, bp per trade")
    ax.legend(fontsize=8)
    ax.set_title("A2: by month")
    save(fig, FIG, "A2_by_month")


# ----------------------------------------------------------------------------- main
def main():
    global log
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", default="dev")
    a = ap.parse_args()
    log = setup_logging(RES / "analysis.log", "r3a")
    if a.half == "test" and not (HERE / "PREREG.md").exists():
        raise SystemExit("PREREG.md missing: test half may not be read")
    x, lst = prepare(r3lib.load(a.half))
    log.info("panel %s: %d rows, %d days; LETF names %d", a.half, len(x), x.date.nunique(), x[x.letf].symbol.nunique())
    sp = REP / "summary.json"
    summ = json.loads(sp.read_text()) if sp.exists() else {}
    if a.half == "dev":
        out = {"A1": a1(x, "dev"), "letf_list": {"funds": int(len(lst)), "underlyings": int(lst.underlying.nunique()),
                                                  "funds_with_bars": int(lst.first_bar.notna().sum())}}
        rows, keep = [], {}
        for rule in RULES:
            c, fr, asc = trades_for(x, rule)
            s = summarize(c, x)
            rm, _ = retail(c, asc)
            rs, _ = retail(c, asc, sleeves=True)
            rows.append({"rule": rule, "family": rule[0], "fill_rate": fr, **s,
                         **{f"retail_{k}": v for k, v in rm.items()}, **{f"cash_sleeve_{k}": v for k, v in rs.items()}})
            keep[rule] = (c, asc)
            log.info("%s: n=%d net %.1f t %.2f gross %.1f", rule, s.get("trades", 0), s.get("net_excess_bp", np.nan), s.get("t", np.nan), s.get("gross_excess_bp", np.nan))
        tab = pd.DataFrame(rows)
        tab.to_csv(RES / "dev_rules.csv", index=False)
        tab["passes"] = (tab.day_mean_net_bp > 0) & (tab.t >= 2) & (tab.gross_excess_bp >= 2 * tab.cost_bp) & (tab.retail_pnl_net_usd > 0)
        frozen = {}
        for fam in ("P", "T"):
            p = tab[(tab.family == fam) & tab.passes].sort_values(["t", "trades_per_day"], ascending=[False, True])
            frozen[fam] = p.iloc[0].rule if len(p) else None
        out["rules"] = tab.to_dict("records")
        out["gate"] = {"passing": tab[tab.passes].rule.tolist(), "frozen": frozen}
        best = {fam: (frozen[fam] or tab[tab.family == fam].sort_values("t", ascending=False).iloc[0].rule) for fam in ("P", "T")}
        out["best_by_family"] = best
        out["robustness"] = {r: robustness(x, r, keep[r][0]) for r in best.values()}
        # short side, for information only
        out["short_side_info"] = {r: summarize(trades_for(x, r, short=True)[0], x)
                                  for r in ("P:x<=-3",)}
        fig_rules(tab)
        fig_components([tab.set_index("rule").loc[r].to_dict() | {"rule": r} for r in best.values()])
        fig_month({r: keep[r][0] for r in best.values()})
        summ["dev"] = out
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(summ, indent=1, default=lambda o: None if (isinstance(o, float) and not np.isfinite(o)) else str(o)))
    log.info("done %s", a.half)


if __name__ == "__main__":
    main()
