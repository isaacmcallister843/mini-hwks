"""R4-A: the two round 3 near misses, frozen, run once on the fresh blocks (PREREG.md).

    .venv-arm\\Scripts\\python experiments/r4a_night_shift_replication/replicate.py

Imports the round 3 functions (experiments/r3a_night_shift/analysis.py, r3_task0_panel/r3lib.py) unchanged;
nothing here copies or edits them. Input: data/r3/panel/panel_all.parquet (Task 0). Progress: results/run.log.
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
sys.path.insert(0, str(HERE.parent / "r3_task0_panel"))
sys.path.insert(0, str(HERE.parent / "r3a_night_shift"))
from common.style import BLUE, GRID, INK2, ORANGE, RED, VIOLET, plt, save, setup_logging  # noqa: E402
import analysis as r3a  # noqa: E402   (round 3 code, frozen at 1968dff)
import r3lib  # noqa: E402

RES, REP = HERE / "results", HERE / "report"
FIG = REP / "figs"
RULES = ["P:letf y<=-3 F>med", "T:S60 top2 tstat"]
FRESH = ("back", "fwd")
NPERM = 200
log = None


def check_frozen():
    """The round 3 files the PREREG names must be byte-identical to commit 1968dff."""
    out = {}
    for f in ("experiments/r3a_night_shift/analysis.py", "experiments/r3_task0_panel/r3lib.py",
              "experiments/r3a_night_shift/letf_list.csv", "experiments/r3_task0_panel/universe.csv"):
        d = subprocess.run(["git", "diff", "--quiet", "1968dff", "--", f], cwd=HERE.parents[1]).returncode
        out[f] = "unchanged" if d == 0 else "CHANGED"
    return out


def cell(c, x, blocks, rule):
    cc, xx = c[c.block.isin(blocks)], x[x.block.isin(blocks)]
    s = r3a.summarize(cc, xx)
    s["nights"] = int(xx.date.nunique())
    return s


def placebo(x, rule, fresh_days, rng):
    """Each day's signal values reassigned at random among that day's eligible names; the rule re-applied."""
    v = x[x.date.isin(fresh_days)].copy()
    # per-row outcome of a trade (independent of the signal): run trades_for with a rule-free mask
    elig = v.tradable & (v.letf if rule.startswith("P") else v.St60.notna())
    base = v[elig].copy()
    # net_bp for every eligible row: same fill rule and costs as trades_for
    limit = base.ask1550 * 1.02
    base = base[base.C <= limit]
    k = r3lib.costs(base.C, base.O_n, "close", "open")
    base["net_bp"] = base.eN_n.values * 1e4 - (k.commission + k.clearing + k.auction_fee + k.regulatory).values
    base = base[k.shares.values >= 1]
    # eligibility for the permutation is decided before the fill (as in the rule); fills are name-day facts
    pool = v[elig]
    filled = pool.index.isin(base.index)
    net = pd.Series(np.nan, index=pool.index)
    net.loc[base.index] = base.net_bp
    dates = pool.date.values
    grp = pd.Series(np.arange(len(pool)), index=pool.index).groupby(dates)
    idx_by_day = [g.values for _, g in grp]
    if rule.startswith("P"):
        y, F = pool.y.values, pool.F.values
        # the rule's threshold: that day's median F over all LETF names (as in rule_mask), invariant to the shuffle
        dmed = x[x.letf].groupby("date").F.median()
        medv = pool.date.map(dmed).values
    else:
        S = pool.St60.values
    ts = []
    netv = net.values
    for _ in range(NPERM):
        sel = np.zeros(len(pool), bool)
        for ix in idx_by_day:
            p = rng.permutation(ix)
            if rule.startswith("P"):
                yy, FF = y[p], F[p]
                sel[ix] = (yy <= -0.03) & (FF > medv[ix])
            else:
                ss = S[p]
                thr = np.quantile(S[ix], 0.98)
                sel[ix] = ss >= thr
        m = sel & filled
        tr = pd.DataFrame({"date": dates[m], "net_bp": netv[m]})
        ts.append(r3lib.day_stats(tr, "net_bp")["t"] if len(tr) else np.nan)
    return np.array(ts, float)


def regs(v):
    out = {}
    for ycol in ("eN_n", "push"):
        b, se, n = r3a.cluster_ols(v[ycol].values * 1e4, np.column_stack([v.y.values * 100, v.y.values * 100 * v.F.values]), v.date.values)
        out[ycol] = {"a": b[0], "b": b[1], "c": b[2], "se_a": se[0], "se_b": se[1], "se_c": se[2], "t_c": b[2] / se[2], "n": n}
    return out


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main():
    global log
    log = setup_logging(RES / "run.log", "r4a")
    if not (HERE / "PREREG.md").exists():
        raise SystemExit("PREREG.md missing")
    out = {"frozen_files": check_frozen()}
    log.info("frozen files: %s", out["frozen_files"])
    x = pd.read_parquet("data/r3/panel/panel_all.parquet")
    x["date"] = x.date.astype(str)
    blk = x[["date", "symbol", "block"]]
    x, lst = r3a.prepare(x)
    log.info("prepared %d rows, %d days, LETF names %d", len(x), x.date.nunique(), x[x.letf].symbol.nunique())
    days = {b: sorted(x[x.block == b].date.unique()) for b in ("back", "dev", "fwd")}
    fresh_days = days["back"] + days["fwd"]
    ref = json.loads((HERE.parent / "r3a_night_shift" / "report" / "summary.json").read_text())["dev"]["rules"]
    out["dev_standalone_reference"] = {r["rule"]: {"day_mean_net_bp": r["day_mean_net_bp"], "t": r["t"]} for r in ref if r["rule"] in RULES}
    rng = np.random.default_rng(20261214)
    trades = {}
    for rule in RULES:
        c, fr, asc = r3a.trades_for(x, rule)
        trades[rule] = (c, asc)
        R = {"fill_rate_all": fr}
        for name, bl in (("back", ["back"]), ("fwd", ["fwd"]), ("fresh", list(FRESH)), ("dev_stacked", ["dev"]),
                         ("all", ["back", "dev", "fwd"])):
            R[name] = cell(c, x, bl, rule)
            cb = c[c.block.isin(bl)]
            R[name]["fill_rate"] = float(len(cb) / max(1, len(cb)))   # trades_for drops unfilled; see fill_rate_all
        cf = c[c.block.isin(FRESH)]
        xf = x[x.block.isin(FRESH)]
        # fill rate per block (candidates before the fill rule)
        m, _, _ = r3a.rule_mask(x, rule)
        cand = x[m & x.tradable]
        lim = cand.ask1550 * 1.02
        for name, bl in (("back", ["back"]), ("fwd", ["fwd"]), ("fresh", list(FRESH)), ("dev_stacked", ["dev"]), ("all", ["back", "dev", "fwd"])):
            cc = cand[cand.block.isin(bl)]
            R[name]["fill_rate"] = float((cc.C <= lim[cc.index]).mean()) if len(cc) else None
        # pass rule
        fees2 = r3a.trades_for(x, rule, fee_mult=2)[0]
        fees2 = fees2[fees2.block.isin(FRESH)]
        thr = cf.rN_n.abs().quantile(0.99)
        tail = cf[cf.rN_n.abs() < thr]
        rt, rtr = r3a.retail(cf, asc)
        pl = placebo(x, rule, fresh_days, rng)
        fr_, bk, fw = R["fresh"], R["back"], R["fwd"]
        P = {"1_fresh_t>=2.5": {"req": "net/day > 0, t >= 2.5", "got": [fr_.get("day_mean_net_bp"), fr_.get("t")],
                                "ok": fr_.get("day_mean_net_bp", -1) > 0 and fr_.get("t", 0) >= 2.5},
             "2_each_block": {"req": "mean > 0 in back and fwd; fwd t >= 1.5",
                              "got": [bk.get("day_mean_net_bp"), fw.get("day_mean_net_bp"), fw.get("t")],
                              "ok": bk.get("day_mean_net_bp", -1) > 0 and fw.get("day_mean_net_bp", -1) > 0 and fw.get("t", 0) >= 1.5},
             "3_gross_3x_cost": {"req": "gross excess >= 3x cost", "got": [fr_.get("gross_excess_bp"), fr_.get("cost_bp")],
                                 "ok": fr_.get("gross_excess_bp", 0) >= 3 * fr_.get("cost_bp", 1e9)},
             "4_fees2_and_tail": {"req": "net/day > 0 with fees x2 and without top 1% |overnight|",
                                  "got": [r3lib.day_stats(fees2, "net_bp").get("mean"), r3lib.day_stats(tail, "net_bp").get("mean")],
                                  "ok": r3lib.day_stats(fees2, "net_bp").get("mean", -1) > 0 and r3lib.day_stats(tail, "net_bp").get("mean", -1) > 0},
             "5_retail": {"req": "retail (2 x $2,500) net excess > 0 and plain net > 0",
                          "got": [rt.get("pnl_excess_usd"), rt.get("pnl_net_usd")],
                          "ok": rt.get("pnl_excess_usd", -1) > 0 and rt.get("pnl_net_usd", -1) > 0},
             "6_placebo": {"req": "real t > 97.5th pct of 200 placebo t", "got": [fr_.get("t"), float(np.nanpercentile(pl, 97.5))],
                           "ok": fr_.get("t", -9) > np.nanpercentile(pl, 97.5)}}
        if rule.startswith("P"):
            rg = regs(xf[xf.tradable])
            P["7_mechanism_c"] = {"req": "coef on y*F < 0 with t <= -2 (fresh)", "got": [rg["eN_n"]["c"], rg["eN_n"]["t_c"]],
                                  "ok": rg["eN_n"]["c"] < 0 and rg["eN_n"]["t_c"] <= -2}
        allok = all(p["ok"] for p in P.values())
        cons = (2.0 <= (fr_.get("t") or 0) < 2.5) and P["2_each_block"]["ok"] and P["3_gross_3x_cost"]["ok"]
        R["pass_rule"] = P
        R["verdict"] = "PASS" if allok else ("FAIL (consistent but unproven)" if cons else "FAIL")
        R["retail_fresh"] = rt
        R["placebo"] = {"t": pl.tolist(), "p975": float(np.nanpercentile(pl, 97.5)), "share_ge_real": float(np.nanmean(pl >= (fr_.get("t") or 0)))}
        R["retail_by_block"] = {b: r3a.retail(c[c.block == b], asc)[0] for b in ("back", "dev", "fwd")}
        out[rule] = R
        log.info("%s: fresh net/day %.1f t %.2f; back %.1f t %.2f; fwd %.1f t %.2f -> %s", rule, fr_.get("day_mean_net_bp", np.nan),
                 fr_.get("t", np.nan), bk.get("day_mean_net_bp", np.nan), bk.get("t", np.nan), fw.get("day_mean_net_bp", np.nan),
                 fw.get("t", np.nan), R["verdict"])
    # mechanism, whatever the verdict
    mech = {}
    for name, bl in (("dev_stacked", ["dev"]), ("back", ["back"]), ("fwd", ["fwd"]), ("fresh", list(FRESH))):
        mech[name] = regs(x[x.block.isin(bl) & x.tradable])
    v = x[x.block.isin(FRESH) & x.tradable & x.letf & (x.y < 0)].copy()
    v["yF"] = v.y * v.F
    v["q"] = pd.qcut(v.yF.rank(method="first"), 5, labels=False)
    qd = v.groupby(["date", "q"]).eN_n.mean().unstack() * 1e4
    mech["quintiles_fresh_exploratory"] = {"yF_mean": v.groupby("q").yF.mean().tolist(), "mean_bp": qd.mean().tolist(),
                                           "se_bp": (qd.std() / np.sqrt(qd.notna().sum())).tolist(), "n": v.groupby("q").size().tolist()}
    xl = x[x.letf]
    gm = x.assign(month=x.date.str[:7]).groupby("month")
    mech["letf_by_month"] = pd.DataFrame({
        "stocks_with_fund": x[x.letf].groupby(x.date.str[:7]).symbol.nunique(),
        "funds_live": x[x.letf].groupby([x.date.str[:7], "symbol"]).nfunds.max().groupby(level=0).sum(),
        "F_median": xl.groupby(xl.date.str[:7]).F.median(), "F_p90": xl.groupby(xl.date.str[:7]).F.quantile(.9)}).reset_index().rename(columns={"date": "month"}).to_dict("records")
    out["mechanism"] = mech
    # appendix: the other 12 rules on fresh nights (record only)
    app = []
    for rule in r3a.RULES:
        if rule in RULES:
            continue
        c, fr, asc = r3a.trades_for(x, rule)
        s = cell(c, x, list(FRESH), rule)
        app.append({"rule": rule, "trades_per_day": s.get("trades_per_day"), "gross_excess_bp": s.get("gross_excess_bp"),
                    "cost_bp": s.get("cost_bp"), "day_mean_net_bp": s.get("day_mean_net_bp"), "t": s.get("t")})
    out["appendix_other_12_fresh"] = app
    figures(x, trades, out, days)
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "summary.json").write_text(json.dumps(clean(out), indent=1, default=str))
    log.info("done")


def figures(x, trades, out, days):
    shade = {"back": "#fff1e6", "dev": "#eeeeee", "fwd": "#e6f0fb"}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    for k, rule in enumerate(RULES):
        c, asc = trades[rule]
        dm = c.groupby("date").net_bp.mean().reindex(sorted(x.date.unique())).fillna(0)
        t = pd.to_datetime(dm.index)
        a1.plot(t, dm.cumsum(), color=[BLUE, VIOLET][k], lw=1.4, label=rule)
        _, rtr = r3a.retail(c, asc)
        if len(rtr):
            e = rtr.groupby("date").pnl_net.sum().reindex(sorted(x.date.unique())).fillna(0).cumsum()
            a2.plot(pd.to_datetime(e.index), e.values, color=[BLUE, VIOLET][k], lw=1.2, label=rule)
    for ax in (a1, a2):
        for b, dd in days.items():
            ax.axvspan(pd.Timestamp(dd[0]), pd.Timestamp(dd[-1]), color=shade[b], zorder=0)
        ax.axhline(0, color=INK2, lw=.8)
    a1.set_ylabel("cumulative research-book\nnet excess, bp (sum of day means)")
    a1.set_title("R4-A: frozen rules over all nights. Orange = backward (fresh), grey = development (round 3), blue = forward (fresh)")
    a1.legend(fontsize=8)
    a2.set_ylabel("retail book, 2 x $2,500\ncumulative plain net, $")
    save(fig, FIG, "A_equity")
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for k, rule in enumerate(RULES):
        c, _ = trades[rule]
        m = c.groupby("month").net_bp.mean()
        blk = c.groupby("month").block.first()
        ax.plot(range(len(m)), m.values, "-", color=[BLUE, VIOLET][k], lw=1, alpha=.6)
        for i, (mm, val) in enumerate(m.items()):
            ax.plot(i, val, "o", color=INK2 if blk[mm] == "dev" else [BLUE, VIOLET][k], ms=5)
        ax.set_xticks(range(len(m)), m.index, rotation=70, fontsize=7)
    ax.axhline(0, color=INK2, lw=.8)
    ax.set_ylabel("net excess, bp per trade")
    ax.set_title("Monthly mean net excess per rule (grey dots = development months); blue = LETF rule, violet = tug of war")
    save(fig, FIG, "A_by_month")
    mech = out["mechanism"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    labs = ["dev_stacked", "back", "fwd", "fresh"]
    for j, ycol in enumerate(("eN_n", "push")):
        ax = axes[j]
        cs = [mech[l][ycol]["c"] for l in labs]
        se = [mech[l][ycol]["se_c"] for l in labs]
        ax.errorbar(range(4), cs, yerr=[1.96 * s for s in se], fmt="o", color=[RED, BLUE][j], capsize=4)
        ax.axhline(0, color=INK2, lw=.8)
        ax.set_xticks(range(4), ["development", "backward", "forward", "fresh (both)"])
        ax.set_title(f"coefficient on y×F, 95% interval: {'next-night excess' if ycol == 'eN_n' else 'push into the close'}", fontsize=9)
    q = mech["quintiles_fresh_exploratory"]
    axes[2].bar(range(1, 6), q["mean_bp"], color=GRID, edgecolor=INK2)
    axes[2].errorbar(range(1, 6), q["mean_bp"], yerr=[2 * s for s in q["se_bp"]], fmt="none", color=INK2)
    axes[2].axhline(0, color=INK2, lw=.8)
    axes[2].set_xlabel("quintile of y×F among LETF name-nights with y<0 (1 = most negative)")
    axes[2].set_ylabel("next-night excess, bp ±2 se")
    axes[2].set_title("fresh nights, exploratory", fontsize=9)
    save(fig, FIG, "A_mechanism")
    lm = pd.DataFrame(mech["letf_by_month"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.6))
    a1.plot(lm.month, lm.funds_live, "o-", color=BLUE, label="funds with bars")
    a1.plot(lm.month, lm.stocks_with_fund, "o-", color=ORANGE, label="universe stocks with a fund")
    a1.legend(fontsize=8)
    a1.tick_params(axis="x", rotation=70, labelsize=7)
    a1.set_title("Leveraged single-stock ETFs, by month")
    a2.plot(lm.month, lm.F_median, "o-", color=BLUE, label="median F")
    a2.plot(lm.month, lm.F_p90, "o-", color=RED, label="90th percentile F")
    a2.legend(fontsize=8)
    a2.tick_params(axis="x", rotation=70, labelsize=7)
    a2.set_title("F = fund rebalancing volume / stock volume (LETF names)")
    save(fig, FIG, "A_letf_growth")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, rule in zip(axes, RULES):
        p = np.array(out[rule]["placebo"]["t"], float)
        ax.hist(p[np.isfinite(p)], bins=25, color=GRID, edgecolor=INK2)
        real = out[rule]["fresh"].get("t")
        ax.axvline(real, color=RED, lw=2, label=f"real t {real:.2f}")
        ax.axvline(out[rule]["placebo"]["p975"], color=INK2, ls="--", label="97.5th pct")
        ax.set_title(rule, fontsize=9)
        ax.legend(fontsize=8)
        ax.set_xlabel("t of research-book net excess, fresh nights")
    save(fig, FIG, "A_placebo")


if __name__ == "__main__":
    main()
