"""E1 stage 1 analysis: ladder figures, flow table, markout-model evaluation, selection, stop rule.

    .venv-arm\\Scripts\\python experiments/e1_quote_depth/analyse_stage1.py

Reads results/ladder_*.csv|pkl, flow_table.csv, tsince_table.csv, model_preds.pkl,
seasonal_acceptance.json (if present). Writes report/figs/*.png and report/summary.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common.style import (BLUE, GREEN, INK, INK2, ORANGE, PALETTE, RED, VIOLET, YELLOW,  # noqa: E402
                          mean_se_t, plt, save, setup_logging)
from e1lib import TEST_FROM, day_clustered  # noqa: E402

RES, REP = HERE / "results", HERE / "report"
FIGS = REP / "figs"
SETS = ["F0 book+flow+time", "F1 +raw state", "F2 +surprise", "F3 +venues", "F4 +index", "F2-online"]
QS = (0.5, 0.25, 0.1)
N_STOCK_DAYS = 80


def spearman_by_day(p, col, target):
    def f(g):
        g = g[[col, target]].dropna()
        return g[col].rank().corr(g[target].rank()) if len(g) > 5 else np.nan
    return p.groupby(["symbol", "date"]).apply(f, include_groups=False)


def ladder_figs(summ, out):
    s = pd.read_csv(RES / "ladder_summary.csv")
    lad = s[s.latency == 0.5]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    for rule, col, mk in (("pessimistic", RED, "o"), ("optimistic", BLUE, "s")):
        g = lad[lad.rule == rule].sort_values("delta")
        se = g.net_120_c / g.net_120_t
        ax.errorbar(g.delta, g.net_120_c, yerr=1.96 * se, color=col, marker=mk, capsize=3,
                    label=f"{rule} fill rule")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("quote depth delta, ticks (+1 = one inside, 0 = join the touch, -k = k behind)")
    ax.set_ylabel("net P&L after 120 s, cents/share")
    ax.set_title("Depth ladder: every placement loses money")
    ax.legend(fontsize=8)
    ax = axes[1]
    for rule, col in (("pessimistic", RED), ("optimistic", BLUE)):
        g = lad[lad.rule == rule].sort_values("delta")
        ax.plot(g.delta, g.fills_per_stock_day, color=col, marker="o", label=rule)
    ax.set_yscale("log")
    ax.set_xlabel("quote depth delta, ticks")
    ax.set_ylabel("fills per stock-day (log)")
    ax.set_title("How often each placement is filled")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, out, "L1_depth_ladder")

    fig, ax = plt.subplots(figsize=(10, 4.2))
    g = lad[lad.rule == "pessimistic"].sort_values("delta", ascending=False)
    x = np.arange(len(g))
    w = 0.16
    parts = [("spread capture", g.capture_c, GREEN), ("adverse move 120 s", g.adverse_120_c, RED),
             ("rebate", g.rebate_c, "#00b894"), ("fees", g.fees_c, YELLOW),
             ("net 120 s", g.net_120_c, INK)]
    for k, (lab, v, c) in enumerate(parts):
        ax.bar(x + (k - 2) * w, v, w, color=c, label=lab)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, [f"delta {d:+d}" for d in g.delta])
    ax.set_ylabel("cents per share")
    ax.set_title("Where the money goes at each depth (pessimistic fills, 120 s)")
    ax.legend(fontsize=8, ncol=5, loc="lower left")
    save(fig, out, "L2_components")

    fig, ax = plt.subplots(figsize=(8, 4))
    for k, (_, r) in enumerate(g.iterrows()):
        hs = [0, 5, 30, 120, 300]
        v = [r.capture_c] + [r.capture_c + r[f"adverse_{h}_c"] for h in hs[1:]]
        ax.plot([0.5] + hs[1:], v, marker="o", color=PALETTE[k], label=f"delta {int(r.delta):+d}")
    ax.set_xscale("log")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("seconds after the fill (log; first point = at the fill)")
    ax.set_ylabel("gross P&L, cents/share")
    ax.set_title("Markout curves by depth (pessimistic fills)")
    ax.legend(fontsize=8)
    save(fig, out, "L3_markout_curves")
    summ["ladder"] = s.round(4).to_dict(orient="records")
    summ["reproduction"] = s[s.config == "inside_lat0.2"][["net_30_c", "net_120_c", "net_120_t"]].round(3).to_dict(orient="records")[0]


def flow_figs(summ, out):
    ft = pd.read_csv(RES / "flow_table.csv")
    tt = pd.read_csv(RES / "tsince_table.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    for k, lag in enumerate((0.5, 2.0)):
        g = ft[(ft.lag == lag) & (ft.horizon == 120) & ft.group.isin(["quiet", "continue", "flip"])]
        se = g.net_c / g.t
        ax.bar(np.arange(3) + (k - 0.5) * 0.35, g.net_c, 0.35, yerr=1.96 * se, color=[BLUE, ORANGE][k],
               label=f"features read {lag} s early", capsize=3)
    g = ft[(ft.lag == 0.5) & (ft.horizon == 120) & ft.group.isin(["quiet", "continue", "flip"])]
    ax.set_xticks(range(3), [f"{n}\n({s * 100:.0f}% of fills)" for n, s in zip(g.group, g.share)])
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylabel("net after 120 s, cents/share")
    ax.set_title("Recent trading (10 s) before the fill: quiet vs continue vs flip")
    ax.legend(fontsize=8)
    ax = axes[1]
    for k, lag in enumerate((0.5, 2.0)):
        g = tt[(tt.lag == lag) & (tt.horizon == 120)]
        ax.errorbar(g.median_tsince_s, g.net_c, yerr=1.96 * g.net_c / g.t, marker="o", capsize=3,
                    color=[BLUE, ORANGE][k], label=f"read {lag} s early")
    ax.set_xscale("log")
    ax.set_xlabel("seconds since the last trade (median of each quintile; cut points from the 5 prior days)")
    ax.set_ylabel("net after 120 s, cents/share")
    ax.set_title("The longer the book was quiet, the worse the fill")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, out, "F1_flow_sign")
    summ["flow_table"] = ft.round(4).to_dict(orient="records")
    summ["tsince_table"] = tt.round(4).to_dict(orient="records")


def model_eval(summ, out, log):
    p = pd.read_pickle(RES / "model_preds.pkl")
    p = p[p.date >= TEST_FROM]
    rows, rules = [], []
    for (delta, lag), g in p.groupby(["delta", "lag"]):
        for h in (30, 120):
            for s in SETS:
                col = f"pred_{h}_{s}"
                if col not in g:
                    continue
                rc = spearman_by_day(g, col, f"net_{h}")
                m, se, t = mean_se_t(rc)
                rows.append({"delta": delta, "lag": lag, "horizon": h, "set": s, "rank_corr": m, "se": se, "t": t,
                             "n_stock_days": int(rc.notna().sum())})
            if h != 120:
                continue
            base = g.assign(_d=g["size"] * g.net_120)
            m, se, t, nd = day_clustered(g, "net_120")
            rules.append({"delta": delta, "lag": lag, "set": "all fills", "q": 1.0, "net_c": m * 100, "t": t,
                          "fills_per_stock_day": len(g) / N_STOCK_DAYS,
                          "dollars_per_stock_day": base._d.sum() / N_STOCK_DAYS})
            for s in SETS:
                for q in QS:
                    thr = f"thr_120_{s}_{q}"
                    if thr not in g:
                        continue
                    k = g[g[f"pred_120_{s}"] > g[thr]]
                    m, se, t, nd = day_clustered(k, "net_120")
                    rules.append({"delta": delta, "lag": lag, "set": s, "q": q, "net_c": m * 100, "t": t,
                                  "fills_per_stock_day": len(k) / N_STOCK_DAYS,
                                  "dollars_per_stock_day": (k["size"] * k.net_120).sum() / N_STOCK_DAYS,
                                  "pos_stock_days": float((k.groupby(["symbol", "date"]).net_120.mean() > 0).mean())})
    rc = pd.DataFrame(rows)
    ru = pd.DataFrame(rules)
    rc.to_csv(RES / "model_rank_corr.csv", index=False)
    ru.to_csv(RES / "model_rules.csv", index=False)
    pd.set_option("display.width", 220)
    log.info("\n%s", rc[(rc.lag == 0.5)].round(4).to_string())
    log.info("\n%s", ru[(ru.lag == 0.5)].round(3).to_string())

    # Hawkes vs raw-state baseline: paired by stock-day
    paired = {}
    for (delta, lag), g in p.groupby(["delta", "lag"]):
        a = spearman_by_day(g, "pred_120_F2 +surprise", "net_120")
        b = spearman_by_day(g, "pred_120_F1 +raw state", "net_120")
        c0 = spearman_by_day(g, "pred_120_F0 book+flow+time", "net_120")
        on = spearman_by_day(g, "pred_120_F2-online", "net_120")
        paired[f"delta{delta:+d}_lag{lag}"] = {
            "surprise_minus_raw": mean_se_t(a - b), "raw_minus_base": mean_se_t(b - c0),
            "online_minus_batch": mean_se_t(on - a)}
    summ["hawkes_vs_baseline"] = paired

    # selection: one configuration, lag 0.5, by walk-forward net at 120 s (pessimistic fills)
    cand = ru[(ru.lag == 0.5) & (ru.set != "F2-online")]
    n_configs = len(cand) + 12  # + the 12 ladder configurations of 1b
    best = cand.sort_values("net_c", ascending=False).iloc[0].to_dict()
    stress = ru[(ru.lag == 2.0) & (ru.delta == best["delta"]) & (ru.set == best["set"]) & (ru.q == best["q"])]
    passing = cand[(cand.net_c > 0) & (cand.t >= 3) & (cand.fills_per_stock_day >= 20)]
    summ["selection"] = {"n_configurations_examined": int(n_configs), "best": best,
                         "best_at_lag_2s": stress.iloc[0].to_dict() if len(stress) else None,
                         "n_passing_gate": int(len(passing)),
                         "stop_condition_1_triggered": bool(len(passing) == 0)}
    summ["rank_corr"] = rc.round(4).to_dict(orient="records")
    summ["rules"] = ru.round(4).to_dict(orient="records")
    summ["best_rank_corr_lag0.5"] = float(rc[rc.lag == 0.5].rank_corr.max())

    # figures
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    ax = axes[0]
    g = rc[(rc.lag == 0.5) & (rc.horizon == 120)]
    for k, d in enumerate(sorted(g.delta.unique(), reverse=True)):
        gg = g[g.delta == d].set_index("set").reindex(SETS)
        ax.errorbar(np.arange(len(SETS)) + (k - 1) * 0.15, gg.rank_corr, yerr=1.96 * gg.se, fmt="o", capsize=3,
                    color=PALETTE[k], label=f"delta {d:+d}")
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhline(0.03, color=INK2, lw=0.8, ls="--")
    ax.set_xticks(range(len(SETS)), [s.replace(" ", "\n", 1) for s in SETS], fontsize=8)
    ax.set_ylabel("out-of-sample rank correlation\nwith realised net (120 s)")
    ax.set_title("Can the model rank fills? (per stock-day, 95% CI)")
    ax.legend(fontsize=8)
    ax = axes[1]
    g = ru[(ru.lag == 0.5)]
    for k, d in enumerate(sorted(g.delta.unique(), reverse=True)):
        gg = g[(g.delta == d) & (g.set == "F4 +index")].sort_values("q", ascending=False)
        allf = g[(g.delta == d) & (g.set == "all fills")]
        x = np.concatenate([[1.0], gg.q.to_numpy()])
        y = np.concatenate([allf.net_c.to_numpy(), gg.net_c.to_numpy()])
        ax.plot(x, y, marker="o", color=PALETTE[k], label=f"delta {d:+d}")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks([1.0, 0.5, 0.25, 0.1], ["all", "best 50%", "best 25%", "best 10%"])
    ax.set_ylabel("net after 120 s, cents/share")
    ax.set_title("Quote only on the fills the model likes most (full feature set)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, out, "M1_model")

    # coefficient-free view: realised net by decile of the best set's prediction
    g = p[(p.lag == 0.5) & (p.delta == 1)].copy()
    g["dec"] = g.groupby(["symbol", "date"])["pred_120_F4 +index"].transform(
        lambda x: pd.qcut(x.rank(method="first"), 10, labels=False))
    dm = g.groupby(["dec", "symbol", "date"]).net_120.mean().groupby("dec")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    m, se = dm.mean() * 100, dm.std() / np.sqrt(dm.size()) * 100
    ax.bar(m.index + 1, m, yerr=1.96 * se, color=BLUE, capsize=3)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("decile of predicted net within the day (10 = model's favourite fills)")
    ax.set_ylabel("realised net 120 s, cents")
    ax.set_title("Delta +1: realised P&L by prediction decile (out of sample)")
    save(fig, out, "M2_deciles")


def main():
    log = setup_logging(RES / "analyse_stage1.log", "e1a")
    summ = {}
    ladder_figs(summ, FIGS)
    flow_figs(summ, FIGS)
    if (RES / "model_preds.pkl").exists():
        model_eval(summ, FIGS, log)
    if (RES / "seasonal_acceptance.json").exists():
        summ["seasonal_acceptance"] = json.loads((RES / "seasonal_acceptance.json").read_text())
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    log.info("selection: %s", json.dumps(summ.get("selection"), indent=1, default=float))


if __name__ == "__main__":
    main()
