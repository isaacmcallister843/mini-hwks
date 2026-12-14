"""E2 step 1d (analysis): realised-spread screen over the sampled names, W1 days on disk.

    .venv-x64\\Scripts\\python experiments/common/dbn_to_csv.py "data/e2/screen/*.dbn.zst" \
        --cols ts_recv,ts_event,symbol,side,price,size,bid_px_00,ask_px_00
    .venv-arm\\Scripts\\python experiments/e2_pond/screen.py

For every trade with a known aggressor (side B or A; side N = hidden, excluded and
counted) after 10:00 whose last one-minute Nasdaq spread was at least 3 ticks:

    R      = -eps * (m_after - p)       m_after = first one-minute mid at or after t + 120 s
    inside = R - 1 tick + rebate - fees (proxy for a quote one tick inside the spread)

Per name: trades/day, median size, mean R and inside (cents, mean of daily means),
SE across days, LCB = mean(inside) - 1 SE; names need >= 30 qualifying trades a day.
Writes results/screen_names.csv, report/figs/S1..S3, and the step 1 block of summary.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.style import INK, INK2, PALETTE, mean_se_t, plt, save, setup_logging  # noqa: E402

from minihawks.toxicity import CostModel  # noqa: E402

RES, REP = HERE / "results", HERE / "report"
COSTS = CostModel()
CATS = ["common", "etf", "adr", "cef", "pref_note", "unknown"]
BUCKETS = ["$0.2-1M", "$1-3M", "$3-15M", ">$15M"]


def day_stats(day):
    tr = pd.concat([pd.read_csv(p) for p in sorted(Path("data/e2/screen").glob(f"{day}.trades.*.csv.zst"))])
    bb = pd.concat([pd.read_csv(p) for p in sorted(Path("data/e2/screen").glob(f"{day}.bbo-1m.*.csv.zst"))])
    bb = bb.sort_values(["symbol", "ts_recv"])
    bb["mid"] = (bb.bid_px_00 + bb.ask_px_00) / 2
    bb["spr"] = (bb.ask_px_00 - bb.bid_px_00) / 0.01
    hidden = tr.groupby("symbol").apply(lambda g: g.loc[g.side == "N", "size"].sum() / g["size"].sum(),
                                        include_groups=False)
    tr = tr[tr.side.isin(["A", "B"])]
    out = []
    for sym, g in tr.groupby("symbol"):
        b = bb[bb.symbol == sym]
        if len(b) < 10:
            continue
        bt = b.ts_recv.to_numpy(np.int64)
        mid, spr = b.mid.to_numpy(float), b.spr.to_numpy(float)
        t = g.ts_event.to_numpy(np.int64)
        j = np.searchsorted(bt, t + 120 * 10**9, side="left")
        m_after = np.where(j < len(bt), mid[np.minimum(j, len(bt) - 1)], np.nan)
        k = np.searchsorted(bt, t, side="right") - 1
        s_last = np.where(k >= 0, spr[np.maximum(k, 0)], np.nan)
        eps = np.where(g.side.to_numpy() == "B", 1.0, -1.0)
        R = -eps * (m_after - g.price.to_numpy(float))
        ok = (s_last >= 3 - 1e-6) & np.isfinite(R) & np.isfinite(s_last)
        inside = R - 0.01 + COSTS.maker_rebate_per_share - COSTS.fees_per_share
        out.append({"symbol": sym, "date": day, "n": int(ok.sum()), "n_all": len(g),
                    "med_size": float(np.median(g["size"])), "R_c": float(np.mean(R[ok]) * 100) if ok.any() else np.nan,
                    "inside_c": float(np.mean(inside[ok]) * 100) if ok.any() else np.nan,
                    "med_spread_ticks": float(np.nanmedian(spr)), "hidden_share": float(hidden.get(sym, np.nan))})
    return pd.DataFrame(out)


def main():
    log = setup_logging(RES / "screen.log", "e2s")
    days = pd.read_csv(RES / "screen_days.csv").date.tolist()
    sd = pd.concat([day_stats(d) for d in days], ignore_index=True)
    sd.to_csv(RES / "screen_name_days.csv", index=False)
    meta = pd.read_csv(RES / "prefilter.csv").set_index("symbol")
    g = sd.groupby("symbol")
    names = pd.DataFrame({
        "days": g.size(), "trades_per_day": g.n.mean(), "med_size": g.med_size.median(),
        "R_c": g.R_c.mean(), "inside_c": g.inside_c.mean(),
        "inside_se_c": g.inside_c.std(ddof=1) / np.sqrt(g.size()),
        "med_spread_ticks": g.med_spread_ticks.median(), "hidden_share": g.hidden_share.mean()})
    names["LCB_c"] = names.inside_c - names.inside_se_c
    names = names.join(meta[["category", "dv_bucket", "px", "dv", "name"]])
    names["eligible"] = (names.trades_per_day >= 30) & (names.days == len(days))
    names = names.sort_values("LCB_c", ascending=False)
    names.to_csv(RES / "screen_names.csv")
    el = names[names.eligible]
    strata = el.groupby(["category", "dv_bucket"]).agg(n=("inside_c", "size"), inside_c=("inside_c", "mean"),
                                                       R_c=("R_c", "mean")).reset_index()
    big_pos = strata[(strata.n >= 20) & (strata.inside_c > 0)]
    n_lcb = int((el.LCB_c > 0).sum())
    stop = bool(len(big_pos) == 0 and n_lcb < 8)
    res = {"days": days, "names_screened": int(len(names)), "names_eligible": int(len(el)),
           "names_LCB_pos": n_lcb, "strata": strata.round(4).to_dict(orient="records"),
           "strata_20plus_positive": big_pos.round(4).to_dict(orient="records"),
           "pooled_inside_c": mean_se_t(el.inside_c)[:3], "pooled_R_c": mean_se_t(el.R_c)[:3],
           "share_names_R_above_1.2c": float((el.R_c > 1.2).mean()),
           "stop_condition_2_triggered": stop,
           "top20": el.head(20)[["category", "dv_bucket", "px", "trades_per_day", "med_spread_ticks", "R_c",
                                 "inside_c", "LCB_c", "name"]].round(3).reset_index().to_dict(orient="records")}
    log.info("eligible %d, LCB>0: %d, stop: %s", len(el), n_lcb, stop)
    log.info("\n%s", strata.round(3).to_string())
    log.info("\n%s", el.head(25)[["category", "dv_bucket", "px", "trades_per_day", "med_spread_ticks", "R_c",
                                   "inside_c", "LCB_c"]].round(3).to_string())

    # ---- figures
    piv = strata.pivot(index="category", columns="dv_bucket", values="inside_c").reindex(index=CATS, columns=BUCKETS)
    cnt = strata.pivot(index="category", columns="dv_bucket", values="n").reindex(index=CATS, columns=BUCKETS)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    v = np.nanmax(np.abs(piv.to_numpy()))
    im = ax.imshow(piv.to_numpy(), cmap="RdBu", vmin=-v, vmax=v, aspect="auto")
    for i in range(len(CATS)):
        for j in range(len(BUCKETS)):
            val, n = piv.iloc[i, j], cnt.iloc[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:+.2f}c\nn={int(n)}", ha="center", va="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(BUCKETS)), BUCKETS)
    ax.set_yticks(range(len(CATS)), CATS)
    ax.set_xlabel("median Nasdaq dollar volume per day")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="mean 'inside' proxy, cents/share")
    ax.set_title("Where would a quote one tick inside the spread have kept money? (blue = yes)")
    save(fig, REP / "figs", "S1_pond_map")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, c in enumerate(CATS):
        s = el[el.category == c]
        ax.scatter(s.med_spread_ticks, s.R_c, s=10, alpha=0.6, color=PALETTE[k], label=f"{c} ({len(s)})", lw=0)
    ax.set_xscale("log")
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhline(1.2, color=INK2, lw=0.8, ls="--")
    ax.text(ax.get_xlim()[1], 1.25, "needed to pay for one tick + costs", ha="right", fontsize=8, color=INK2)
    ax.set_xlabel("median Nasdaq spread, ticks (log)")
    ax.set_ylabel("realised spread at 2-3 min, cents")
    ax.set_ylim(np.nanpercentile(el.R_c, 1) - 1, np.nanpercentile(el.R_c, 99) + 1)
    ax.set_title("Realised spread kept by resting orders, one point per name")
    ax.legend(fontsize=7, ncol=3)
    save(fig, REP / "figs", "S2_spread_vs_realised")

    fig, ax = plt.subplots(figsize=(8, 5))
    top = el.head(25).iloc[::-1]
    cols = [PALETTE[CATS.index(c)] if c in CATS else INK2 for c in top.category]
    ax.barh(range(len(top)), top.inside_c, color=cols, xerr=top.inside_se_c, error_kw={"lw": 0.8})
    ax.set_yticks(range(len(top)), [f"{s} ({c})" for s, c in zip(top.index, top.category)], fontsize=7)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("mean 'inside' proxy on W1, cents/share (bar = 1 SE)")
    ax.set_title("Top 25 names by lower bound (biased upward: picked on the same days)")
    save(fig, REP / "figs", "S3_top_names")

    REP.mkdir(parents=True, exist_ok=True)
    sp = REP / "summary.json"
    summ = json.loads(sp.read_text()) if sp.exists() else {}
    summ["step1"] = res
    sp.write_text(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
