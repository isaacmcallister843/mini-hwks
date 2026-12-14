"""Task 0 part D: build the fresh blocks, stack the three blocks, run the permitted checks.

    .venv-x64\\Scripts\\python experiments/common/dbn_to_csv.py "data/r3/panel/back/**/*.dbn.zst"   (and test/)
    .venv-arm\\Scripts\\python experiments/r4_task0/build_all.py

1. build_panel.build for `back` and `test` (forward) with the round 3 code path (09:25/09:27 quotes and the
   pre-market hour not bought: NaN columns).
2. panel_all.parquet: the three blocks stacked with a `block` column (back, dev, fwd); every rolling column
   recomputed across block boundaries with the same formulas as build_panel.build. panel_dev.parquet untouched.
3. Checks allowed on fresh blocks (Task 0 spec): coverage per month, the adding-up identity, break flags, share
   of name-days with a 15:50 quote and the median 15:50 spread. No mean returns, no signals.
Writes results/checks.json, report/figs/P_coverage_all.png. Progress: results/build_all.log.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "r3_task0_panel"))
from common.style import BLUE, GREEN, INK2, ORANGE, plt, save, setup_logging  # noqa: E402
import build_panel  # noqa: E402
from get_data import calendar  # noqa: E402

D = Path("data/r3/panel")
RES, FIG = HERE / "results", HERE / "report" / "figs"
BLOCKS = {"back": "back", "dev": "dev", "fwd": "test"}      # block name -> panel file suffix / raw folder
ROLL = ["C_prev", "rN", "rD", "brk", "dv", "dv20", "sdN20", "sdD20", "mN", "mD", "eN", "eD"]


def stack():
    """Recompute the rolling columns from the raw daily rows of all three blocks (half days included, as in
    build_panel.build, so the night after a 13:00 close keeps its previous close), then attach each block's
    quote and SPY columns."""
    u = pd.read_csv(HERE.parent / "r3_task0_panel" / "universe.csv")
    days, short = calendar()
    o = pd.concat([build_panel.daily(half) for half in BLOCKS.values()])
    o = o[o.symbol.isin(u.symbol) & o.date.isin(days)].drop_duplicates(["symbol", "date"]).sort_values(["symbol", "date"])
    dix = {d: i for i, d in enumerate(days)}
    o["di"] = o.date.map(dix)
    # same formulas as build_panel.build, now over the stacked rows
    o["C_prev"] = o.groupby("symbol").C.shift(1)
    o.loc[o.groupby("symbol").di.diff() != 1, "C_prev"] = np.nan
    o["rN"] = np.log(o.O / o.C_prev)
    o["rD"] = np.log(o.C / o.O)
    o["brk"] = (o.rN.abs() > 0.25) | o.rN.isna() | o.rD.isna()
    o["dv"] = o.C * o.volume
    g = o.groupby("symbol")
    o["dv20"] = g.dv.transform(lambda s: s.shift(1).rolling(20, min_periods=10).median())
    ok = ~o.brk
    o["rN_ok"], o["rD_ok"] = o.rN.where(ok), o.rD.where(ok)
    o["sdN20"] = g.rN_ok.transform(lambda s: s.shift(1).rolling(20, min_periods=15).std())
    o["sdD20"] = g.rD_ok.transform(lambda s: s.shift(1).rolling(20, min_periods=15).std())
    o = o[~o.date.isin(short)].drop(columns=["rN_ok", "rD_ok", "di"])
    parts = []
    for b, half in BLOCKS.items():
        x = pd.read_parquet(D / f"panel_{half}.parquet")
        x["date"] = x.date.astype(str)
        parts.append(x.assign(block=b))
    x = pd.concat(parts, ignore_index=True)
    keep = [c for c in x.columns if c not in ROLL + ["O", "C", "C_s4", "O_s1_open", "volume"]]
    x = x[keep].merge(o, on=["date", "symbol"], how="left")
    v = x[~x.brk]
    m = v.groupby("date")[["rN", "rD"]].mean().rename(columns={"rN": "mN", "rD": "mD"})
    x = x.merge(m, on="date", how="left")
    x["eN"], x["eD"] = x.rN - x.mN, x.rD - x.mD
    return x.sort_values(["date", "symbol"]).reset_index(drop=True)


def checks(x, log):
    out = {}
    x = x.copy()
    x["month"] = x.date.str[:7]
    both = x.O.notna() & x.C.notna()
    cov = x.assign(both=both).groupby(["block", "month"]).agg(names_both=("both", "sum"), days=("date", "nunique"))
    cov["names_per_day"] = cov.names_both / cov.days
    out["coverage_by_month"] = cov.reset_index().to_dict("records")
    # adding-up identity per stock-month without gaps: sum rN + sum rD == log(C_last / C_prev_first)
    y = x[x.rN.notna() & x.rD.notna()].copy()
    agg = y.groupby(["block", "symbol", "month"]).agg(sN=("rN", "sum"), sD=("rD", "sum"), n=("date", "size"),
                                                       c0=("C_prev", "first"), c1=("C", "last"))
    full = x.groupby(["block", "symbol", "month"]).date.size()
    agg = agg[agg.n == full.reindex(agg.index)]
    hd_months = {d[:7] for d in calendar()[1]}       # a dropped 13:00 day is a gap in the month's chain
    agg = agg[~agg.index.get_level_values("month").isin(hd_months)]
    err = (agg.sN + agg.sD - np.log(agg.c1 / agg.c0)).abs()
    out["adding_up"] = {b: {"stock_months": int((agg.index.get_level_values(0) == b).sum()),
                            "max_abs_err": float(err[err.index.get_level_values(0) == b].max())} for b in BLOCKS}
    out["breaks"] = x.groupby("block").brk.agg(["sum", "size"]).rename(columns={"sum": "brk", "size": "rows"}).to_dict("index")
    out["breaks_excl_first_day"] = {b: int(x[(x.block == b) & (x.date != x[x.block == b].date.min())].brk.sum()) for b in BLOCKS}
    out["quote1550"] = {b: {"share_with_quote": float(x[x.block == b].bid1550.notna().mean()),
                            "median_spread_bp": float(x[x.block == b].spread1550_bp.median())} for b in BLOCKS}
    first = {}
    for c in ("C_prev", "dv20", "sdN20", "sdD20"):
        bb = x[(x.block == "back") & x[c].notna()]
        first[c] = {"first_date_any": bb.date.min(),
                    "first_date_half_of_names": bb.groupby("date").size().pipe(lambda s: s[s >= 200].index.min())}
    out["back_rolling_first"] = first
    out["names_by_block"] = x.groupby("block").symbol.nunique().to_dict()
    out["days_by_block"] = x.groupby("block").date.nunique().to_dict()
    out["date_range_by_block"] = {b: [x[x.block == b].date.min(), x[x.block == b].date.max()] for b in BLOCKS}
    # names that appear late in the backward block (listed later, ticker changes)
    fb = x[x.block == "back"].groupby("symbol").date.min()
    out["back_names_first_seen_after_first_month"] = sorted(fb[fb > "2024-07-31"].index.tolist())
    out["back_names_missing"] = sorted(set(x.symbol) - set(fb.index))
    # C (EQUS.SUMMARY) vs C_s4 (Nasdaq closing cross) agreement
    z = x[x.C.notna() & x.C_s4.notna()]
    out["close_agree_s1_s4"] = {b: float((np.abs(z[z.block == b].C - z[z.block == b].C_s4) < 0.005).mean()) for b in BLOCKS}
    log.info("checks %s", json.dumps({k: v for k, v in out.items() if k != "coverage_by_month"}, default=str)[:2000])
    # figure
    fig, ax = plt.subplots(figsize=(11, 3.6))
    cb = cov.reset_index()
    cols = {"back": ORANGE, "dev": INK2, "fwd": BLUE}
    for b in BLOCKS:
        s = cb[cb.block == b]
        ax.bar(s.month, s.names_per_day, color=cols[b], label={"back": "backward (new)", "dev": "development (round 3)", "fwd": "forward (new)"}[b])
    ax.axhline(400, color=INK2, ls="--", lw=.8)
    ax.set_ylabel("names a day with both official prices")
    ax.tick_params(axis="x", rotation=70, labelsize=7)
    ax.set_title("Coverage: names with an official open and close, by month (universe = 400)")
    ax.legend(fontsize=8)
    save(fig, FIG, "P_coverage_all")
    return out


def main():
    log = setup_logging(RES / "build_all.log", "t0")
    t0 = time.perf_counter()
    if "--skip-blocks" not in sys.argv:
        for half in ("back", "test"):
            build_panel.build(half)
    log.info("blocks built in %.1fs", time.perf_counter() - t0)
    x = stack()
    x.to_parquet(D / "panel_all.parquet", index=False)
    log.info("panel_all: %d rows, %d days", len(x), x.date.nunique())
    # dev rows of panel_all vs panel_dev: identical except where history now reaches back into the backward block
    d0 = pd.read_parquet(D / "panel_dev.parquet")
    d0["date"] = d0.date.astype(str)
    a = x[x.block == "dev"].drop(columns=["block"]).sort_values(["date", "symbol"]).reset_index(drop=True)
    d0 = d0.sort_values(["date", "symbol"]).reset_index(drop=True)
    late = sorted(a.date.unique())[25:]
    diff = {}
    for c in ROLL + ["mN", "eN"]:
        u, w = a[a.date.isin(late)][c], d0[d0.date.isin(late)][c]
        diff[c] = float(np.nanmax(np.abs(u.astype(float).values - w.astype(float).values))) if len(u) == len(w) else "rows differ"
    log.info("dev rows after day 25: max abs diff vs panel_dev %s", diff)
    out = checks(x, log)
    out["dev_rows_vs_panel_dev_after_day25"] = diff
    out["seconds"] = time.perf_counter() - t0
    (RES / "checks.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
