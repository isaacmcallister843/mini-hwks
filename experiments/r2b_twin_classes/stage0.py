"""R2-B Stage 0: build the pair list (spec section 2). $0 beyond cents of daily bars.

    .venv-arm\\Scripts\\python experiments/r2b_twin_classes/stage0.py

Inputs: data/r2b/ohlcv1d.csv.zst (XNAS.ITCH daily bars 2025-03-03..2026-10-30 for every candidate;
the spec's data/screen/ohlcv1d.csv only covers 2025-03-03..03-07), the March 2025 median spreads in
experiments/e2_pond/results/prefilter.csv, and Nasdaq one-minute quotes on 2025-09-02/03
(data/r2b/spread_bbo1m_*.csv.zst) for legs missing from prefilter.csv.
Writes results/stage0_table.csv (every candidate, why kept or dropped) and results/pairs.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.style import setup_logging  # noqa: E402
from get_data import EXCLUDED, NASDAQ_PAIRS, NYSE_PAIRS  # noqa: E402

RES = HERE / "results"


def main():
    log = setup_logging(RES / "stage0.log", "r2b0")
    o = pd.read_csv("data/r2b/ohlcv1d.csv.zst")
    o["date"] = pd.to_datetime(o.ts_event, utc=True).dt.strftime("%Y-%m-%d")
    o["dv"] = o.close * o.volume
    close = o.pivot_table(index="date", columns="symbol", values="close")
    dvol = o.groupby("symbol").dv.median()
    days_traded = o.groupby("symbol").size()

    p = pd.read_csv(HERE.parent / "e2_pond/results/prefilter.csv").set_index("symbol")
    sp_mar = (p.med_spread_ticks * 0.01 / p.px * 1e4)
    b = pd.concat([pd.read_csv(f) for f in sorted(Path("data/r2b").glob("spread_bbo1m_*.csv.zst"))])
    b = b[(b.bid_px_00 > 0) & (b.ask_px_00 > b.bid_px_00)]
    b["sp_bp"] = (b.ask_px_00 - b.bid_px_00) / ((b.ask_px_00 + b.bid_px_00) / 2) * 1e4
    sp_sep = b.groupby("symbol").sp_bp.median()

    rows = []
    allpairs = ([(a, c, "nasdaq") for a, c in NASDAQ_PAIRS] + [(a, c, "nyse") for a, c in NYSE_PAIRS]
                + [(a, c, "excluded") for a, c in EXCLUDED])
    for a, c, tier in allpairs:
        r = {"pair": f"{a}/{c}", "a": a, "b": c, "tier": tier}
        if a not in close or c not in close:
            r["reason"] = "leg missing in daily bars"
            rows.append(r)
            continue
        thin, liq = (a, c) if dvol.get(a, 0) < dvol.get(c, 0) else (c, a)
        r.update(thin=thin, liquid=liq, thin_dv=float(dvol.get(thin, np.nan)), liq_dv=float(dvol.get(liq, np.nan)),
                 thin_days=int(days_traded.get(thin, 0)), liq_days=int(days_traded.get(liq, 0)))
        lr = np.log(close[a] / close[c]).dropna()
        dlr = lr.diff().dropna()
        r.update(days_both=int(len(lr)), prem_mean=float(lr.mean()) if len(lr) else np.nan,
                 dprem_sd_pct=float(dlr.std() * 100) if len(dlr) > 5 else np.nan,
                 max_jump_pct=float(dlr.abs().max() * 100) if len(dlr) else np.nan)
        r["thin_sp_mar_bp"] = float(sp_mar.get(thin, np.nan))
        r["liq_sp_mar_bp"] = float(sp_mar.get(liq, np.nan))
        r["thin_sp_sep_bp"] = float(sp_sep.get(thin, np.nan))
        r["liq_sp_sep_bp"] = float(sp_sep.get(liq, np.nan))
        # spread used: March 2025 (spec) where present, else September 2025 quotes
        r["thin_sp_bp"] = r["thin_sp_mar_bp"] if np.isfinite(r["thin_sp_mar_bp"]) else r["thin_sp_sep_bp"]
        r["liq_sp_bp"] = r["liq_sp_mar_bp"] if np.isfinite(r["liq_sp_mar_bp"]) else r["liq_sp_sep_bp"]
        why = []
        if tier == "excluded":
            why.append("unequal dividends (spec)")
        if not (r["dprem_sd_pct"] < 1.0):
            why.append(f"premium daily sd {r['dprem_sd_pct']:.2f}% >= 1%")
        if not (r["max_jump_pct"] <= 2.0):
            why.append(f"ratio jump {r['max_jump_pct']:.1f}% > 2%")
        if not (r["thin_sp_bp"] >= 15):
            why.append(f"thin spread {r['thin_sp_bp']:.1f} bp < 15")
        if not (r["liq_sp_bp"] <= r["thin_sp_bp"] / 3):
            why.append(f"liquid spread {r['liq_sp_bp']:.1f} bp > 1/3 of thin")
        if not (r["thin_dv"] >= 50_000):
            why.append(f"thin Nasdaq $vol {r['thin_dv'] / 1e3:.0f}k < 50k")
        r["passes"] = not why
        r["reason"] = "; ".join(why) if why else "kept"
        rows.append(r)
    t = pd.DataFrame(rows)
    nas_ok = t[(t.tier == "nasdaq") & t.passes & (t.pair != "GOOGL/GOOG")]
    use_nyse = len(nas_ok) < 6
    keep = t[t.passes & (t.pair != "GOOGL/GOOG") & ((t.tier == "nasdaq") | ((t.tier == "nyse") & use_nyse))]
    keep = keep.sort_values("thin_sp_bp", ascending=False).head(10)
    t["selected"] = t.pair.isin(keep.pair)
    t.loc[(t.tier == "nyse") & t.passes & ~use_nyse, "reason"] = "passes, but second tier not needed"
    t.to_csv(RES / "stage0_table.csv", index=False)
    pairs = keep[["pair", "thin", "liquid", "tier", "thin_sp_bp", "liq_sp_bp", "dprem_sd_pct", "thin_dv", "prem_mean"]].copy()
    pairs["role"] = "trade"
    g = t[t.pair == "GOOGL/GOOG"].iloc[0]
    ctrl = pd.DataFrame([{"pair": g.pair, "thin": g.thin, "liquid": g.liquid, "tier": "control",
                          "thin_sp_bp": g.thin_sp_bp, "liq_sp_bp": g.liq_sp_bp, "dprem_sd_pct": g.dprem_sd_pct,
                          "thin_dv": g.thin_dv, "prem_mean": g.prem_mean, "role": "control"}])
    pairs = pd.concat([pairs, ctrl], ignore_index=True)
    pairs.to_csv(RES / "pairs.csv", index=False)
    info = {"candidates": len(t), "pass_all_filters": int(t.passes.sum()), "nasdaq_pass": int(len(nas_ok)),
            "second_tier_used": bool(use_nyse), "kept": keep.pair.tolist(), "stop_fewer_than_4": bool(len(keep) < 4)}
    (RES / "stage0.json").write_text(json.dumps(info, indent=1))
    pd.set_option("display.width", 250)
    log.info("\n%s", t[["pair", "tier", "thin", "thin_dv", "dprem_sd_pct", "max_jump_pct", "thin_sp_bp", "liq_sp_bp",
                        "reason"]].round(2).to_string())
    log.info("%s", info)


if __name__ == "__main__":
    main()
