"""E2 step 1e: on inverted venues (makers pay, takers are paid), do resting orders in the
8 original names keep more of the spread than on Nasdaq, by more than the fee difference?

Realised spread at 120 s against the Nasdaq mid, per trade print with a known aggressor,
2025-03-10..21. Maker fee on the inverted venues is taken as 0.20 c/share (assumption: the
published BYX/EDGA/BX add fees could not be confirmed online on 2026-12-13; it is the
order of magnitude these venues charge). Nasdaq maker side gets +0.20 c rebate.

    .venv-arm\\Scripts\\python experiments/e2_pond/venue_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "e1_quote_depth"))
from common.style import BLUE, INK, ORANGE, mean_se_t, plt, save, setup_logging  # noqa: E402
from e1lib import SYMS, dates, load  # noqa: E402

RES, REP = HERE / "results", HERE / "report"
MAKER_FEE_INVERTED_C = 0.20
NASDAQ_REBATE_C = 0.20


def main():
    log = setup_logging(RES / "venue_check.log", "venue")
    nas = pd.read_pickle(RES / "step0_prints.pkl")
    rows = [{"venue": "XNAS (Nasdaq)", "symbol": s, "date": d, "R_c": g.R_exact.mean() * 100, "n": len(g)}
            for (s, d), g in nas.dropna(subset=["R_exact"]).groupby(["symbol", "date"])]
    mids = {}
    for s in SYMS:
        for d in dates(s):
            if d >= "2025-03-10":
                day = load(s, d)
                tl = day["timeline"]
                mids[(s, d)] = (day["t0_ns"] + (tl.t.to_numpy() * 1e9).astype(np.int64), tl.mid.to_numpy(float))
    for p in sorted(Path("data/e2/venues").glob("*.csv.zst")):
        v = p.name.split(".trades")[0]
        tr = pd.read_csv(p)
        tr = tr[tr.side.isin(["A", "B"])]
        tr["date"] = pd.to_datetime(tr.ts_recv, utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
        for (s, d), g in tr.groupby(["symbol", "date"]):
            if (s, d) not in mids:
                continue
            mt, mm = mids[(s, d)]
            q = g.ts_recv.to_numpy(np.int64) + 120 * 10**9
            i = np.searchsorted(mt, q, side="right") - 1
            m = np.where((i >= 0) & (q <= mt[-1]), mm[np.maximum(i, 0)], np.nan)
            eps = np.where(g.side == "B", 1.0, -1.0)
            R = -eps * (m - g.price.to_numpy(float))
            ok = np.isfinite(R) & (g.ts_recv.to_numpy(np.int64) >= mt[0])
            if ok.any():
                rows.append({"venue": v, "symbol": s, "date": d, "R_c": R[ok].mean() * 100, "n": int(ok.sum())})
    df = pd.DataFrame(rows)
    res = {}
    for v, g in df.groupby("venue"):
        m, se, t = mean_se_t(g.R_c)
        fee = NASDAQ_REBATE_C if v.startswith("XNAS") else -MAKER_FEE_INVERTED_C
        res[v] = {"R_120_c": m, "t": t, "maker_fee_or_rebate_c": fee, "R_after_fee_c": m + fee,
                  "trades_per_stock_day": float(g.n.sum() / 80), "too_thin": bool(g.n.sum() / 80 < 20)}
    log.info(json.dumps(res, indent=1, default=float))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    vs = list(res)
    ax.bar(np.arange(len(vs)) - 0.2, [res[v]["R_120_c"] for v in vs], 0.4, color=BLUE, label="realised spread 120 s")
    ax.bar(np.arange(len(vs)) + 0.2, [res[v]["R_after_fee_c"] for v in vs], 0.4, color=ORANGE, label="after maker fee / rebate")
    for i, v in enumerate(vs):
        ax.text(i, 0.05, f"{res[v]['trades_per_stock_day']:.0f}/day", ha="center", fontsize=8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(vs)), vs, fontsize=8)
    ax.set_ylabel("cents per share")
    ax.set_title("Original 8 names: do inverted venues treat resting orders better?")
    ax.legend(fontsize=8)
    save(fig, REP / "figs", "S4_venues")
    sp = REP / "summary.json"
    summ = json.loads(sp.read_text())
    summ["venue_check"] = res
    sp.write_text(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
