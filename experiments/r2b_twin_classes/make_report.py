"""R2-B report: Stage 0 stop. Figure B0 (the pair filters) and report/summary.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.style import BLUE, GREEN, INK, INK2, ORANGE, RED, plt, save  # noqa: E402

t = pd.read_csv(HERE / "results/stage0_table.csv")
REP = HERE / "report"
FIG = REP / "figs"
FIG.mkdir(parents=True, exist_ok=True)

liq_ok = t.thin_sp_bp.notna() & (t.thin_sp_bp >= 15) & (t.liq_sp_bp <= t.thin_sp_bp / 3) & (t.thin_dv >= 5e4)
liq_ok_sep = t.thin_sp_sep_bp.notna() & (t.thin_sp_sep_bp >= 15) & (t.liq_sp_sep_bp <= t.thin_sp_sep_bp / 3) & (t.thin_dv >= 5e4)
spec_ok = t.tier != "excluded"

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
x = t.thin_sp_bp.fillna(t.thin_sp_sep_bp)
y = t.liq_sp_bp / x
c = np.where(t.tier == "excluded", INK2, np.where(t.thin_dv < 5e4, ORANGE, BLUE))
ax.scatter(x, y, c=c, s=40)
for _, r in t.iterrows():
    xx = r.thin_sp_bp if np.isfinite(r.thin_sp_bp) else r.thin_sp_sep_bp
    if np.isfinite(xx) and np.isfinite(r.liq_sp_bp):
        ax.annotate(r.pair, (xx, r.liq_sp_bp / xx), fontsize=7, xytext=(3, 2), textcoords="offset points")
ax.axvline(15, color=RED, ls="--", lw=1)
ax.axhline(1 / 3, color=RED, ls="--", lw=1)
ax.fill_between([15, 3000], 0, 1 / 3, color=GREEN, alpha=0.08)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("thin-leg median spread, bp (March 2025)")
ax.set_ylabel("liquid-leg spread / thin-leg spread")
ax.set_title("B0a. Spread filters: a pair must sit in the green box\n(orange = thin leg trades < $50k a day on Nasdaq; grey = unequal dividends)", fontsize=10)
ax = axes[1]
ax.scatter(t.dprem_sd_pct, t.max_jump_pct, c=c, s=40)
for _, r in t.iterrows():
    ax.annotate(r.pair, (r.dprem_sd_pct, r.max_jump_pct), fontsize=7, xytext=(3, 2), textcoords="offset points")
ax.axvline(1, color=RED, ls="--", lw=1)
ax.axhline(2, color=RED, ls="--", lw=1)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("sd of daily change in log(price A / price B), %")
ax.set_ylabel("largest one-day jump in the ratio, %")
ax.set_title("B0b. Premium filters: must be left of 1% and below 2%\n(only GOOGL/GOOG passes, and it is the control)", fontsize=10)
fig.tight_layout()
save(fig, FIG, "B0_pair_filters")

summ = {
    "experiment": "R2-B twin share classes",
    "decision": "STOP at Stage 0: 0 of 35 candidate pairs pass the filters (need 4)",
    "candidates": int(len(t)), "pass_all_filters": 0,
    "pass_spread_and_volume_filters_march": t[liq_ok & spec_ok].pair.tolist(),
    "pass_spread_and_volume_filters_september": t[liq_ok_sep & spec_ok].pair.tolist(),
    "pass_premium_filters": t[(t.dprem_sd_pct < 1) & (t.max_jump_pct < 2)].pair.tolist(),
    "pairs": t[["pair", "tier", "thin", "liquid", "thin_dv", "liq_dv", "thin_sp_bp", "liq_sp_bp", "thin_sp_sep_bp",
                "liq_sp_sep_bp", "dprem_sd_pct", "max_jump_pct", "reason"]].round(4).to_dict("records"),
    "M1_M4": "not run (stopped at Stage 0)",
    "gate": "not reached", "frozen_variant": None, "test_pass_items": None,
    "spend_usd": {"ohlcv1d_2025-03_to_2026-10": 0.0425, "bbo1m_september_spread_check": 0.0102, "total": 0.0527},
    "five_tests": {"latency": "not tested", "cost": "not tested", "exit": "not tested", "robustness": "not tested",
                   "ibkr": "not tested"},
}
(REP / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
print(summ["pass_spread_and_volume_filters_march"], summ["pass_spread_and_volume_filters_september"], summ["pass_premium_filters"])
