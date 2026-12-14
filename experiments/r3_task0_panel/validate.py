"""Task 0 checks (spec section 6) and figures P_coverage.png, P_gap_hist.png.

    .venv-arm\\Scripts\\python experiments/r3_task0_panel/validate.py --half dev

Writes results/checks_{half}.json, results/breaks_{half}.csv and the figures under report/figs/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.style import BLUE, INK2, RED, plt, save  # noqa: E402

RES, FIG = HERE / "results", HERE / "report" / "figs"
D = Path("data/r3/panel")


def main(half):
    x = pd.read_parquet(D / f"panel_{half}.parquet")
    x["month"] = x.date.str[:7]
    out = {"rows": len(x), "days": int(x.date.nunique()), "names": int(x.symbol.nunique())}
    u = pd.read_csv(HERE / "universe.csv")
    # 1 coverage
    both = x.O.notna() & x.C.notna()
    cov = x[both].groupby("month").symbol.nunique()
    out["coverage_names_by_month"] = cov.to_dict()
    out["namedays_with_O_and_C"] = int(both.sum())
    out["expected_namedays"] = int(x.date.nunique() * len(u))
    last = x[both].groupby("symbol").date.max()
    end = x.date.max()
    out["names_vanishing"] = last[last < end].sort_values().to_dict()
    out["names_never_present"] = sorted(set(u.symbol) - set(x[both].symbol))
    if "O_s1" in x:
        pass
    # 2 rN + rD monthly vs close-to-close (consecutive days only)
    v = x[x.rN.notna() & x.rD.notna()].sort_values(["symbol", "date"])
    s = v.groupby(["symbol", "month"]).agg(sumr=("rN", "sum"), sumd=("rD", "sum"), c_last=("C", "last"),
                                           cp_first=("C_prev", "first"))
    s["err"] = (s.sumr + s.sumd) - np.log(s.c_last / s.cp_first)
    # the sum telescopes only if every row's C_prev is the previous row's C (no missing day, no dropped half day)
    v["chain"] = v.C_prev.values == v.groupby("symbol").C.shift(1).values
    first = v.groupby(["symbol", "month"]).cumcount() == 0
    unbroken = (v.chain | first).groupby([v.symbol, v.month]).all()
    out["monthly_identity_unbroken_symbol_months"] = int(unbroken.sum())
    out["monthly_identity_max_abs_err_unbroken"] = float(s.err[unbroken].abs().max())
    out["monthly_identity_symbol_months_with_gap"] = int((~unbroken).sum())
    # 3 breaks
    b = x[(x.rN.abs() > 0.25)][["date", "symbol", "rN", "C_prev", "O"]].sort_values("rN")
    b.to_csv(RES / f"breaks_{half}.csv", index=False)
    out["breaks_over_25pct"] = int(len(b))
    out["missing_price_namedays"] = int((x.rN.isna() | x.rD.isna()).sum())
    out["break_examples"] = b.head(5).to_dict("records") + b.tail(5).to_dict("records")
    # 4 sanity numbers
    ok = ~x.brk
    out["rN_bp"] = {"mean": float(x.rN[ok].mean() * 1e4), "sd": float(x.rN[ok].std() * 1e4)}
    out["rD_bp"] = {"mean": float(x.rD[ok].mean() * 1e4), "sd": float(x.rD[ok].std() * 1e4)}
    dm = x.groupby("date")[["mN", "mD"]].first() * 1e4
    out["universe_mean_per_day_bp"] = {"overnight": float(dm.mN.mean()), "intraday": float(dm.mD.mean())}
    out["corr_rN_rD_pooled"] = float(x.loc[ok, ["rN", "rD"]].corr().iloc[0, 1])
    # 5 pre-open quote quality
    if "mid0927" in x:
        out["share_with_0927_quote"] = float(x.bid0927.notna().mean())
        out["median_spread0927_bp"] = float(x.spread0927_bp.median())
        out["share_0927_used_last_trade"] = float(x.midlast0927.fillna(False).mean())
        out["median_abs_log_O_over_mid0927_bp"] = float((np.log(x.O / x.mid0927)).abs().median() * 1e4)
        out["share_with_1550_quote"] = float(x.bid1550.notna().mean())
        out["median_spread1550_bp"] = float(x.spread1550_bp.median())
    if "O_s1_open" in x:
        out["s1_open_vs_cross_agree"] = float(((x.O_s1_open - x.O).abs() <= 0.005).mean())
    if "C_s4" in x:
        cc = x[x.C_s4.notna() & x.C.notna()]
        out["s4_close_vs_s1_close_agree"] = float(((cc.C_s4 - cc.C).abs() <= 0.005).mean())
    if "pm_vol" in x:
        out["share_pm_vol_positive"] = float((x.pm_vol > 0).mean())
    (RES / f"checks_{half}.json").write_text(json.dumps(out, indent=1, default=str))
    # figures
    per = x[both].groupby("date").symbol.nunique()
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(pd.to_datetime(per.index), per.values, color=BLUE)
    ax.set_ylim(0, 410)
    ax.set_ylabel("names with official open and close")
    ax.set_title(f"Panel coverage ({half} half)")
    save(fig, FIG, f"P_coverage{'' if half == 'dev' else '_' + half}")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    r = x.rN.dropna() * 100
    ax.hist(r.clip(-40, 40), bins=200, color=BLUE, log=True)
    for t in (-25, 25):
        ax.axvline(t, color=RED, ls="--", lw=1)
    ax.set_xlabel("overnight return r^N = log(open / previous close), % (clipped at ±40)")
    ax.set_ylabel("name-days (log scale)")
    ax.set_title(f"Overnight returns; red = break threshold ±25% ({half} half)")
    save(fig, FIG, f"P_gap_hist{'' if half == 'dev' else '_' + half}")
    print(json.dumps({k: v for k, v in out.items() if k not in ("coverage_names_by_month", "break_examples", "names_vanishing")}, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", default="dev")
    main(ap.parse_args().half)
