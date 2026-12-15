"""Task 0 (round 6), part 5: R5-A's closing numbers (information only; nothing here can reopen R5-A), the bill rate,
and the yardstick check.

    .venv-arm\\Scripts\\python experiments/r6_task0/r5a_closing.py

Uses round 5's code (experiments/r5a_index_reversal/analysis.py) and data (data/r5/daily.parquet), threshold 1%.
Periods: development L0 = market series 1999-03-03 to 2018-12-31; test L15 = SPY/QQQ book 2019-01-02 to 2026-11-25.
Output: results/r5a_closing.json.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import timing as T  # noqa: E402

spec = importlib.util.spec_from_file_location("r5a", HERE.parent / "r5a_index_reversal" / "analysis.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
TH = 0.01


def bill_rate(d):
    """French rf to its last day, then dtb3 (percent a year) / 100 / 252."""
    rf = d.rf.copy()
    last = rf.last_valid_index()
    alt = d.dtb3.ffill() / 100 / 252
    rf.loc[rf.index > last] = alt.loc[rf.index > last]
    return rf, last


def ewvar(r, hl=10):
    """Exponentially weighted mean of squared daily returns through day t, half-life 10 trading days."""
    return (r.fillna(0.0) ** 2).ewm(halflife=hl, adjust=False).mean()


def regs(r, S, rf, a, b):
    """r_{t+1} - rf_{t+1} on 1{S_t >= 1%} alone, then with sigma^2_t (NW 10 lags); and the high-variance table."""
    s2 = ewvar(r)
    y = (r - rf).shift(-1)
    df = pd.DataFrame({"y": y, "I": (S >= TH).astype(float), "S": S, "s2": s2}).loc[a:b].dropna()
    b1, se1 = T.ols_nw(df.y.values, df.I.values, 10)
    b2, se2 = T.ols_nw(df.y.values, df[["I", "s2"]].values, 10)
    top = df[df.s2 >= df.s2.quantile(0.9)]
    tab = {}
    for lab, m in (("S >= 1%", top.S >= TH), ("0 < S < 1%", (top.S > 0) & (top.S < TH)), ("S <= 0", top.S <= 0)):
        v = top.y[m]
        tab[lab] = {"mean_next_excess_bp": float(v.mean() * 1e4), "t": float(v.mean() / (v.std() / np.sqrt(len(v)))),
                    "days": int(len(v))}
    return {"indicator_alone_bp": float(b1[1] * 1e4), "indicator_alone_t": float(b1[1] / se1[1]),
            "indicator_with_var_bp": float(b2[1] * 1e4), "indicator_with_var_t": float(b2[1] / se2[1]),
            "var_coef": float(b2[2]), "var_t": float(b2[2] / se2[2]), "days": int(len(df)),
            "top_decile_variance_table": tab}


def main():
    d = pd.read_parquet("data/r5/daily.parquet")
    rf, last = bill_rate(d)
    ov = d.loc[last - pd.Timedelta(days=40):last, ["rf", "dtb3"]].dropna()
    unit = {"rf_last_day": str(last.date()), "rf_on_last_day": float(d.rf.loc[last]),
            "dtb3_on_last_day_pct": float(d.dtb3.loc[:last].ffill().iloc[-1]),
            "dtb3_over_100_over_252": float(d.dtb3.loc[:last].ffill().iloc[-1] / 100 / 252),
            "mean_ratio_rf_to_dtb3_conv_last_40d": float((ov.rf / (ov.dtb3 / 100 / 252)).mean())}
    print("bill rate unit check:", unit)
    out = {"bill_rate_unit_check": unit}

    # 1. alpha with idle cash at the bill rate
    dd = d.loc[:A.DEV1]
    r = dd.mkt
    S = A.signal(r)
    idx = dd.loc[A.DEV0:A.DEV1].index
    pos = A.rule(S, TH).loc[idx]
    df = T.run(pos, r.loc[idx], costs=T.research_cost(idx), rf=rf.loc[idx], idle=rf.loc[idx])
    st = T.stats(df, bench=r.loc[idx])
    out["L0_dev_alpha"] = {"alpha_ann_pct": st["alpha_ann"] * 100, "alpha_t": st["alpha_t"], "beta": st["beta"],
                           "share_invested": st["share_invested"]}
    tidx = d.loc[A.TEST0:A.TEST1].index
    d2 = d.copy()
    d2["rf"] = rf
    dfs = A.a2(d2, TH, "L15", idle=rf.loc[tidx])
    bk = A.book(list(dfs.values()))
    bench = (d.spy_tr.loc[tidx].fillna(0) + d.qqq_tr.loc[tidx].fillna(0)) / 2
    stb = T.stats(bk, bench=bench)
    out["L15_test_alpha"] = {"alpha_ann_pct": stb["alpha_ann"] * 100, "alpha_t": stb["alpha_t"], "beta": stb["beta"],
                             "share_invested": stb["share_invested"]}
    print(out["L0_dev_alpha"], out["L15_test_alpha"])

    # 2-3. fall or risk?
    out["dev_market_L0"] = regs(r, S, rf, A.DEV0, A.DEV1)
    for s in ("spy", "qqq"):
        tr, r15 = A.etf_returns(d, s)
        Ss = A.signal(tr, r15)
        out[f"test_{s}_L15"] = regs(tr, Ss, rf, A.TEST0, A.TEST1)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "r5a_closing.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
