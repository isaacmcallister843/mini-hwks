"""Task 0 checks T1-T7, figures and summary. Computes no rule's return on any test period.

    .venv-arm\\Scripts\\python experiments/r5_task0_daily/checks.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "r4b_volatility_carry"))
from common import timing as T  # noqa: E402
from common.style import BLUE, ORANGE, INK2, GREEN, plt, save  # noqa: E402
from build_daily import daily_bars, DB, EARLY, nasdaq_close, minute_1550  # noqa: E402

REP = HERE / "report"
FIG = REP / "figs"


def main():
    d = pd.read_parquet("data/r5/daily.parquet")
    out = {}
    # T1 coverage
    a = d.loc["1990-01-02":]
    etf = d.loc["2018-05-01":]
    gaps = {c: [str(x.date()) for x in etf.index[etf[c].isna()]] for c in
            ("spy_c", "qqq_c", "iwm_c", "ief_c", "tlt_c", "bil_c")}
    gaps["sgov_c (from inception 2020-06-01)"] = [str(x.date()) for x in etf.loc["2020-06-02":].index[etf.loc["2020-06-02":].sgov_c.isna()]]
    mkt_last = d.mkt.last_valid_index()
    out["T1"] = {"tsy10_missing_1990_on": int(a.tsy10.isna().sum()), "mkt_last": str(mkt_last.date()),
                 "mkt_missing_to_last": int(d.loc[:mkt_last, "mkt"].isna().sum()),
                 "ndx_first": str(d.ndx.first_valid_index().date()), "etf_close_gaps": gaps,
                 "bond_holiday_days_1990_on": int(a.yield_day_is_bond_holiday.sum())}
    out["T1"]["pass"] = out["T1"]["tsy10_missing_1990_on"] == 0 and out["T1"]["mkt_missing_to_last"] == 0
    # T2 close source
    xn = daily_bars(DB / "xnas_ohlcv1d_2018-05-01_2026-11-28.csv.zst")
    es = pd.concat([daily_bars(DB / "eqsum_ohlcv1d_2024-07-02_2026-11-28.csv.zst"),
                    daily_bars(Path("data/r4/svxy/eqsum_ohlcv1d_2024-07-02_2026-11-28.csv.zst"))[["SPY"]]], axis=1)
    nc = nasdaq_close()
    spy1 = minute_1550(Path("data/e3/spy_ohlcv1m.csv.gz"), ts_is_str=True)
    alt = {"SPY": ("last 1-minute bar before 16:00", spy1.close_1m), "QQQ": ("Nasdaq closing cross", nc.QQQ),
           "IEF": ("Nasdaq closing cross", nc.IEF), "TLT": ("Nasdaq closing cross", nc.TLT)}

    def gap(a, o):
        j = pd.concat([a, o], axis=1, keys=["x", "o"]).dropna()
        j = j[j.index.dayofweek < 5]
        g = (np.log(j.x / j.o).abs() * 1e4)
        return {"days": int(len(j)), "median_abs_gap_bp": float(g.median()), "p90_abs_gap_bp": float(g.quantile(.9)),
                "max_abs_gap_bp": float(g.max())}
    t2 = {}
    for s in ("SPY", "QQQ", "IWM", "IEF", "TLT", "SGOV", "BIL"):
        t2[s] = {"xnas_daily_close": gap(xn[s], es[s])}
        if s in alt:
            t2[s]["used_before_2024_07: " + alt[s][0]] = gap(alt[s][1], es[s])
    out["T2"] = t2
    # T3 15:50 bar
    t3 = {}
    for s, frm in (("spy", "2019-01-02"), ("qqq", "2019-01-02"), ("ief", "2023-03-01")):
        x = d.loc[frm:"2026-11-25"]
        have = x[f"{s}_1550"].notna()
        exact = have & ~x[f"{s}_1550_flag"].fillna(True).astype(bool)
        g = (np.log(x[f"{s}_c"] / x[f"{s}_1550"]).abs() * 1e4)
        t3[s.upper()] = {"days": int(len(x)), "share_with_any_bar": float(have.mean()),
                         "share_with_bar_at_1549": float(exact.mean()),
                         "missing_days": [str(i.date()) for i in x.index[~have]][:20],
                         "median_abs_1550_to_close_bp": float(g.median())}
    out["T3"] = t3
    # T4/T5 bridges, May-December 2018
    b = d.loc["2018-05-02":"2018-12-31"]
    t4 = {}
    for e, z in (("ief_tr", "tsy10"), ("tlt_tr", "tsy20")):
        j = b[[e, z]].dropna()
        bb, _ = T.ols_nw(j[e].values, j[z].values)
        t4[f"{e}~{z}"] = {"days": int(len(j)), "corr": float(j.corr().iloc[0, 1]), "slope": float(bb[1])}
    out["T4"] = t4
    out["T4"]["pass"] = all(v["corr"] >= 0.9 for v in t4.values())
    j = b[["spy_tr", "mkt"]].dropna()
    out["T5"] = {"days": int(len(j)), "corr": float(j.corr().iloc[0, 1]), "pass": bool(j.corr().iloc[0, 1] >= 0.98)}
    # T6 harness
    import analysis as r4b   # R4-B's loader (hourly SPY closes, flat 1.4% dividend, DTB3 bill)
    px, _ = r4b.load()
    dev = px.loc[:r4b.DEV_END]
    df = T.run(pd.Series(1.0, index=dev.index), dev.rQ, rf=dev.rf).iloc[1:]
    sh = T.stats(df)["sharpe"]
    ref = json.load(open(HERE.parent / "r4b_volatility_carry/report/summary.json"))["B1"]["L1"]["SPY"]["sharpe"]
    # R4-B's SPY row starts on its first row; ours drops the first day (position decided there)
    df_all = T.run(pd.Series(1.0, index=dev.index), dev.rQ, rf=dev.rf)
    df_all.loc[df_all.index[0], ["w", "gross", "R"]] = [1.0, dev.rQ.iloc[0], dev.rQ.iloc[0]]
    sh_all = T.stats(df_all)["sharpe"]
    zero = T.run(pd.Series(0.0, index=dev.index), dev.rQ, costs=T.research_cost(dev.index))
    out["T6"] = {"bh_equals_instrument": bool(np.allclose(df.R.values, dev.rQ.values[1:])),
                 "zero_is_zero": bool((zero.R == 0).all()), "r4b_spy_sharpe": ref, "ours": float(sh_all),
                 "ours_without_first_day": float(sh), "pass": bool(abs(sh_all - ref) <= 0.02)}
    out["T7"] = {"fetched": False, "note": "stooq.com answered with a JavaScript browser check instead of a CSV; "
                                          "skipped as the spec says (no Stooq bridge in development)"}
    out["early_close_days"] = [x for x in EARLY if x <= "2026-11-25"]
    out["rows"] = int(len(d))
    out["first"], out["last"] = str(d.index[0].date()), str(d.index[-1].date())
    out["qqq_exflag_days_2018_on"] = int(d.qqq_exflag.sum())
    # figures
    FIG.mkdir(parents=True, exist_ok=True)
    cols = ["mkt", "rf", "ndx", "tsy5", "tsy10", "tsy20", "vix", "spy_c", "qqq_c", "iwm_c", "ief_c", "tlt_c", "sgov_c",
            "bil_c", "spy_tr", "qqq_tr", "ief_tr", "tlt_tr", "spy_1550", "qqq_1550", "ief_1550"]
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, c in enumerate(cols):
        s = d[c].dropna()
        ax.plot([s.index[0], s.index[-1]], [i, i], color=BLUE if i < 7 else ORANGE, lw=6, solid_capstyle="butt")
        ax.text(s.index[-1], i, f"  {s.index[0].year}-{s.index[-1].date()}", va="center", fontsize=7, color=INK2)
    ax.set_yticks(range(len(cols)), cols)
    ax.invert_yaxis()
    ax.set_title("Coverage of data/r5/daily.parquet (blue: free official files; orange: Databento)")
    save(fig, FIG, "T_coverage")
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (e, z, lab) in zip(axs, (("ief_tr", "tsy10", "IEF vs 10-yr zero"), ("tlt_tr", "tsy20", "TLT vs 20-yr zero"),
                                     ("spy_tr", "mkt", "SPY vs French market"))):
        j = b[[e, z]].dropna() * 100
        ax.scatter(j[z], j[e], s=8, color=BLUE, alpha=.7)
        bb, _ = T.ols_nw(j[e].values, j[z].values)
        xs = np.linspace(j[z].min(), j[z].max(), 10)
        ax.plot(xs, bb[0] + bb[1] * xs, color=ORANGE, lw=1.5)
        ax.set_title(f"{lab}\ncorr {j.corr().iloc[0, 1]:.3f}, slope {bb[1]:.2f}")
        ax.set_xlabel(f"{z} daily return, %")
        ax.set_ylabel(f"{e} daily return, %")
    fig.suptitle("Bridges, May to December 2018 (the only overlap allowed before the test periods)")
    save(fig, FIG, "T_bridges")
    (REP / "summary.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k not in ("early_close_days",)}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
