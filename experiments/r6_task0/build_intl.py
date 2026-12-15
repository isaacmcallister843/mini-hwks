"""Task 0 (round 6), part 2: daily 10-year government bond returns for the UK, Germany and Japan from official curves
(Canada skipped: blocked, see data/r6/free/fetched_utc.txt). No month-end statistic is computed here.

    .venv-arm\\Scripts\\python experiments/r6_task0/build_intl.py

Output: data/r6/intl_daily.parquet (date, country, y10, y1, ret10, eom_k) and checks I1 to I3 in results/intl_checks.json.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.style import BLUE, ORANGE, GREEN, RED, INK2, plt, save  # noqa: E402

F = Path("data/r6/free")
OUT = Path("data/r6/intl_daily.parquet")
RES = HERE / "results"
FIG = HERE / "report" / "figs"
END = "2026-11-30"


# ----------------------------------------------------------------------------- readers
def boe_sheet(f, which):
    wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
    name = [s for s in wb.sheetnames if s.endswith(which)][0]
    rows = list(wb[name].iter_rows(min_row=4, values_only=True))
    mats = [m for m in rows[0][1:] if m is not None]
    data = [r for r in rows[2:] if r and r[0] is not None and hasattr(r[0], "year")]
    df = pd.DataFrame([r[1:len(mats) + 1] for r in data], index=pd.to_datetime([r[0] for r in data]),
                      columns=[float(m) for m in mats])
    return df.apply(pd.to_numeric, errors="coerce")


def uk():
    """BoE nominal government liability curve, spot rates (percent, continuously compounded; checked below)."""
    files = sorted(glob.glob(str(F / "boe" / "GLC Nominal daily data_*.xlsx"))) + \
        [str(F / "boe" / "GLC Nominal daily data current month.xlsx")]
    spot, fwd = [], []
    for f in files:
        s = boe_sheet(f, "spot curve")
        spot.append(s[[1.0, 9.0, 9.5, 10.0]])
        if "2016" in f:
            fwd.append(boe_sheet(f, "fwd curve")[[9.5, 10.0]])
    spot = pd.concat(spot)
    spot = spot[~spot.index.duplicated(keep="last")].dropna(subset=[9.5, 10.0]).sort_index()
    return spot / 100, pd.concat(fwd) / 100


def compounding_check(spot, fwd):
    """Continuous compounding implies 10 s(10) - 9.5 s(9.5) = integral of the instantaneous forward over [9.5, 10],
    which the trapezoid 0.25 (f(9.5) + f(10)) approximates. Annual compounding implies the same with ln(1 + s)."""
    j = spot.index.intersection(fwd.index)
    s, f = spot.loc[j], fwd.loc[j]
    rhs = 0.25 * (f[9.5] + f[10.0])
    cont = 10 * s[10.0] - 9.5 * s[9.5]
    ann = 10 * np.log1p(s[10.0]) - 9.5 * np.log1p(s[9.5])
    return {"days": int(len(j)), "mean_abs_err_continuous_bp": float((cont - rhs).abs().mean() * 1e4),
            "mean_abs_err_annual_bp": float((ann - np.log1p(rhs)).abs().mean() * 1e4)}


def bbk(m):
    x = pd.read_csv(F / f"bbk_zero_{m}y.csv", skiprows=9, header=None, names=["date", "v", "flag"])
    x = x[x.date.str.match(r"\d{4}-\d\d-\d\d")]
    v = pd.to_numeric(x.v, errors="coerce")
    return pd.Series(v.values, index=pd.to_datetime(x.date)).dropna() / 100


def germany():
    """Bundesbank Svensson zero rates (percent, annual compounding per the spec; converted to continuous)."""
    d = pd.DataFrame({1.0: bbk("01"), 9.0: bbk("09"), 10.0: bbk("10")}).dropna()
    return np.log1p(d)


def japan():
    """MoF constant-maturity par yields (percent, semi-annual compounding: MoF Q&A page)."""
    frames = []
    for fn, skip in (("mof_jgbcme_all.csv", 1), ("mof_jgbcme_recent.csv", 1)):
        x = pd.read_csv(F / fn, skiprows=skip, na_values=["-"], encoding="latin1")
        x = x[x.Date.astype(str).str.match(r"\d{4}/\d+/\d+")]
        x.index = pd.to_datetime(x.Date, format="%Y/%m/%d")
        frames.append(x[["1Y", "9Y", "10Y"]].apply(pd.to_numeric, errors="coerce"))
    d = pd.concat(frames)
    d = d[~d.index.duplicated(keep="last")].sort_index().dropna(subset=["10Y"])
    d.columns = [1.0, 9.0, 10.0]
    return d / 100


# ----------------------------------------------------------------------------- returns
def zero_ret(y):
    """Continuously compounded zeros (decimal). r_t = exp{-(10 - D) y~_t + 10 y_{t-1}(10)} - 1, y~ interpolated
    between the 9 (or 9.5) and 10 year points."""
    lo = 9.5 if 9.5 in y.columns else 9.0
    D = y.index.to_series().diff().dt.days.values / 365.0
    m = 10 - D
    yt = y[lo].values + (m - lo) / (10 - lo) * (y[10.0].values - y[lo].values)
    prev = np.r_[np.nan, y[10.0].values[:-1]]
    return pd.Series(np.exp(-(10 - D) * yt + 10 * prev) - 1, index=y.index)


def par_ret(y):
    """Par yields, semi-annual: r_t = -D_{t-1} (y_t - y_{t-1}) + y_{t-1} Delta, D = (1 - (1 + y/2)^-20) / y."""
    y10 = y[10.0].values
    prev = np.r_[np.nan, y10[:-1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        Dur = np.where(np.abs(prev) < 1e-6, 10.0, (1 - (1 + prev / 2) ** -20) / prev)
    dlt = y.index.to_series().diff().dt.days.values / 365.0
    return pd.Series(-Dur * (y10 - prev) + prev * dlt, index=y.index)


def eom_k(idx):
    s = pd.Series(np.arange(len(idx)), index=idx)
    per = idx.to_period("M")
    last = s.groupby(per).transform("max")
    return (last - s).values


def main():
    RES.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    ukc, ukf = uk()
    comp = compounding_check(ukc, ukf)
    print("UK compounding check:", comp)
    de, jp = germany(), japan()
    parts = []
    for c, y, fn in (("UK", ukc, zero_ret), ("DE", de, zero_ret), ("JP", jp, par_ret)):
        y = y.loc[:END]
        r = fn(y)
        df = pd.DataFrame({"date": y.index, "country": c, "y10": y[10.0].values, "y1": y[1.0].values,
                           "ret10": r.values})
        df = df[df.date >= "1989-12-01"].iloc[1:]
        df["eom_k"] = eom_k(pd.DatetimeIndex(df.date))
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(OUT)
    print(out.groupby("country").agg(first=("date", "min"), last=("date", "max"), n=("date", "size")))

    # ---------------------------------------------------------------- checks
    chk = {"compounding_uk": comp}
    out["year"] = out.date.dt.year
    cov = out.groupby(["country", "year"]).size().unstack(0)
    full = cov.loc[1990:2025]
    chk["I1_days_per_year"] = {c: {"min": int(full[c].min()), "max": int(full[c].max()),
                                   "years_outside_240_262": [int(y) for y in full.index[(full[c] < 240) | (full[c] > 262)]]}
                               for c in full.columns}
    out["decade"] = (out.year // 10) * 10
    sd = out.groupby(["country", "decade"]).ret10.std().unstack(0) * np.sqrt(252) * 100
    chk["I2_ann_sd_pct"] = {c: {int(k): round(float(v), 2) for k, v in sd[c].dropna().items()} for c in sd.columns}
    us = pd.read_parquet("data/r5/daily.parquet").tsy10.dropna()
    usw = us.resample("W-FRI").sum()
    corr = {}
    for c, g in out.groupby("country"):
        w = g.set_index("date").ret10.resample("W-FRI").sum()
        j = w.index.intersection(usw.index)
        corr[c] = round(float(np.corrcoef(w.loc[j], usw.loc[j])[0, 1]), 3)
    chk["I2_weekly_corr_with_us_tsy10"] = corr
    big = {}
    for c, g in out.groupby("country"):
        top = g.reindex(g.ret10.abs().sort_values(ascending=False).index).head(10)
        big[c] = [(str(d.date()), round(float(v) * 100, 2)) for d, v in zip(top.date, top.ret10)]
    chk["I3_largest_abs_ret_pct"] = big
    chk["I3_above_5pct"] = {c: int((g.ret10.abs() > 0.05).sum()) for c, g in out.groupby("country")}
    chk["coverage"] = {c: {"first": str(g.date.min().date()), "last": str(g.date.max().date()), "days": int(len(g))}
                       for c, g in out.groupby("country")}
    (RES / "intl_checks.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps({k: v for k, v in chk.items() if k != "I3_largest_abs_ret_pct"}, indent=1))

    # ---------------------------------------------------------------- figure
    fig, ax = plt.subplots(figsize=(9, 4.6))
    cols = {"UK": BLUE, "DE": ORANGE, "JP": GREEN}
    names = {"UK": "UK gilt (BoE zero curve)", "DE": "German Bund (Bundesbank Svensson)", "JP": "Japan JGB (MoF par yields)"}
    for c, g in out.groupby("country"):
        s = g.set_index("date").ret10.loc["1990":]
        ax.plot(s.index, np.log((1 + s).cumprod()), color=cols[c], lw=1.3, label=names[c])
    u = us.loc["1990":]
    ax.plot(u.index, np.log((1 + u).cumprod()), color=INK2, lw=1.3, ls="--", label="US Treasury (Fed zero curve, tsy10)")
    ax.set_ylabel("log growth of 1 (10-year zero, no bills subtracted)")
    ax.set_title("Daily 10-year government bond returns built from official curves, 1990 to 2026")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, FIG, "T_intl")


if __name__ == "__main__":
    main()
