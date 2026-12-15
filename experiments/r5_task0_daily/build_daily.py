"""Task 0: build data/r5/daily.parquet from the free official files and the Databento bars.

    .venv-arm\\Scripts\\python experiments/r5_task0_daily/build_daily.py

One row per NYSE trading day from 1961-06-14 to 2026-11-25. The calendar is the French daily file's dates (CRSP
trading days) to its last day, then the days with an XNAS.ITCH daily bar for SPY. Writes data/r5/daily.parquet and
data/r5/daily_sources.json (a source note per column).
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

F, DB = Path("data/r5/free"), Path("data/r5/db")
OUT = Path("data/r5")
START, END = "1961-06-14", "2026-11-25"
NY = "America/New_York"
# 13:00 early closes 2018-2026 (NYSE/Nasdaq holiday calendars; the same list R4-B used)
EARLY = ["2018-07-03", "2018-11-23", "2018-12-24", "2019-07-03", "2019-11-29", "2019-12-24", "2020-11-27",
         "2020-12-24", "2021-11-26", "2022-11-25", "2023-07-03", "2023-11-24", "2024-07-03", "2024-11-29",
         "2024-12-24", "2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27"]


def french():
    raw = zipfile.ZipFile(F / "ff3_daily.zip").read("F-F_Research_Data_Factors_daily.csv").decode("latin1")
    rows = [ln for ln in raw.splitlines() if ln[:8].strip().isdigit() and len(ln.split(",")) == 5]
    d = pd.read_csv(io.StringIO("\n".join(rows)), header=None, names=["date", "mktrf", "smb", "hml", "rf"])
    d.index = pd.to_datetime(d.date.astype(str), format="%Y%m%d")
    return pd.DataFrame({"mkt": (d.mktrf + d.rf) / 100, "rf": d.rf / 100})


def gsw():
    g = pd.read_csv(F / "feds200628.csv", skiprows=9, na_values=["NA", "-999.99"])
    g.index = pd.to_datetime(g.Date)
    cols = {f"y{m:02d}": f"SVENY{m:02d}" for m in (20, 19, 10, 9, 5, 4)}
    return pd.DataFrame({k: g[v] / 100 for k, v in cols.items()}).dropna(how="all")


def fred(sid):
    x = pd.read_csv(F / f"{sid}.csv")
    x.columns = ["date", sid]
    return pd.to_numeric(x.set_index(pd.to_datetime(x.date))[sid], errors="coerce")


def zero_ret(cal, yN, yNm1, N):
    """Return of an N-year zero from the previous trading day: exp{-(N-D) y~_t + N y_{t-1}} - 1."""
    D = cal.to_series().diff().dt.days.values / 365.0
    yt = yN.values - D * (yN.values - yNm1.values)
    prev = np.r_[np.nan, yN.values[:-1]]
    return pd.Series(np.exp(-(N - D) * yt + N * prev) - 1, index=cal)


def daily_bars(path):
    b = pd.read_csv(path)
    b["date"] = pd.to_datetime(b.ts_event, unit="ns", utc=True).dt.tz_localize(None).dt.normalize()
    return b.pivot_table(index="date", columns="symbol", values="close", aggfunc="last")


def minute_1550(path, ts_is_str=False):
    """15:50 price (close of the bar starting 15:49; 12:49 on early closes) and the last regular-session price
    (close of the last bar starting before 16:00 / 13:00)."""
    b = pd.read_csv(path, usecols=["ts_event", "close"])
    ts = pd.to_datetime(b.ts_event, utc=True) if ts_is_str else pd.to_datetime(b.ts_event, unit="ns", utc=True)
    ts = ts.dt.tz_convert(NY)
    b["date"] = ts.dt.tz_localize(None).dt.normalize()
    b["mins"] = ts.dt.hour * 60 + ts.dt.minute
    b = b[b.mins >= 9 * 60 + 30].sort_values(["date", "mins"])
    early = b.date.isin(pd.to_datetime(EARLY)).values
    a = b[b.mins.values <= np.where(early, 12 * 60 + 49, 15 * 60 + 49)]
    last = a.groupby("date").agg(px=("close", "last"), mins=("mins", "last"))
    want = pd.Series(np.where(last.index.isin(pd.to_datetime(EARLY)), 12 * 60 + 49, 15 * 60 + 49), index=last.index)
    last["flag"] = last.mins != want
    c = b[b.mins.values < np.where(early, 13 * 60, 16 * 60)]
    last["close_1m"] = c.groupby("date").close.last()
    return last


def nasdaq_close():
    """Nasdaq closing cross price (XNAS.ITCH statistics, stat_type 11) for QQQ, IEF, TLT."""
    s = pd.read_csv(DB / "xnas_statistics_QQQ_IEF_TLT_2018-05-01_2026-11-28.csv.zst",
                    usecols=["ts_event", "ts_recv", "symbol", "stat_type", "price"])
    s = s[s.stat_type == 11]
    s["date"] = pd.to_datetime(s.ts_event, unit="ns", utc=True).dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    s = s.sort_values("ts_recv").drop_duplicates(["date", "symbol"], keep="last")
    return s.pivot(index="date", columns="symbol", values="price")


def hourly_close_spy():
    """SPY session close from R4-B's hourly bars (last bar of the session), for May to December 2018."""
    b = pd.read_csv(next(Path("data/r4/svxy").glob("SPY_ohlcv1h_*.csv.zst")))
    ts = pd.to_datetime(b.ts_event, unit="ns", utc=True).dt.tz_convert(NY)
    b["date"], b["h"] = ts.dt.tz_localize(None).dt.normalize(), ts.dt.hour
    b = b[(b.h >= 9) & (b.h <= np.where(b.date.isin(pd.to_datetime(EARLY)), 12, 15))]
    return b.sort_values("ts_event").groupby("date").close.last()


def total_return(close, dist, sym):
    d = dist[dist.symbol == sym].groupby("ex_date").amount.sum()
    d.index = pd.to_datetime(d.index)
    div = d.reindex(close.index).fillna(0.0)
    missing = d.index[(d.index >= close.index[1]) & (d.index <= close.index[-1]) & ~d.index.isin(close.index)]
    return (close + div) / close.shift(1) - 1, div, list(map(str, missing.date))


def third_fridays(years):
    out = []
    for y in years:
        for m in (3, 6, 9, 12):
            d = pd.Timestamp(y, m, 15)
            out.append(d + pd.Timedelta(days=(4 - d.weekday()) % 7))
    return out


def main():
    ff, g = french(), gsw()
    xn = daily_bars(DB / "xnas_ohlcv1d_2018-05-01_2026-11-28.csv.zst")
    es = pd.concat([daily_bars(DB / "eqsum_ohlcv1d_2024-07-02_2026-11-28.csv.zst"),
                    daily_bars(Path("data/r4/svxy/eqsum_ohlcv1d_2024-07-02_2026-11-28.csv.zst"))[["SPY"]]], axis=1)
    cal = ff.index[(ff.index >= START)]
    cal = cal.union(es.index[(es.index > ff.index[-1]) & es.SPY.notna()])     # official closes: no weekends
    cal_ext = cal                                  # includes 2026-11-27 so November's eom_k is right
    cal = cal[cal <= END]
    T = pd.DataFrame(index=cal)
    T.index.name = "date"
    T["mkt"], T["rf"] = ff.mkt.reindex(cal), ff.rf.reindex(cal)
    ndx = fred("NASDAQ100").dropna()
    T["ndx"] = ndx.reindex(cal).pct_change(fill_method=None)
    # yields on NYSE days; bond-market holidays carry the previous day's curve (return = carry only)
    gy = g.reindex(cal.union(g.index)).ffill().reindex(cal)
    for k in gy.columns:
        T[k] = gy[k]
    T["tsy10"] = zero_ret(cal, gy.y10, gy.y09, 10)
    T["tsy20"] = zero_ret(cal, gy.y20, gy.y19, 20)
    T["tsy5"] = zero_ret(cal, gy.y05, gy.y04, 5)
    T["yield_day_is_bond_holiday"] = ~cal.isin(g.index)
    # ETF closes: official (EQUS.SUMMARY) where it exists; before July 2024 the Nasdaq closing cross for the
    # Nasdaq-listed QQQ, IEF, TLT; for SPY the last regular-session 1-minute bar (2019 on) or hourly bar (2018);
    # IWM, SGOV, BIL the XNAS.ITCH daily close (includes after-hours prints; IWM is not used by any experiment)
    spy1 = minute_1550(Path("data/e3/spy_ohlcv1m.csv.gz"), ts_is_str=True)
    qqq1 = minute_1550(DB / "QQQ_ohlcv1m_2019-01-02_2026-11-28.csv.zst")
    ief1 = minute_1550(DB / "IEF_ohlcv1m_2023-03-01_2026-11-28.csv.zst")
    nc = nasdaq_close()
    pre = {"SPY": spy1.close_1m.combine_first(hourly_close_spy()), "QQQ": nc.QQQ, "IEF": nc.IEF, "TLT": nc.TLT}
    for s in ("SPY", "QQQ", "IWM", "IEF", "TLT", "SGOV", "BIL"):
        c = (pre[s] if s in pre else xn[s]).reindex(cal)
        if s in es:
            off = es[s].reindex(cal)
            c = off.where(off.notna(), c)
        T[f"{s.lower()}_c"] = c
    dist = pd.read_csv(F / "distributions.csv", parse_dates=["ex_date"])
    notes_missing = {}
    for s in ("SPY", "IEF", "TLT", "BIL"):
        c = T[f"{s.lower()}_c"].dropna()
        tr, div, miss = total_return(c, dist, s)
        T[f"{s.lower()}_tr"], T[f"{s.lower()}_div"] = tr.reindex(cal), div.reindex(cal)
        T[f"{s.lower()}_exflag"] = False
        notes_missing[s] = miss
    c = T.qqq_c.dropna()
    T["qqq_tr"] = (c / c.shift(1) - 1).reindex(cal)
    fl = pd.Series(False, index=cal)
    tds = cal.to_series().reset_index(drop=True)
    for f3 in third_fridays(range(2018, 2027)):
        i = tds.searchsorted(f3)
        for j in range(i - 1, i + 3):          # the day before the third Friday to two trading days after it
            if 0 <= j < len(tds):
                fl[tds[j]] = True
    T["qqq_exflag"] = fl & T.qqq_c.notna()
    # 15:50 prices
    for s, m in (("spy", spy1), ("qqq", qqq1), ("ief", ief1)):
        T[f"{s}_1550"] = m.px.reindex(cal)
        T[f"{s}_1550_flag"] = m.flag.reindex(cal)
    T["vix"] = fred("VIXCLS").reindex(cal)
    T["dtb3"] = fred("DTB3").reindex(cal)
    # trading days left in the month after this one, from the table's own calendar (extended to 2026-11-27)
    ce = cal_ext.to_series()
    per = ce.dt.to_period("M")
    left = per.groupby(per).transform("size") - per.groupby(per).cumcount() - 1
    T["eom_k"] = left.reindex(cal).astype(int)
    T["early_close"] = cal.isin(pd.to_datetime(EARLY))
    T.to_parquet(OUT / "daily.parquet")
    sources = {
        "mkt": "Kenneth French data library, F-F_Research_Data_Factors_daily (Mkt-RF + RF), CRSP value-weighted",
        "rf": "same file, RF (daily one-month bill return)",
        "ndx": "FRED NASDAQ100 index level, price return only (no dividends)",
        "y20..y04": "Federal Reserve feds200628.csv, SVENY (zero-coupon, continuously compounded), decimals; "
                    "bond-market holidays forward-filled",
        "tsy10/tsy20/tsy5": "synthetic zero-coupon returns from the GSW yields (Task 0 formula)",
        "*_c": "EQUS.SUMMARY official close from 2024-07-02; before that QQQ/IEF/TLT Nasdaq closing cross "
               "(XNAS.ITCH statistics stat_type 11), SPY last regular-session 1-minute bar (2019 on) or hourly bar "
               "(2018), IWM/SGOV/BIL XNAS.ITCH ohlcv-1d close (after-hours prints included)",
        "spy_tr/ief_tr/tlt_tr/bil_tr": "price return plus issuer distribution on its ex-date (State Street xlsx; "
                                       "iShares product pages)",
        "qqq_tr": "price return only; qqq_exflag marks the day before each third Friday of Mar/Jun/Sep/Dec to two "
                  "trading days after (Invesco's table could not be fetched)",
        "*_1550": "close of the XNAS.ITCH 1-minute bar starting 15:49 ET (12:49 on early closes); missing -> last "
                  "earlier bar, flagged",
        "vix": "FRED VIXCLS", "dtb3": "FRED DTB3",
        "eom_k": "trading days left in the month after this one (table calendar, extended to 2026-11-27)",
        "distribution_ex_dates_not_on_calendar": notes_missing,
    }
    (OUT / "daily_sources.json").write_text(json.dumps(sources, indent=1))
    print(T.shape, T.index[0].date(), T.index[-1].date())
    print(T.loc["2018-05-01":].describe().T[["count", "mean", "min", "max"]].to_string())


if __name__ == "__main__":
    main()
