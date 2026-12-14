"""Build the auction panel (one row per name-day) from the converted downloads.

    .venv-x64\\Scripts\\python experiments/common/dbn_to_csv.py "data/r3/panel/dev/**/*.dbn.zst"
    .venv-arm\\Scripts\\python experiments/r3_task0_panel/build_panel.py --half dev

Writes data/r3/panel/panel_{half}.parquet. Columns are described in panel_schema.md.
O and C come from the source chosen in P0 (S1 = EQUS.SUMMARY ohlcv-1d open/close).
bbo-1m convention (checked on R2-C and pilot files): a record's ts_recv is the minute boundary and the
record holds the best bid/ask in force at that instant (its ts_event is the last update before it), so
"the quote at 09:27:00" is the record with ts_recv == 09:27:00.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from get_data import HALVES, calendar  # noqa: E402

D = Path("data/r3/panel")
NY = "America/New_York"


def ns(date, hms):
    return pd.Timestamp(f"{date} {hms}", tz=NY).value


def spy_points():
    b = pd.read_csv("data/e3/spy_ohlcv1m.csv.gz")
    ts = pd.to_datetime(b.ts_event, utc=True).dt.tz_convert(NY)
    b["date"] = ts.dt.strftime("%Y-%m-%d")
    b["hm"] = ts.dt.strftime("%H:%M")
    g = b.set_index(["date", "hm"])
    # "SPY at hh:mm" = close of the bar ending at hh:mm = close of the bar starting a minute earlier
    out = pd.DataFrame({
        "spy0925": g.xs("09:24", level="hm").close, "spy0927": g.xs("09:26", level="hm").close,
        "spy0930": g.xs("09:30", level="hm").open, "spy1550": g.xs("15:49", level="hm").close,
        "spy1600": g.xs("15:59", level="hm").close})
    out.index.name = "date"
    return out


def daily(half):
    f = sorted(glob.glob(str(D / half / "s1_*.csv.zst")))
    o = pd.concat([pd.read_csv(p) for p in f])
    o["date"] = pd.to_datetime(o.ts_event, utc=True).dt.strftime("%Y-%m-%d")
    o = o.drop_duplicates(["symbol", "date"])[["date", "symbol", "open", "close", "volume"]]
    o = o.rename(columns={"open": "O_s1_open", "close": "C"})
    # official open from S4 (XNAS.ITCH statistics, stat_type 1 = Nasdaq opening cross price), chosen in P0;
    # S4's closing price (stat_type 11) is kept as C_s4 to cross-check S1's close
    f4 = sorted(glob.glob(str(D / half / "s4_*.csv.zst")))
    s = pd.concat([pd.read_csv(p, usecols=["ts_event", "ts_recv", "symbol", "stat_type", "price"]) for p in f4])
    s = s[s.stat_type.isin([1, 11])]
    s["date"] = pd.to_datetime(s.ts_event, utc=True).dt.tz_convert(NY).dt.strftime("%Y-%m-%d")
    s = s.sort_values("ts_recv").drop_duplicates(["date", "symbol", "stat_type"], keep="last")
    p = s.pivot_table(index=["date", "symbol"], columns="stat_type", values="price", aggfunc="last")
    p = p.rename(columns={1: "O", 11: "C_s4"}).reset_index()
    return o.merge(p, on=["date", "symbol"], how="left")


def quotes(half, part, times):
    rows = []
    for p in sorted(glob.glob(str(D / half / part / "*.csv.zst"))):
        d = Path(p).name[:10]
        b = pd.read_csv(p, usecols=["ts_recv", "symbol", "bid_px_00", "ask_px_00", "price"])
        for tag, hms in times.items():
            # a bbo-1m record is only emitted for a minute with book activity; the quote in force at hms is
            # the latest record at or before hms within the requested window
            x = b[b.ts_recv <= ns(d, hms)].sort_values("ts_recv").drop_duplicates("symbol", keep="last")
            rows.append(pd.DataFrame({"date": d, "symbol": x.symbol, f"bid{tag}": x.bid_px_00.values,
                                      f"ask{tag}": x.ask_px_00.values, f"last{tag}": x.price.values}))
    out = pd.concat(rows)
    return out.groupby(["date", "symbol"]).first().reset_index()


def pm_volume(half):
    rows = []
    for p in sorted(glob.glob(str(D / half / "pm_1h" / "*.csv.zst"))):
        d = Path(p).name[:10]
        b = pd.read_csv(p, usecols=["ts_event", "symbol", "volume"])
        b = b[b.ts_event == ns(d, "08:00:00")]
        rows.append(pd.DataFrame({"date": d, "symbol": b.symbol, "pm_vol": b.volume.values}))
    return pd.concat(rows) if rows else None


def mid_of(x, tag):
    bid, ask, last = x[f"bid{tag}"], x[f"ask{tag}"], x[f"last{tag}"]
    good = (bid > 0) & (ask > bid)
    mid = ((bid + ask) / 2).where(good)
    spr = ((ask - bid) / mid * 1e4).where(good)
    wide = spr > 100
    use_last = (wide | ~good) & (last > 0)
    out = mid.where(~wide)
    out = out.where(~use_last, last)
    return out, spr, use_last


def build(half):
    a, b = HALVES[half]
    days, short = calendar()
    u = pd.read_csv(HERE / "universe.csv")
    o = daily(half)
    o = o[o.symbol.isin(u.symbol)].sort_values(["symbol", "date"])
    o = o[o.date.isin(days)]
    # previous trading day's close (calendar from SPY, so a missing row leaves a gap -> NaN)
    dix = {d: i for i, d in enumerate(days)}
    o["di"] = o.date.map(dix)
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
    o["half_day"] = o.date.isin(short)
    o = o[(o.date >= a) & (o.date <= b) & ~o.half_day].drop(columns=["rN_ok", "rD_ok", "di"])
    q = quotes(half, "bbo_open", {"0925": "09:25:00", "0927": "09:27:00"}) if (D / half / "bbo_open").exists() else None
    q2 = quotes(half, "bbo_close", {"1550": "15:50:00"})
    x = o.copy()
    if q is not None:
        x = x.merge(q, on=["date", "symbol"], how="left")
    else:       # round 4 blocks: 09:25/09:27 quotes not bought; columns kept, all NaN
        for tag in ("0925", "0927"):
            for c in ("bid", "ask", "last"):
                x[f"{c}{tag}"] = np.nan
    x = x.merge(q2, on=["date", "symbol"], how="left")
    pm = pm_volume(half) if (D / half / "pm_1h").exists() else None
    if pm is not None:
        x = x.merge(pm, on=["date", "symbol"], how="left")
        x["pm_vol"] = x.pm_vol.fillna(0)      # no 08:00-09:00 bar = no pre-market trades in that hour
    else:
        x["pm_vol"] = np.nan
    for tag in ("0925", "0927", "1550"):
        if f"bid{tag}" in x:
            x[f"mid{tag}"], x[f"spread{tag}_bp"], x[f"midlast{tag}"] = mid_of(x, tag)
    # universe means over valid names, excess returns
    v = x[~x.brk]
    m = v.groupby("date")[["rN", "rD"]].mean().rename(columns={"rN": "mN", "rD": "mD"})
    x = x.merge(m, on="date", how="left")
    x["eN"], x["eD"] = x.rN - x.mN, x.rD - x.mD
    s = spy_points()
    s["spy1600_prev"] = s.spy1600.shift(1)
    s["spyN"] = np.log(s.spy0930 / s.spy1600_prev)
    s["spyD"] = np.log(s.spy1600 / s.spy0930)
    x = x.merge(s, left_on="date", right_index=True, how="left")
    x = x.merge(u[["symbol", "rank"]], on="symbol")
    x = x.sort_values(["date", "symbol"]).reset_index(drop=True)
    x.to_parquet(D / f"panel_{half}.parquet", index=False)
    print(f"panel_{half}: {len(x)} rows, {x.date.nunique()} days, {x.symbol.nunique()} names; half days skipped: "
          f"{[d for d in short if a <= d <= b]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", default="dev")
    build(ap.parse_args().half)
