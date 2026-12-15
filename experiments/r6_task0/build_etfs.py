"""Task 0 (round 6), part 3: closing prices and total returns of ten US bond ETFs, and the NYSE calendar for the kit.

    .venv-arm\\Scripts\\python experiments/r6_task0/build_etfs.py

Closes: Nasdaq closing cross (XNAS.ITCH statistics, stat_type 11), checked against EQUS.SUMMARY official closes from
2024-07-02. Distributions: iShares product pages (SHY, IEI, MBB, EMB) with round 5's parser. The Vanguard fund page
(VGIT, tried once) has no distribution table in its source, so the six Vanguard funds are price only
(has_dist_table False); R6-A drops their December windows and windows with a first-day overnight fall larger than the
fund's typical monthly distribution.
Output: data/r6/bond_etfs.parquet (date, symbol, close, tr, has_dist_table), data/r6/free/nyse_calendar.csv,
results/etf_checks.json.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
F = Path("data/r6/free")
DB = Path("data/r6/db")
NY = "America/New_York"
ISH = {"SHY": "shy_page.html", "IEI": "iei_page.html", "MBB": "mbb_page.html", "EMB": "emb_page.html"}


def ishares(fn, sym):
    s = html.unescape((F / fn).read_text(encoding="utf8"))
    cols = {}
    for m in re.finditer(r'"(\w+)":\{"name":"\w+","fullName":"performance\.distributions\.table\.(\w+)"', s):
        j = s.find('formattedValue":[', m.start())
        k = s.find("]", j)
        cols[m.group(1)] = re.findall(r'"([^"]*)"', s[j + 16:k])
    return pd.DataFrame({"ex_date": pd.to_datetime(cols["exDate"], format="%b %d, %Y"),
                         "amount": pd.to_numeric(cols["totalDistribution"]), "symbol": sym})


def closes():
    s = pd.read_csv(DB / "xnas_statistics_bondetfs_2018-05-01_2026-11-28.csv.zst",
                    usecols=["ts_event", "ts_recv", "symbol", "stat_type", "price"])
    s = s[s.stat_type == 11]
    s["date"] = pd.to_datetime(s.ts_event, unit="ns", utc=True).dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    s = s.sort_values("ts_recv").drop_duplicates(["date", "symbol"], keep="last")
    return s.pivot(index="date", columns="symbol", values="price")


def official():
    e = pd.read_csv(DB / "eqsum_ohlcv1d_bondetfs_2024-07-02_2026-11-28.csv.zst")
    e["date"] = pd.to_datetime(e.ts_event, unit="ns", utc=True).dt.tz_localize(None).dt.normalize()
    return e.pivot_table(index="date", columns="symbol", values="close", aggfunc="last")


# NYSE "Holidays & Trading Hours" (https://www.nyse.com/trade/hours-calendars, fetched 2026-12-15T03:18:51Z):
NYSE = [
    ("2026-01-01", "holiday", "New Year's Day"), ("2026-01-19", "holiday", "Martin Luther King, Jr. Day"),
    ("2026-02-16", "holiday", "Washington's Birthday"), ("2026-04-03", "holiday", "Good Friday"),
    ("2026-05-25", "holiday", "Memorial Day"), ("2026-06-19", "holiday", "Juneteenth"),
    ("2026-07-03", "holiday", "Independence Day observed"), ("2026-09-07", "holiday", "Labor Day"),
    ("2026-11-26", "holiday", "Thanksgiving Day"), ("2026-11-27", "early_close_13:00", "day after Thanksgiving"),
    ("2026-12-24", "early_close_13:00", "Christmas Eve"), ("2026-12-25", "holiday", "Christmas Day"),
    ("2027-01-01", "holiday", "New Year's Day"), ("2027-01-18", "holiday", "Martin Luther King, Jr. Day"),
    ("2027-02-15", "holiday", "Washington's Birthday"), ("2027-03-26", "holiday", "Good Friday"),
    ("2027-05-31", "holiday", "Memorial Day"), ("2027-06-18", "holiday", "Juneteenth observed"),
    ("2027-07-05", "holiday", "Independence Day observed"), ("2027-09-06", "holiday", "Labor Day"),
    ("2027-11-25", "holiday", "Thanksgiving Day"), ("2027-11-26", "early_close_13:00", "day after Thanksgiving"),
    ("2027-12-24", "holiday", "Christmas Day observed"),
]


def main():
    c, o = closes(), official()
    chk = {}
    for s in c.columns:
        j = c[s].dropna().index.intersection(o[s].dropna().index)
        diff = (c.loc[j, s] - o.loc[j, s]).abs()
        chk[s] = {"cross_days": int(c[s].notna().sum()), "overlap_days": int(len(j)),
                  "share_equal_to_cent": float((diff < 0.005).mean()), "max_abs_diff": float(diff.max())}
    dist = pd.concat([ishares(fn, s) for s, fn in ISH.items()])
    dist = dist[dist.ex_date >= "2018-01-01"]
    dist.to_csv(F / "bond_etf_distributions.csv", index=False)
    rows = []
    for s in c.columns:
        px = c[s].dropna()
        if s in ISH:
            d = dist[dist.symbol == s].groupby("ex_date").amount.sum()
            div = d.reindex(px.index).fillna(0.0)
            missing = d.index[(d.index > px.index[0]) & (d.index <= px.index[-1]) & ~d.index.isin(px.index)]
            chk[s]["dist_rows"] = int(len(d.loc[px.index[0]:]))
            chk[s]["dist_exdates_not_trading_days"] = [str(x.date()) for x in missing]
            tr = (px + div) / px.shift(1) - 1
        else:
            tr = px / px.shift(1) - 1
        rows.append(pd.DataFrame({"date": px.index, "symbol": s, "close": px.values, "tr": tr.values,
                                  "has_dist_table": s in ISH}))
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet("data/r6/bond_etfs.parquet")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "etf_checks.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps(chk, indent=1))
    cal = pd.DataFrame(NYSE, columns=["date", "kind", "name"])
    cal["source"] = "https://www.nyse.com/trade/hours-calendars"
    cal.to_csv(F / "nyse_calendar.csv", index=False)
    print(cal)


if __name__ == "__main__":
    main()
