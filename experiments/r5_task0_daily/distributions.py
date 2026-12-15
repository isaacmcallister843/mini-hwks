"""Parse ETF distribution tables saved from issuer pages into data/r5/free/distributions.csv.

SPY and BIL: State Street's 'spdr-etf-historical-distributions.xlsx'. IEF and TLT: the distribution table embedded in
the iShares product pages (saved as ief_page.html, tlt_page.html). QQQ: Invesco's table could not be fetched without
a script-driven page, so QQQ uses the README's ex-date flag fallback (see build_daily.py).
"""
import html
import re
from pathlib import Path

import pandas as pd

F = Path("data/r5/free")


def ishares(fn, sym):
    s = html.unescape((F / fn).read_text(encoding="utf8"))
    cols = {}
    for m in re.finditer(r'"(\w+)":\{"name":"\w+","fullName":"performance\.distributions\.table\.(\w+)"', s):
        j = s.find('formattedValue":[', m.start())
        k = s.find("]", j)
        cols[m.group(1)] = re.findall(r'"([^"]*)"', s[j + 16:k])
    d = pd.DataFrame({"ex_date": pd.to_datetime(cols["exDate"], format="%b %d, %Y"),
                      "amount": pd.to_numeric(cols["totalDistribution"])})
    d["symbol"], d["source"] = sym, "iShares product page"
    return d


def spdr():
    x = pd.read_excel(F / "spdr_hist_dist.xlsx", header=0)
    x.columns = [str(c).strip() for c in x.columns]
    out = []
    for sym in ("SPY", "BIL"):
        v = x[x.TICKER == sym].copy()
        amt = v[["DIVIDEND ($)", "SHORT TERM CAPITAL GAIN ($)", "LONG TERM CAPITAL GAIN ($)"]].apply(
            pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
        out.append(pd.DataFrame({"ex_date": pd.to_datetime(v["EX-DATE"], format="%m/%d/%Y"), "amount": amt,
                                 "symbol": sym, "source": "State Street historical distributions xlsx"}))
    return pd.concat(out)


if __name__ == "__main__":
    d = pd.concat([spdr(), ishares("ief_page.html", "IEF"), ishares("tlt_page.html", "TLT")])
    d = d[(d.ex_date >= "2018-01-01")].sort_values(["symbol", "ex_date"])
    d.to_csv(F / "distributions.csv", index=False)
    print(d.groupby("symbol").agg(n=("amount", "size"), first=("ex_date", "min"), last=("ex_date", "max"),
                                  total=("amount", "sum")))
    print(d[d.symbol.isin(["IEF", "TLT"]) & (d.ex_date.dt.month == 12)].to_string())
