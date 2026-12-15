"""Build kit/calendar.csv from data/r6/free/nyse_calendar.csv (NYSE's own holiday page).

Buy = the trading day with 5 trading days left in the month (eom_k = 5): IEF is then held over the last five
trading days. Sell = the last trading day. Early closes (13:00 ET) inside buy..sell are flagged.
    .venv-arm\\Scripts\\python experiments/r6a_month_end/kit/make_calendar.py
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
cal = pd.read_csv("data/r6/free/nyse_calendar.csv", parse_dates=["date"])
hol = set(cal.date[cal.kind == "holiday"])
early = set(cal.date[cal.kind.str.startswith("early")])
days = [d for d in pd.bdate_range("2026-12-01", "2027-12-31") if d not in hol]
s = pd.Series(days, index=pd.DatetimeIndex(days))
rows = []
for m, g in s.groupby(s.index.to_period("M")):
    g = list(g)
    buy, sell = g[-6], g[-1]
    window = [d for d in g if buy <= d <= sell]
    ec = [str(d.date()) for d in window if d in early]
    rows.append({"month": str(m), "buy_date": str(buy.date()), "buy_weekday": buy.day_name(),
                 "sell_date": str(sell.date()), "sell_weekday": sell.day_name(),
                 "trading_days_held": 5, "early_close_in_window": ";".join(ec) if ec else "",
                 "enter_moc_before_et": "13:00 local cutoff applies: enter by 12:40 ET" if (buy in early) else "15:40"})
out = pd.DataFrame(rows)
out.to_csv(HERE / "calendar.csv", index=False)
print(out.to_string(index=False))
