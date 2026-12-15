"""Build one market-on-close (MOC) order for IEF from kit/calendar.csv and a sleeve size.

Default: PRINT the order and exit. Nothing is sent.

    .venv-arm\\Scripts\\python experiments/r6a_month_end/kit/moc_order.py --date 2026-12-23 --price 92.06
    .venv-arm\\Scripts\\python experiments/r6a_month_end/kit/moc_order.py --date 2026-12-31 --shares 27

``--send-paper`` connects to 127.0.0.1 on port 7497 (TWS paper) or 4002 (IB Gateway paper) only, refuses unless every
managed account id starts with "DU" (IBKR's paper prefix, see RUNBOOK.md for what is and is not verified), places the
one order and appends its id to kit/orders_sent.log. There is NO live mode: no option, no environment variable, no
other host or port. Written against ib_async (installs in .venv-arm). Nobody has run --send-paper.
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SYMBOL, EXCHANGE, CURRENCY = "IEF", "SMART", "USD"
PAPER_PORTS = (7497, 4002)          # TWS paper, IB Gateway paper (IBKR defaults); live ports 7496/4001 are refused
HOST = "127.0.0.1"
PAPER_PREFIX = "DU"


class Refused(Exception):
    pass


def order_for(date: str, sleeve: float = 2500.0, price: float | None = None, shares: int | None = None,
              calendar: Path = HERE / "calendar.csv") -> dict:
    cal = pd.read_csv(calendar)
    if date in set(cal.buy_date):
        side = "BUY"
        if shares is None:
            if not price or price <= 0:
                raise Refused("a BUY needs --price (yesterday's close is fine) or --shares")
            shares = math.floor(sleeve / price)
    elif date in set(cal.sell_date):
        side = "SELL"
        if shares is None:
            raise Refused("a SELL needs --shares: the number of IEF shares bought on the buy date (see fills_log.csv)")
    else:
        raise Refused(f"{date} is not a buy or sell date in {calendar.name}")
    if shares <= 0:
        raise Refused("zero shares")
    return {"symbol": SYMBOL, "exchange": EXCHANGE, "currency": CURRENCY, "action": side, "totalQuantity": int(shares),
            "orderType": "MOC", "tif": "DAY", "date": date}


def check_connection(port: int, host: str = HOST):
    if host != HOST:
        raise Refused(f"host {host} refused: only {HOST}")
    if port not in PAPER_PORTS:
        raise Refused(f"port {port} refused: only the paper ports {PAPER_PORTS}")


def check_accounts(accounts):
    if not accounts:
        raise Refused("no managed accounts reported")
    bad = [a for a in accounts if not str(a).startswith(PAPER_PREFIX)]
    if bad:
        raise Refused(f"refused: account(s) {bad} do not start with {PAPER_PREFIX} (not a paper account)")


def send_paper(o: dict, port: int, ib=None, log: Path = HERE / "orders_sent.log"):
    check_connection(port)
    if o["date"] != dt.date.today().isoformat() and ib is None:
        raise Refused(f"the order is for {o['date']}, today is {dt.date.today()}: a DAY MOC order must go in on its date")
    from ib_async import IB, Order, Stock
    ib = ib or IB()
    ib.connect(HOST, port, clientId=17, readonly=False)
    try:
        check_accounts(ib.managedAccounts())
        contract = Stock(o["symbol"], o["exchange"], o["currency"])
        order = Order(action=o["action"], totalQuantity=o["totalQuantity"], orderType="MOC", tif="DAY")
        trade = ib.placeOrder(contract, order)
        oid = trade.order.orderId
        with open(log, "a") as h:
            h.write(f"{dt.datetime.now().isoformat(timespec='seconds')} port={port} {o} orderId={oid}\n")
        return oid
    finally:
        ib.disconnect()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--date", required=True, help="YYYY-MM-DD, a buy or sell date in calendar.csv")
    p.add_argument("--sleeve", type=float, default=2500.0)
    p.add_argument("--price", type=float, help="recent IEF price, to size a BUY")
    p.add_argument("--shares", type=int, help="share count (required for a SELL)")
    p.add_argument("--send-paper", action="store_true", help="send to a PAPER account (7497/4002 only)")
    p.add_argument("--port", type=int, default=7497)
    a = p.parse_args(argv)
    try:
        o = order_for(a.date, a.sleeve, a.price, a.shares)
        print("ORDER:", " ".join(f"{k}={v}" for k, v in o.items()))
        if a.price and o["action"] == "BUY":
            print(f"  about ${o['totalQuantity'] * a.price:,.2f} at {a.price}")
        if not a.send_paper:
            print("dry run: nothing sent")
            return 0
        print("sent to paper, orderId", send_paper(o, a.port))
        return 0
    except Refused as e:
        print("REFUSED:", e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
