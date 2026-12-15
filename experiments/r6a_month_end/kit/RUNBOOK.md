# R5-B run kit: one page

**The rule (frozen, do not change it).** Buy IEF (iShares 7-10 Year Treasury Bond ETF) at the official close of
the `buy_date` in [`calendar.csv`](calendar.csv); sell all of it at the official close of the `sell_date` (the
month's last trading day). Five trading days held, 24 orders a year. Sleeve: $2,500. **Start on the paper account.**

## 1. What a market-on-close (MOC) order is
An order to buy or sell at whatever the official closing price turns out to be. It waits in the exchange's
closing auction (for IEF, Nasdaq's "closing cross" at 16:00 New York time) and fills at that one price, the same
price our backtest used. You do not choose a price, and you cannot cancel it near the close.

## 2. How to enter it
**Trader Workstation (TWS), desktop.** Type `IEF` in the order entry line and pick the ETF listed on Nasdaq,
traded via SMART. Then: Action `BUY` (or `SELL` on the sell date); Quantity = whole shares that fit in $2,500
(`floor(2500 / yesterday's close)`, about 27 at $92); Order Type **`MOC`**; Time in Force **`DAY`**; Transmit.
**IBKR mobile app.** Trade, then Buy/Sell; order type "Market on Close" (or "MOC"); quantity as above; DAY.
*The mobile app's exact labels were not checked (no login was made); TWS's MOC/DAY fields are IBKR's standard ones.*
**Or print it:** `.venv-arm\Scripts\python experiments\r6a_month_end\kit\moc_order.py --date 2026-12-23 --price 92.06`
prints the exact order (it sends nothing unless you add `--send-paper`, and it can only reach a paper account).

## 3. When to enter it (cutoffs, quoted per source because they disagree)
Enter it **any time after the open and before 15:40 New York time (12:40 Vancouver) on the calendar date**;
the morning is best. Sources:
| Source | What it says | Status |
|---|---|---|
| IBKR FAQ "Why could I not cancel or modify my MOC or LOC order?" (interactivebrokers.com/support/faq/content/49256514) | MOC is passed to NYSE at 15:45 ET, to Nasdaq at 15:50 ET; no change or cancel after | quoted from search snippet; page returned 403 to our fetcher |
| IBKR MOC order page (interactivebrokers.co.uk/en/trading/orders/moc.php) | submit at least 15 minutes before the close; NYSE rules bar cancel/reduce after 15:50 ET | snippet only, not opened |
| IBKR Campus lesson | Nasdaq stops accepting MOC at 15:55 ET, NYSE at 15:50 ET | snippet only |
| Nasdaq filings (SR-NASDAQ-2018-068; Federal Register 2018-10-25) | Closing Cross cutoff moved to 15:55 ET in October 2018 | snippet only; Nasdaq's quick guide PDF now "page not available" |
The earliest of these (15:45) minus a margin gives 15:40. On **early-close days** (13:00 close) everything moves
three hours earlier; in 2026-27 no buy or sell date is an early close (24 Dec 2026 and 26 Nov 2027 fall inside windows).

## 4. The next morning
In TWS: Trades / Account window. Check (a) filled quantity, (b) fill price equals the official close (Nasdaq's
closing price for IEF on nasdaq.com or the iShares page), (c) commission. Write one row in
[`fills_log.csv`](fills_log.csv): date, side, shares, fill price, official close, commission, note.
If an order did not fill: note it, do not "catch up" with a market order.

## 5. Cash account and unsettled money
US trades settle T+1. IBKR (FAQ 29079698, "Why am I unable to use my cash after selling my stock in a Cash
account?", and the Free Riding FAQ 1163245617, quoted via search snippets) says cash-account buying power is
**settled** cash; buying with unsettled proceeds and selling before they settle is free riding, checked at end of
day, penalty 90 days of "Cash Up Front". **This rule never bites R5-B**: each sale is on the last trading day and
the next buy is about three weeks later. It would bite the variant that parks idle days in a bill ETF (selling
the bill ETF and buying IEF the same day) – hence one cash day before each purchase. *Not opened directly (403);
the paper account will show the real behaviour.*

## 6. Facts, each marked
| Fact | Status |
|---|---|
| Tiered commission: $0.0035/share, **$0.35 minimum** per order (IBC commissions page; PROJECT_CONTEXT §4) | verified 2026-12-14 (PROJECT_CONTEXT) |
| A resident of Canada can buy US-listed ETFs (IEF, SGOV) at IB Canada: PRIIPs/KID limits apply to EEA/UK retail only (IBKR PRIIPs FAQ 1136192471); IBC ETF page lists global ETF access | likely; **not verified** per ticker – check contract details in TWS |
| Withholding: non-US persons 30%, reduced by treaty (IBKR FAQ 52477332), Canada about 15%. **Isaac is a US citizen: he files a W-9, so no US withholding applies to him**; IEF's monthly distributions are US-taxable interest-type income | rate for Canadians not verified on an IBKR page; W-9 rule in PROJECT_CONTEXT §3.1 |
| IEF is a series of iShares Trust, a registered 1940-Act investment company: tax form 1099-DIV, no K-1 | general knowledge; **not verified** on a prospectus page |
| IEF ex-dates in December (iShares page): about the 1st and a special one around the 15th-19th (2025: Dec 1 and Dec 19). The December window starts about the 23rd, so the window **never holds IEF over an ex-date**, December included | verified from the iShares distribution table, 2018-2026 |
| Paper ports: TWS 7497 (IBKR TWS API initial setup page, opened), IB Gateway 4002 (IBKR Campus, snippet) | 7497 verified, 4002 snippet |
| Paper account ids begin with "DU" | **not verified** (IBKR pages returned 403); the order script refuses any other id, so if paper ids differ it refuses safely |
