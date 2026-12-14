# R3-C: follow the insiders. Buy after several insiders report buying their own stock, hold for weeks

Slot: dark horse (from the corporate-finance and accounting literature, a
different field and a different clock from everything tested so far). Folder:
`experiments/r3c_insider_clusters/`. Data under `data/r3/insider/`. Cap
**$1.50**. My odds of a pass: about 10%. Independent of Task 0: start at once.

## 1. The idea

Every result so far says the same thing: our edge cannot come from being
quick, and a few basis points do not survive costs. The context file asks for
the opposite kind of trade: a slow signal, a large expected gain per trade, a
handful of trades. This experiment tests the best-documented signal of that
kind that a private person can obtain for free.

Company officers and directors ("insiders") must report trades in their own
company's stock to the US regulator (the SEC) on **Form 4** within two
business days, and the filings are public the moment they are accepted.
Insiders sell for many reasons (taxes, a house, diversification) but buy with
their own money for one. The literature:

* Lakonishok and Lee ("Are insider trades informative?", *Review of Financial
  Studies* 14, 2001; cited from memory, not re-read): insider purchases
  predict returns over the following months, mostly in smaller companies;
  sales do not.
* Cohen, Malloy and Pomorski ("Decoding inside information", *Journal of
  Finance* 67, 2012; NBER working paper 16454): drop the insiders who trade
  in the same calendar month every year ("routine"); the remaining
  "opportunistic" trades carry the information, about **0.8% a month** of
  abnormal return, the routine ones about zero.
* Alldredge and Blank ("Do insiders cluster trades with colleagues? Evidence
  from daily insider trading", *Journal of Financial Research*, 2019; via a
  summary): on 1986 to 2014 data, a purchase made within two days of another
  insider's purchase at the same company is followed by about **2.1%** of
  abnormal return over the next month. A second study the search turned up
  (1986 to 2016, not identified) puts cluster purchases at 3.8% over 21
  trading days against 2% for lone purchases.
* Against: a practitioner data set for 2012 to 2026 says cluster buying beat
  size-matched stocks in only 7 of 14 years, and a 2026 study (seen
  second-hand) argues most of the gain now happens before the filing is
  public. The signal is old, public and sold by several websites.

So the claim to test: **in 2019 to 2026, after the filing is public and after
real spreads, does buying a cluster of insider purchases still earn a few
percent over the following weeks?** If the gross edge is 2% and a round trip
in these stocks costs 0.3% to 0.6%, it passes the cost test with room. If it
has decayed to 0.5% it does not.

**Terms.** *Insider*: an officer or director of the company (we exclude
holders whose only tie is owning 10% of the shares; they are usually funds).
*Open-market purchase*: transaction code P on Form 4 (not option exercises,
grants or gifts). *Cluster*: two or more different insiders of one company
buying within a few days. *Abnormal return*: the stock's return minus a
benchmark's over the same days; the benchmark here is IWM, the ETF of the
Russell 2000 small-company index, because these are mostly small companies.
*Round trip*: buy and later sell.

**Who is on the other side, and why would they lose to us?** Whoever sells
the stock in the weeks after the filing without having read it, or having
read it and not cared. The positions are too small and illiquid for large
funds, which is the usual reason a public signal survives in small stocks.
**Why it may not work:** it is the most famous public signal there is;
insiders buy after crashes, so the "edge" can be a bet on small stocks
bouncing; spreads in small stocks are wide and the gain is spread over weeks
of ordinary volatility (a stock like this moves 3% a day); three positions is
a lumpy portfolio.

## 2. Data

**Insider filings (free, public).** The SEC publishes quarterly "Insider
Transactions Data Sets" (flattened Forms 3, 4 and 5 as tab-separated files in
one zip per quarter; search the SEC site for that title). Take 2018 Q1 to the
latest quarter (2018 is needed for the routine filter). Read the readme in the
zip for the exact column names; the tables needed are the submission table
(accession number, filing date, issuer CIK, issuer name, issuer trading
symbol), the reporting-owner table (owner CIK, relationship flags, title) and
the non-derivative transaction table (transaction date, code, shares, price,
acquired/disposed).

The SEC asks automated clients to identify themselves in the request header.
**Do not put Isaac's name or email into a request without asking him.** Ask
him which contact string to use, or ask him to download the zips by hand
(about 35 files) into `data/r3/insider/sec/`. Log the file names in the
report.

**Prices (Databento, ≤ $1.50).** For each event (section 3):
1. Pre-screen: `XNAS.ITCH` `ohlcv-1d` for the 20 trading days before the
   entry day (price and Nasdaq dollar volume for the liquidity filter).
2. For events that pass the filter: `ohlcv-1d` from the entry day to 61
   trading days later (to detect splits and delistings inside the hold), and
   `bbo-1m` for [15:54, 15:56) ET on the entry day and on the exit days
   (5, 20 and 60 trading days later): the bid and ask we would actually trade
   at.
3. IWM `bbo-1m` [15:54, 15:56) for every trading day 2019 to 2026 (the
   benchmark; SPY from `data/e3/`).

If `bbo-1m` does not go back to 2019 on this feed, report the first date it
exists and start the development events there. Request by the symbol as it
was on that date. If Databento has no data for
the symbol on the entry day, drop the event and count it. One request per day
with all symbols needed that day.

**Sizing rule.** Quote step 1 for all events and step 2 for the development
events before buying. Expected: about $0.60 for development. If development
quotes above **$0.90**, raise the liquidity floor in section 3 from $250k to
$500k of Nasdaq dollar volume, then keep only the first 3,000 events by date.
If that still does not fit, do not buy; report the quote.

## 3. Events

From the non-derivative transactions keep rows with code **P**, acquired,
price and shares present, by a reporting owner flagged officer or director.
Aggregate to one row per (issuer, insider, filing date) with the dollar value
bought; drop rows under **$10,000**.

**Cluster event** for an issuer: the filing that brings the count of
*different* insiders with a qualifying purchase filed within the last 5
trading days (this filing's date included) to at least $k$. The event date
$F$ is that filing's date. After an event, ignore the issuer for 60 trading
days.

**Entry day** = the first trading day *after* $F$. (A filing dated $F$ can be
accepted by the SEC after the market closes on $F$; waiting a day makes the
signal public beyond doubt and removes any speed element.)

**Filters at entry**, all from data before the entry day: Nasdaq-venue
20-day median dollar volume at least **$250,000**; price at least **$5**;
issuer name does not contain "Fund", "Trust", "Income", "Municipal",
"Portfolio", "ETF" (closed-end funds file Form 4 too; list what the filter
removed). Entry quote exists and its spread is at most 5%.

**Routine filter** (Cohen, Malloy, Pomorski): an insider is routine at a
purchase if they also made a qualifying purchase in the same calendar month
in each of the previous two years. A purchase by a routine insider does not
count towards the cluster.

**Development events:** entry days 2019-01-02 to 2023-12-29. **Test events:**
entry days 2024-01-02 to 2026-08-31. The filings may be parsed for all years
at once (event counts are not outcomes); test-period **prices** are requested
only after `PREREG.md`.

## 4. Step C1: descriptive (development events)

1. Counts: purchases, insiders, cluster events per month, before and after
   each filter. Distribution of event size (insiders, dollars), price, dollar
   volume, entry spread in bp. Figure `C1_counts.png`.
2. Event-study figure `C1_event_path.png`: mean cumulative abnormal return
   (against IWM, from daily bars, split-adjusted as in section 5) from 20 days
   before $F$ to 60 days after the entry day, with a band of ±2 standard
   errors clustered by month. Mark $F$ and the entry day. The part before $F$
   shows whether insiders buy after falls; the part between $F$ and the entry
   day close is what we give up by waiting.
3. The same path for two comparison sets: lone purchases (one insider, at
   least $10,000) and clusters of insider *sales* (code S, same definition).
   If clusters of buys do not beat both, the signal is not doing the work.

## 5. Step C2: the tradable rule (development events)

**Trade.** Buy at the **ask** quoted at 15:55 ET on the entry day. Sell at the
**bid** quoted at 15:55 ET on the exit day, $H$ trading days later. So the
spread is paid in full on both sides, with real quotes (Nasdaq's own best
quotes, usually a little wider than the national best: conservative). Report
the same trades at the mid as the optimistic case. Position $1,650 (three
slots on $5,000); commission, clearing and regulatory fees per the README (the
$0.35 minimum is 2 bp a side at this size); also report $1,000 and $2,500.

**Splits and delistings.** In the daily bars for the holding window, a
day-to-day price ratio beyond ±40% that is within 3% of a simple split ratio
(2, 3, 4, 5, 10, 20, 1/2 ... 1/20) is treated as a split and the exit price
adjusted; any other break beyond ±40% is real and stays in. If the stock
stops trading before the exit day, exit at the last available 15:55 bid and
flag it (a takeover is a gain, a bankruptcy a loss; list them). Dividends are
ignored (a small bias against the strategy).

**Grid:** $k \in \{2, 3\}$ insiders x total cluster value at least $100,000 or
$500,000 x routine filter off or on x $H \in \{5, 20, 60\}$ = **24 rules**.

For each rule report: events, events a month; per trade (%) gross abnormal
return at the mid, spread paid (entry and exit separately), fees, **net
abnormal return** with t clustered by entry month, plain net return (no
benchmark), median, share of winning trades, worst trade; by calendar year;
by entry-spread tercile and by dollar-volume tercile; entered one trading day
later (does it matter how fast we are? it should not); with the 1% best
trades removed.

**Retail book** (per rule): $5,000, three slots of $1,650. Events are taken
in date order whenever a slot is free (ties: larger cluster value); a slot is
busy for $H$ days. Report its equity curve against holding IWM, return by
year, worst drawdown, trades a year, and the share of events it had to skip.

**Gate.** At least one rule with: net abnormal return > 0 and month-clustered
t ≥ 2; gross abnormal return at least 3x the measured round-trip cost (spread
plus fees); retail-book plain net return over 2019 to 2023 > 0. Otherwise
**STOP**.

**Freeze** one rule (highest t among those passing; ties: longer $H$, which
means fewer trades). Commit `PREREG.md` (rule, the 24 examined, the event
list for the test period *without prices*, pass rule) before requesting test
prices.

## 6. Test events: pass rule (all required)

1. Net abnormal return per trade > 0 with month-clustered t ≥ 2.5.
2. Gross abnormal return at least 3x the measured round-trip cost.
3. Plain net return per trade > 0, and net abnormal return > 0 in at least
   two of the three test years (2024, 2025, 2026).
4. Still > 0 net abnormal when entered one day later and at a $1,000 position.
5. Retail book: plain net return over the test period > 0 and above IWM's.
6. Comparison: clusters of insider sales, traded the same way, are not also
   significantly positive (t < 2).

**Stop conditions.** Fail 1 or 2: closed in this form. Pass 1 to 4 and 6 but
fail 5: "real on average but too lumpy for three positions"; report and stop.

## 7. How this would run through IBKR

* Orders: one limit order at the ask near 15:55 on the entry day (or a
  market-on-close order; say which you would use and why), one sell at the
  exit. A handful of orders a month. No cancels, no pacing concerns.
* Latency: none. The signal is a day old by design; the "one day later" row
  is the evidence.
* Data: the filings, checked once each evening. **State** how they would be
  read live for free (the SEC's feed of latest Form 4 filings, or the daily
  index) and the delay. One quote per order from IBKR.
* Account: **a cash account is enough** (holds of a week or more, no day
  trades, no shorting, no margin). This is the first design in the project
  that does not depend on the open account-type question. Say how the T+1
  settlement interacts with three slots (it should not bind).
* Capital: three positions of $1,650. Report what share of events three slots
  can take.

## 8. What I want back

`report/REPORT.md` with the C1 figures, plus `C2_rules.png` (24 rules: net
abnormal return with error bars, gross and cost beside it),
`C2_components.png` (frozen rule: gross abnormal, entry spread, exit spread,
fees), `C2_by_year.png`, `C3_test_path.png` (event path on test events),
`C3_retail_equity.png` (retail book against IWM, development and test).
`report/summary.json`: event counts by stage of filtering; the event-path
values at days 5, 20, 60 for the three sets; the 24-rule table; gate; frozen
rule; test items 1 to 6; median entry spread; the IBKR facts from section 7;
which SEC files were used; spend.

What I am looking for, in order: (1) whether the published effect (2% or more
in a month) is still there after the filing date in 2019 to 2023, and how
much of it happens before we could act; (2) the size of the real spread in
these stocks against that gain; (3) whether clusters beat lone purchases and
whether sales clusters are flat (is it information or just "small stocks that
fell"); (4) whether the result is one year (2020) or most years; (5) how
lumpy three positions are.
