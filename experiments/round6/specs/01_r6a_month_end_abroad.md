# R6-A: the month-end bid. Is it real outside the US, why does it exist, and how to run it

Slot: improvement on the best surviving path (R5-B). Folder:
`experiments/r6a_month_end/`. Data cap **$0.50** (Task 0 buys the data). My
odds that the foreign replication (A1) passes: about 35%.

**The frozen rule is not touched.** R5-B is: IEF, buy at the official close
of the day with 5 trading days left in the month, sell at the last close.
Nothing in this spec selects a better window, fund or filter. A1 is a
pre-registered replication on data nobody here has seen. A2 and A3 are
descriptive tables for the final report. Stage K is a deliverable.

## 1. Why these stages

R5-B passed one test (t 2.39, 94 months) after a strong development record
(t 4.9, 1990 to 2018). The honest worries are three (design log, "What
R5-B's pass shows"): it is one sample of one country's yield curve; nobody
can say why it exists, and an effect without a reason is one that can stop
without warning; and the test years looked different from the paper (spread
over five days, quarter-ends negative).

**Terms.** *Zero-coupon yield curve*: a central bank's daily estimate of the
yield on government bonds of each maturity with a single payment; from two
days' curves the return of a 10-year bond follows (Task 0). *Index
extension*: bond indexes add the month's new issues on the last business
day, so funds that track them must buy longer bonds at that close; it
happens in every country's index on the same day. *Refunding month*:
February, May, August and November, when the US Treasury sells new 10- and
30-year bonds mid-month, so the index lengthens most at those month-ends
(from memory; A2 tests it instead of assuming it). *Inside minus outside*:
the mean daily return on window days minus the mean on the same month's
other days; it cancels a bond market that simply rose or fell.

## 2. Stage K: the kit (do this first; no gate)

In `experiments/r6a_month_end/kit/`:

1. **`calendar.csv`**: for December 2026 and each month of 2027: the buy
   date (the trading day with 5 trading days left in the month), the sell
   date (the last trading day), and a flag for early closes inside the
   window. Built from Task 0's NYSE calendar. By my count the first row is
   **buy at the close of Wednesday 2026-12-23, sell at the close of
   Thursday 2026-12-31** (24 December is an early close, 25 December a
   holiday). Check it.
2. **`RUNBOOK.md`**, one page, written for someone who has not placed a
   market-on-close order before: what the order is, the exact fields in
   Trader Workstation and in the IBKR mobile app (order type MOC, quantity
   = whole shares that fit in the sleeve, time in force DAY), when to enter
   it (any time after the open and before 15:40 New York time on the date
   in the calendar; say what the exchange cutoffs are and cite IBKR's and
   Nasdaq's own pages; round 5 found sources in conflict, so quote each),
   what to check the next morning, and what to write in the log. Say what
   happens in a cash account when the sale's proceeds have not settled
   (cite IBKR's page on cash-account settlement; if you cannot find a clear
   statement, say that it is not verified and that the paper account will
   show it).
3. **`moc_order.py`**: builds one MOC order for IEF from the calendar and a
   sleeve size. Default: **print** the order and exit. With
   `--send-paper`: connect to `127.0.0.1` on port 7497 or 4002 only (TWS
   and IB Gateway paper ports; verify in IBKR's API documentation and
   cite), refuse unless every managed account id starts with `DU` (IBKR's
   paper prefix; verify and cite), place the one order, write the order id
   to a log. There is **no live mode in the code**: no option, no
   environment variable, no other port. Use `ib_async` if it installs in
   `.venv-arm`, else write against the official `ibapi`; if neither
   installs on Windows ARM, deliver the dry-run path and say so.
   **You do not run `--send-paper`, you do not start TWS, and you place no
   order.** Test with a mocked client: the refusal on a non-`DU` account,
   the refusal on any other port, the order fields.
4. **`fills_log.csv`**: a template (date, side, shares, fill price, official
   close, commission, note) with one made-up example row marked as an
   example.
5. Facts to look up on IBKR's and iShares' own pages and cite in the
   runbook, each marked verified or not: minimum commission on the tiered
   plan; whether a resident of Canada can buy IEF and SGOV at IBKR Canada
   (US-listed ETFs); US withholding tax on IEF's distributions for a
   Canadian resident (the window never holds IEF over an ex-date except
   possibly in December; list the December ex-dates); IEF is a 1940-Act
   fund (no K-1).

## 3. Stage A1: replication in four other countries (pre-registered)

Commit `PREREG.md` with the text below **before** computing any month-end
statistic on `data/r6/intl_daily.parquet`. If Task 0 could not fetch a
country, name it in the PREREG and go on with the rest (at least two).

> **R6-A pre-registration.** Markets: the UK, Germany, Canada and Japan
> (those fetched). Variable: the daily return `ret10` of a 10-year
> government bond computed from the official curve (Task 0). Window: the
> last **5** observations of each calendar month in that market's own
> file, as frozen in R5-B. Months: January 1990 (or the series' first full
> month) to November 2026.
>
> For market $c$ and month $m$: $D_{c,m}$ = mean of `ret10` on the 5 window
> days minus the mean on the month's other days. Pooled: $P_m$ = the
> equal-weighted mean of $D_{c,m}$ over the markets available that month.
>
> US-adjusted version: regress each market's `ret10` on the US `tsy10`
> return of the same date and of the previous US trading day (full sample,
> with intercept); recompute $D$ and $P$ on the residuals, $P^{res}_m$.
>
> **Pass ("the month-end bid replicates outside the US"), all required:**
> 1. Mean of $P_m$ > 0 with t ≥ 2.0 (Newey-West, 3 lags, months as the unit).
> 2. Mean of $D_{c,m}$ > 0 in every market but at most one.
> 3. Mean of $P_m$ > 0 over January 2019 to November 2026.
> 4. Mean of $P^{res}_m$ > 0 with t ≥ 1.65.
>
> One configuration. Also reported without a gate: the same with a 3-day
> window; each market by decade; the day-by-day profile.
>
> A fail does not un-pass R5-B. It means the final report will say "seen
> in US data only".

Why item 4: government bonds move together, so a US month-end move drags
other markets with it and items 1 to 3 could pass as an echo. The residual
asks whether each market has its own month-end demand, which is what an
index-extension story predicts and a US-only accident does not.

## 4. Stage A2: why it exists (US data, descriptive, no gates)

`tsy5`, `tsy10`, `tsy20` and IEF from `data/r5/daily.parquet`. Three
periods side by side in every table: 1990 to 2004, 2005 to 2018, and 2019
to 2026 marked "test years, already read in R5-B".

a. **Profile.** Mean daily excess return by trading day from 8 before the
   month's last day to 5 after, with standard-error bars.
b. **Kind of month.** Window mean (5 days) and last-day mean for refunding
   months (Feb, May, Aug, Nov), quarter-ends (Mar, Jun, Sep, Dec) and the
   other four, with t.
c. **Maturity.** Window return, and the change in yield in bp over the
   window, at 5, 10 and 20 years.
d. **Does demand from rebalancers matter?** Regress the window's excess
   return on (i) the month-to-date return of stocks (`mkt`, or SPY after
   2026-10) minus `tsy10` through the day before the window; (ii) the
   month-to-date `tsy10` return through that day; (iii) `vix` on that day.
   One regression with all three, White standard errors, per period.
   A positive coefficient on (i) says funds that must sell stocks and buy
   bonds at month-end are part of the story (R5-C reproduced that signal
   for stocks).
e. **The shift test, repaired.** Mean excess return of the 5-day window
   ending $s$ trading days before the month's last day, for $s$ = 5 to 14
   (no overlap with this month's window, and none with the previous month's
   even in a 19-day month), and the rank of the real window among the
   eleven. Then the mean return on
   each of the first three trading days of the **next** month (round 5's
   "19 days earlier" window pointed there).

No rule is built from any of this.

## 5. Stage A3: breadth across US bond ETFs (descriptive, no gate)

`data/r6/bond_etfs.parquet` plus IEF and TLT, January 2019 to October
2026, the frozen 5-day window. Per fund: mean window excess return, inside
minus outside in bp a day with t, and the slope of its daily return on
`tsy10` (a duration proxy). For the four credit and mortgage funds (VCIT,
VCLT, MBB, EMB) also the same statistics on the residual after removing
their slope on IEF. BNDX (foreign government bonds, currency-hedged) is the
tradable cousin of A1. One figure: window mean against the duration proxy,
one dot per fund.

These funds move together and their months are the months R5-B already
read, so this is a picture, not new evidence. What it can show: whether the
bump scales with duration (a yield effect), and whether credit adds to it.

## 6. Stage A4: the account, in dollars

A $5,000 account, January 2019 to October 2026, retail costs, per calendar
year and in total:

1. everything in a bill ETF (the floor);
2. a $2,500 R5-B sleeve whose idle days sit in cash at zero, the other
   $2,500 in bills;
3. the same with the sleeve's idle days in the bill ETF, leaving one
   trading day in cash before each purchase so that no order relies on
   unsettled proceeds (4 orders a month);
4. $2,500 in IEF held all the time, $2,500 in bills (same instruments, no
   timing).

Bill ETF: BIL before June 2020, SGOV after (`bil_tr`; SGOV's total return
needs its distributions, so use BIL throughout if that is simpler and say
so). Report dollars, the worst month, and the number of orders a year.

## 7. Stop conditions

* A1: none beyond the pass rule. If fewer than two countries could be
  fetched, A1 is "not run" and the report says so.
* Any stage: if a computation would need a choice this spec does not make,
  take the simplest reading, write it down, and do not try a second one.

## 8. What I want back

`report/REPORT.md` (about 150 lines) and `report/summary.json`:

* Bottom line: A1 pass or fail with its four numbers; one sentence each for
  A2's five tables; the account table.
* `figs/A1_markets.png`: mean $D_{c}$ with standard-error bars for each
  market and the pooled series, raw and US-adjusted, with the US (`tsy10`,
  same statistic) beside them for scale.
* `figs/A1_profile.png`: the day-by-day profile, one panel per market.
* `figs/A1_decades.png`: pooled $P$ by decade.
* `figs/A2_profile.png` (three periods), `figs/A2_months.png` (kind of
  month), `figs/A2_shift.png`.
* `figs/A3_duration.png`.
* `figs/A4_account.png`: the four account lines, in dollars.
* The kit's four files, the list of facts verified and not verified, and
  the mocked tests passing.
* A **scorecard** table for R5-B that I can quote in the final report:
  development t, test t, second ETF, foreign replication raw, foreign
  replication US-adjusted, quarter-end split, scales with duration (yes or
  no), dollars a year per $2,500.
* The six context tests, spend, the PREREG commit hash.

What I am looking for, in order: (1) A1 item 4, the only piece of evidence
in this round that is independent of what R5-B already used; (2) whether
the US profile has drifted earlier or spilled into the next month between
the three periods; (3) whether refunding months carry it and quarter-ends
do not, in development as well as in the test years; (4) the coefficient on
stocks-minus-bonds; (5) how much of the sleeve's $71 a year survives when
the account is looked at whole.
