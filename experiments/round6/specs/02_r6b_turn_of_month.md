# R6-B: the turn of the month. Hold SPY over the last trading day of the month and the first three of the next

Slot: my choice. Folder: `experiments/r6b_turn_of_month/`. Data cap
**$0.10** (everything is on disk). My odds: about 90% that the old result
reproduces, about 35% that it clears the development gate, about 10% that
it passes the test.

## 1. The idea

R5-B uses its money five days a month. A second rule that uses a second
sleeve on other days, with the same two-orders-a-month mechanics, would
double what the account can do without adding a signal, a data feed or a
decision. The oldest candidate is the turn of the month in stocks: for most
of a century the US stock market earned its whole return in four days, the
last trading day of a month and the first three of the next.

I chose it over anything newer for three reasons. The rule was fixed in
1988, so there is nothing for me to tune. Free daily data runs from 1926,
and the 13 years after the second major paper are a ready-made check that
costs no test data. And it is the cleanest possible use of the corrected
yardstick: a rule that holds the market 19% of the time should have a beta
near 0.19, and alpha says whether those four days pay more than their share.

**Terms.** *Turn-of-the-month (TOM) days*: the last trading day of a month
and the first three trading days of the next. *Window return*: the
compounded return over those four days. *Alpha*: the intercept when the
rule's daily return over the bill rate (idle cash earning the bill rate) is
regressed on the market's; what the rule earns beyond holding the same
average market exposure all year. *Inside minus outside*: mean return on
TOM days minus mean on all other days.

**Evidence.**
* Lakonishok and Smidt, "Are seasonal anomalies real? A ninety-year
  perspective" (*Review of Financial Studies* 1, 1988; from memory, not
  re-read): on the Dow Jones index, 1897 to 1986, the four days around the
  turn of the month returned about 0.47% against 0.06% for an average four
  days.
* McConnell and Xu, "Equity returns at the turn of the month" (*Financial
  Analysts Journal* 64, 2008; abstract read): CRSP value-weighted US market,
  1926 to 2005, mean daily return 0.15% on the four TOM days and about zero
  on the other days; present in 31 of 35 countries; not explained by fund
  flows or by quarter- and year-ends.
* Etula, Rinne, Suominen and Vaittinen, "Dash for cash: monthly market
  impact of institutional liquidity needs" (*Review of Financial Studies*
  33, 2020; cited from memory): ties the pattern to month-end payments,
  with selling a few days before the turn and a rebound into it.
* Against: later samples are mixed. A search turned up an unreviewed thesis
  that finds the effect weaker in every recent subsample and a 1900-to-2018
  study of the Dow that says calendar effects have faded since the 1980s.
  That is why gate B1 looks at 2006 to 2018 before any test row is read.

**Size, if it still holds.** A four-day window that returns 0.6% against an
ordinary 0.16% leaves about 45 bp a month: about **$135 a year** on a
$2,500 sleeve. With a four-day standard deviation near 2%, 94 test windows
give an expected t of about 2.1 at full size and about 1.1 at half size. A
fail is therefore weak evidence that the effect is gone; the report must
say so.

**Who is on the other side.** Unknown, and McConnell and Xu say so. The
candidates are salary and pension contributions invested at the start of
the month, and funds raising cash for month-end payments just before it.

**Why it may not work.** It has been public for 38 years. It holds stocks
four days a month with no protection (list the worst windows in dollars).
And R5-A already showed that a pattern can be real and still be nothing
more than pay for risk.

## 2. Definitions (no free choices)

`tom[t]` = 1 if trading day $t$ is the last of its month or one of the
first three of its month. Position: `pos[t] = tom[t+1]`, so the sleeve buys
at the close of the second-to-last trading day of the month and sells at
the close of the third trading day of the next: one round trip a month,
four daily returns. Calendar from the data's own dates.

## 3. Data

* Development: French `Mkt-RF` + `RF` and `RF`, daily, 1926-07-01 to
  2018-12-31 (`data/r5/free/ff3_daily.zip`; `daily.parquet` starts in 1961).
* Test: `spy_tr` 2019-01-02 to 2026-11-25 (official closes and
  distributions from round 5), bill rate as in Task 0. `qqq_tr` for one
  item; `iwm_c` is not an official close before 2024-07 and is used for
  information only.

## 4. Stages and gates

**B0. Reproduce.** VW market, 1926-07 to 2005-12: mean daily return on TOM
days and on other days. Gate: TOM mean ≥ 0.12%, other-day mean within
±0.02%, t of the difference ≥ 4. Also 1926 to 1986 and 1987 to 2005
separately (McConnell and Xu's split, from a secondary summary: 0.14%
against about −0.01% for 1987 to 2005).

**B1. After the papers.** All required; else STOP with no PREREG and no
test:

a. 1987-01 to 2018-12: inside minus outside ≥ 5 bp a day with t ≥ 2.0
   (Newey-West 10 lags).
b. 2006-01 to 2018-12 (after McConnell and Xu's sample): inside minus
   outside > 0 with t ≥ 1.0, and alpha > 0.
c. 1987-01 to 2018-12: alpha t ≥ 2.0 (research costs, idle cash at the bill
   rate, benchmark = the market).
d. 1987-01 to 2018-12: mean window return minus four times the mean
   other-day return ≥ 15 bp (the cost test at this account's size).
e. (a) still holds without October 1987 and without September 2008 to
   March 2009.

Report the same four statistics by decade from 1926 so the path of the
effect is visible. Configurations examined: one rule.

**PREREG.** Commit `PREREG.md` with this text before reading any 2019 row
for this experiment:

> **R6-B pre-registration.** Instrument SPY. Hold the last trading day of
> each month and the first three trading days of the next: buy at the
> official close of the second-to-last trading day, sell at the official
> close of the third trading day. Total returns; idle cash earns the bill
> rate. Test: windows from the turn of January/February 2019 to the turn
> of October/November 2026 (94 windows). One configuration was examined.
>
> **Pass rule, all required, on the test period:**
> 1. Alpha against buy-and-hold SPY > 0 with t ≥ 2.0 (Newey-West 10 lags,
>    research costs of 2 bp a side).
> 2. Inside minus outside > 0 with t ≥ 1.65.
> 3. Mean window return minus four times the mean other-day return ≥ 15 bp.
> 4. That difference is > 0 in at least 5 of the 8 calendar years; alpha > 0
>    with the turns of February/March and March/April 2020 removed; alpha
>    > 0 with costs doubled.
> 5. Among the 4-day windows starting 4, 5, ..., 14 trading days after the
>    real one starts (eleven windows that do not overlap it), at most one
>    has a higher mean return than the real one.
> 6. Retail account: a $2,500 sleeve with real commissions ends the test
>    with more dollars than the same $2,500 held in bills.
> 7. QQQ, same windows: inside minus outside > 0.
>
> No other window, instrument or period will be tested.

**B2. Test.** Run it once.

## 5. If it passes: the two sleeves together

R5-B holds IEF through the last close of the month; this rule buys SPY one
close earlier, so the two overlap for one day and need separate money. For
January 2019 to October 2026 report a $5,000 account with one $2,500 sleeve
each (idle cash in bills, retail costs): dollars by year, the correlation
of the two sleeves' monthly profits, the worst month. If R6-B does not
pass, skip this section.

## 6. Stop conditions

* B0 fails: stop and check the calendar code before anything else; a
  failure here is a bug until shown otherwise.
* B1 fails on any item: STOP. After the stop you may run the test-period
  code once, labelled "information only, not a test", as round 5 did.

## 7. How it would run through IBKR

Two MOC orders a month in SPY, dates known a year ahead, no market data.
SPY is listed on NYSE Arca: quote IBKR's and NYSE's cutoff for MOC orders
(round 5 found 15:50 New York time on IBKR's page). Cash account, a
separate sleeve from R5-B. If it passes, add its dates to
`experiments/r6a_month_end/kit/calendar.csv` as extra columns; do not
extend the order script.

## 8. What I want back

`report/REPORT.md` (about 120 lines) and `report/summary.json`:

* Bottom line and which gate decided it.
* B0 table beside the papers' numbers; the by-decade table.
* `figs/B_profile.png`: mean daily return by trading day from 8 before the
  month's last day to 8 after, development (1926 to 1986, 1987 to 2005,
  2006 to 2018) and, after the PREREG, test.
* `figs/B_decades.png`: inside minus outside by decade with error bars.
* After the test: `figs/B_equity.png` (the rule, buy-and-hold SPY, and
  bills), `figs/B_shift.png` (item 5), `figs/B_hist.png` (window returns,
  worst and best named).
* Dollars a year on a $2,500 sleeve; the worst window in dollars; beta.
* Section 5 if it applies. The six context tests. Spend ($0 expected).

What I am looking for, in order: (1) the by-decade path: did the effect
fade after 1988, after 2005, or not at all; (2) alpha against plain
"inside minus outside", to see whether R5-A's lesson repeats (four ordinary
days should not carry extra risk, so the two should agree here); (3) where
in the profile the return sits now, since a move from the first days of
the month to the last days would match R5-B's five-day spread; (4) honest
dollars.
