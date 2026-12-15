# Round 5: index-level flows on a daily clock (the first pass)

**Bottom line. One idea passed its pre-registered test, the first in five rounds.** R5-B holds the Treasury
ETF IEF only over the last five trading days of each month. On 94 month-ends nobody had scored (January 2019
to October 2026) it earned **+19.0 bp a month over bills after costs (t 2.39)** and passed all eight items of
its pass rule. On a $2,500 sleeve that is about **$71 a year**, using the money 5 days a month. It is now a
candidate for paper trading in round 6, not a proven edge. The other two stopped in development. R5-A (buy the
index after a week-weighted fall) found the reversal alive and large, but its gain is not *alpha* (return
beyond the stock exposure). R5-C (front-run 60/40 rebalancing funds) could not reproduce half of its paper.
Task 0 built a 65-year daily library from free official data for **$1.29**. Round spend **$1.29** (cap $3.00).
R3-C (insider clusters) did not run: `SEC_USER_AGENT` is not set.

| | Task 0: daily library | R5-A: rubber band | R5-B: month-end Treasuries | R5-C: rebalancing |
|---|---|---|---|---|
| Question | Can free official data plus cheap ETF bars score once-a-day rules? | Does buying after a weekly fall beat holding the index? | Do Treasuries earn their return in the last days of the month, in ETF prices? | Can we trade ahead of 60/40 funds' rebalancing? |
| Headline | 16,473 days, 1961-2026; 6 of 7 checks pass (Stooq blocked) | on − off +30 bp (t 2.78) but alpha t 0.52 | IEF last 5 days: +19.0 bp/month net, t 2.39; days in window beat the rest by 7 bp/day (t 3.67) | calendar part reproduces (t −3.94), threshold part half size (t −2.13) |
| Decided by | | A1 gate (c): alpha t ≥ 2 | pre-registered pass rule, all 8 items | C0 gate: $b_1$ t ≤ −2.5 |
| Spend / cap | $1.29 / $1.90 | $0 / $0.10 | $0 / $0.10 | $0 / $0.10 |
| Status | **done** | **stopped** | **PASS: paper-trade in round 6** | **stopped** |

Reports: [Task 0](r5_task0_daily/report/REPORT.md) · [R5-A](r5a_index_reversal/report/REPORT.md) ·
[R5-B](r5b_month_end_treasuries/report/REPORT.md) · [R5-C](r5c_rebalancing_pressure/report/REPORT.md).
Numbers: [`round5_results.json`](round5_results.json). HTML version: https://claude.ai/artifact/9YWMVPkPrMraYRnjaCBRnr

**Terms used throughout.** *Basis point (bp)*: 0.01%. *ETF*: a fund that trades like a stock (SPY: S&P 500;
QQQ: Nasdaq-100; IEF: 7-10 year Treasuries). *Excess return*: return minus what a Treasury bill paid.
*Market-on-close (MOC)*: an order filled at the official closing price. *t*: estimate divided by its standard
error; about 2 means "unlikely to be luck alone". *Alpha*: what a rule earns beyond its average exposure to
the market. *Pre-registration*: the rule and its pass criteria committed to git before the test data is read.

---

## Ranked by what survived

1. **R5-B: a calendar effect in Treasuries, out of sample.** The development data (Federal Reserve zero-coupon
   yields, 1990 to 2018) reproduced the paper almost exactly: the last three days earn 0.26% a month (paper
   0.25%), t 4.90, and before 1990 there is nothing. The test used IEF's real closing prices and monthly
   distributions. The window beat the rest of the month (item 2) and beat 19 of 20 windows shifted earlier
   (item 5, at the limit), so it is the calendar, not a good bond market. Two warnings: the effect sat in
   non-quarter months (+37.5 bp) while quarter-ends averaged −6.7 bp, and the window ending 19 days before
   month-end did slightly better than the real one.
   ![R5-B profile](r5b_month_end_treasuries/report/figs/B_profile.png)
   ![R5-B equity](r5b_month_end_treasuries/report/figs/B_equity.png)
2. **R5-A: the effect is real; the metric that judged it charged it for being idle.** Since 1999 index falls
   are partly given back the next day, on the US market and the Nasdaq-100, as the paper says, and it
   reversed sign versus 1962-1999 (MAC(5) +0.14). The 1% rule holds the market 5% of days and earns 30 bp
   more on them. But it holds on violent days (beta 0.20, four times its time invested) and idle cash earns
   nothing in the scored version, so its alpha is +0.7% a year (t 0.52). An information-only run on 2019-2026
   (after all pre-registrations) looks the same: +49% total, beats all 200 placebos, alpha negative.
   ![R5-A profile](r5a_index_reversal/report/figs/A_profile.png)
3. **R5-C: half a paper.** The month-end rebalancing signal reproduces at full size; the threshold signal at
   half. In the information-only test years both coefficients are zero.
   ![R5-C coefficients](r5c_rebalancing_pressure/report/figs/C_coef.png)
4. **Task 0.** French market returns from 1926, Fed zero-coupon yields from 1961, issuer distribution tables,
   and official closes. The surprise: Databento's `XNAS.ITCH` daily bar is not a close (after-hours prints,
   9 to 13 bp off); Nasdaq's closing cross in `statistics` is, for $0.012.
   ![bridges](r5_task0_daily/report/figs/T_bridges.png)

## Gates and the numbers that decided them

| Experiment | Gate | Required | Achieved |
|---|---|---|---|
| R5-A A0 | MAC(5) < 0, t ≤ −2, research Sharpe ≥ 0.3 | one series | market t −2.98, Sharpe 0.53; Nasdaq-100 t −4.44, 0.86: pass |
| R5-A A1 | seven items, one threshold | alpha t ≥ 2.0 among them | 1%: all but alpha (t 0.52; 1.75 even with idle cash in bills) |
| R5-B B0 | last 3 days ≥ 0.12% a month, t ≥ 3 | | 0.26%, t 4.90: pass |
| R5-B B1 | four items per configuration | | all four configurations pass; frozen IEF k=5 (2009-18 t 3.84) |
| R5-B test | eight pre-registered items | all | all pass (item 5 at the limit) |
| R5-C C0 | $b_1$ and $b_4$ t ≤ −2.5, Sharpe ≥ 0.6 | all | $b_1$ t **−2.13**; $b_4$ t −3.94; Sharpe 0.91 |

Configurations examined: R5-A 12, R5-B 4 (+10 replication rows), R5-C 7. Pre-registration: R5-B `572659e`.

## Most surprising, per experiment

* **Task 0:** a "daily bar" from a market-data vendor is not a closing price.
* **R5-A:** a strong timing effect (37 bp on − off after 2018, top of every placebo) with negative alpha.
* **R5-B:** the month-end bid left the quarter-ends in the test years.
* **R5-C:** the calendar half matches the paper to two decimals; the other half is half size.

## What this round closes and opens

* Closed: R5-C (60/40 front-running) at reproduction. R5-A as specified.
* Open for the designer: **how to score a rule that is in the market a few days a year.** Alpha with idle cash
  at zero mostly measures the bill rate; on − off and placebo rank say the R5-A timing is real. A fresh
  pre-registration with a different yardstick is a design choice for round 6, not a rescue of this one.
* Next for R5-B: paper trading through IBKR (24 MOC orders a year in IEF; Nasdaq takes MOC until 15:55 ET,
  IBKR asks for them about 15 minutes before the close, so enter in the morning).
* Still parked: R3-C (insider clusters) and odd-lot tenders, until `SEC_USER_AGENT` is set.

**Spend.** Task 0 $1.2868 (daily bars $0.029, QQQ minutes $1.027, IEF minutes $0.218, Nasdaq closing cross
$0.012), R5-A/B/C $0: **$1.29** of a $3.00 cap. Ledger over all rounds: **$16.94**.
