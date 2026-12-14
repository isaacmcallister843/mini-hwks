# Task 0: the auction-to-auction panel

**Bottom line.** Yes, there is a cheap one-row-a-day source of true auction prices. Nasdaq's own
*statistics* messages (Databento `XNAS.ITCH`, schema `statistics`) carry the official opening-cross price,
and Databento's consolidated end-of-day summary (`EQUS.SUMMARY` `ohlcv-1d`) carries the official
closing-cross price. Against the cross prints R2-C identified by hand, the open agrees on **99.75%** of
3,600 name-days and the close on **100%**, with nothing missing. The development half of the panel (400
stocks x 237 days = 94,661 name-days) cost **$1.18** in total, most of it the two one-minute quote
snapshots; the prices themselves cost about $0.36 for eleven months of 400 names. The weak spot is the
pre-open quote: on Nasdaq's own book at 09:27 the median spread is **211 bp** (35 bp in the 50 most traded
names, 400 bp in the bottom half), and the 09:27 mid misses the opening price by a median of **36 bp**.
The test half was **not bought**: both experiments that need it stopped at their development gates (see
"Test half").

**Terms.** *Opening / closing cross*: Nasdaq's auctions at 09:30 and 16:00 ET; their prices are the
official open and close of a Nasdaq-listed stock. *Name-day*: one stock on one day. *bbo-1m*: Databento's
one-record-a-minute best bid and ask on Nasdaq's book. *Spread*: ask minus bid, here in basis points of the
mid (1 bp = 0.01%). *bp*: basis point.

## P0: which source gives the official open and close?

Checked on R2-C's 90 names x 40 days (3,600 closing crosses and 3,600 next-morning opening crosses).
Price equality only; no return was computed from R2-C's files (they are in the round 3 test period).
"Agree" = within $0.005 of the cross print R2-C identified from the trades feed.

| Source | Open: agree | Open: missing / ambiguous | Close: agree | Close: missing / ambiguous | Dev-half quote (400 names) | Test-half quote |
|---|---|---|---|---|---|---|
| S1 `EQUS.SUMMARY` `ohlcv-1d` | 80.9% (worst mismatch 461 bp) | 0 / 0 | **100%** | 0 / 0 | $0.150 | $0.118 |
| S2 `XNAS.ITCH` `ohlcv-1s`, busiest second with O=H=L=C | 33.8% (99.75% of the unambiguous ones) | 0 / 66.1% | 79.4% (100% of the unambiguous) | 0 / 20.6% | $0.113 open, $0.065 close | $0.101, $0.055 |
| S3 `XNAS.ITCH` `trades`, R2-C's rule | the reference itself | 0 | the reference | 0 | far above cap (R2-C: $0.02 a day for 90 names) | |
| **S4 `XNAS.ITCH` `statistics`** (stat 1 = opening price, 11 = closing price) | **99.75%** | 0 / 0 | **100%** | 0 / 0 | $0.206 (both prices) | $0.166 |

* S1's `open` is not the cross: it is often the first consolidated trade of the session.
* S2 fails because the opening second usually contains continuous trades as well as the cross print.
* **S4 was not in the spec's list.** The spec said to look at S1's `statistics` schema if S1 failed; doing
  that I found that `EQUS.SUMMARY` `statistics` is expensive ($0.04 for two names and one day, because it
  carries tick-level volume updates) but `XNAS.ITCH` `statistics` holds exactly two messages a day per
  name, the opening and closing cross prices, and costs almost nothing. The nine open mismatches (0.25%)
  are thin names (DCBO five times, ESQ, FMBH, CGNX) where R2-C's "largest print with side N" rule
  probably picked a different print; they are within the 0.5% tolerance.

**Choice** (cheapest qualifying source for each side, as the spec asks): **open from S4, close from S1**
(S1 also supplies the consolidated daily volume). S4's close is kept in the panel as `C_s4` and agrees
with S1's close on 99.99% of development name-days.

## P1: the development half

* Universe: 400 Nasdaq-listed common stocks with price at least $10, ranked by March 2025 Nasdaq dollar
  volume (`universe.csv`; the 400th has $13.5M a day, as the spec says).
* Dates: 2025-03-17 to 2026-02-27, 237 trading days. **Half days skipped:** 2025-07-03, 2025-11-28,
  2025-12-24 (13:00 closes). The overnight return of the day after a half day still uses the half day's
  close.
* No field had to be dropped: the quote was $1.19 against the $1.70 cap
  (S1 + S4 $0.37, 09:24-09:28 quotes $0.16, 15:49-15:51 quotes $0.56, pre-market hour bars $0.09).
* `bbo-1m` convention: a record's `ts_recv` is the minute boundary and holds the book in force at that
  instant. A record is only emitted for a minute with book activity, so "the quote at 09:27" is the latest
  record at or before 09:27:00 in the requested window. Pre-market books are quiet: without this rule a
  third of 09:27 quotes would have been missing.
* Columns: `panel_schema.md`. File: `data/r3/panel/panel_dev.parquet` (local).

## Checks

1. **Coverage.** 93,986 of 94,800 possible name-days (99.1%) have both an official open and close. Names
   with data each month: 397 to 400 (figure). Three names stop before the end: PARA (last 2025-08-06; the
   Skydance merger), GM (2025-09-24) and HLT (2025-12-01). GM and HLT are NYSE companies the March 2025
   prefilter tagged as Nasdaq-listed; they stay in the sample until their data stop, as the spec asks.
2. **Returns add up.** For each stock-month with no missing day, the sum of overnight and intraday
   log returns equals the month's close-to-close log return to 1e-15 (3,980 stock-months). The 798
   stock-months with a gap (a missing day or a skipped half day) are expected not to telescope.
3. **Breaks** (|overnight return| above 25% or a missing price): 45 moves above 25% and 676 name-days with a
   missing price (`results/breaks_dev.csv`). Spot checks, against public news I recall (not re-verified
   online): SEZL 2025-03-31 (6-for-1 split), IBKR 2025-06-18 (4-for-1 split), PEGA 2025-06-23 (2-for-1
   split), FAST 2025-05-22 (2-for-1 split), NBIS 2025-09-09 (+41% on the Microsoft contract). The splits
   confirm that prices are not split-adjusted and that the break flag is needed.
4. **Sanity numbers** (non-break name-days): overnight return mean +0.7 bp, sd 173 bp; intraday mean
   +4.6 bp, sd 269 bp. Universe mean per day: +0.65 bp overnight, +4.6 bp intraday. Pooled correlation
   of a stock's overnight and same-day intraday return: −0.05.
5. **Pre-open quote quality.** 93.0% of name-days have a 09:27 quote; median 09:27 spread 211 bp (top 50
   names 35 bp, 51-100: 102 bp, 101-200: 238 bp, 201-400: 412 bp). Because the spread was above 100 bp,
   **53%** of 09:27 "mids" are the last pre-market trade price instead (flagged). Median
   |log(open / mid 09:27)| = **36 bp**. At 15:50 the book is normal: 99.99% have a quote, median spread
   6.2 bp.

![coverage](report/figs/P_coverage.png)

![overnight returns](report/figs/P_gap_hist.png)

## Test half

README rule 3 lets the test half be bought only once both R3-A and R3-B have committed `PREREG.md` or
stopped. **Both stopped at their development gates**, so no experiment this round would read the test
half. I did not buy it (quote: $0.95), to keep that money of the round's budget for round 4; it can be bought later in the same
configuration (quote in `results/quote_test_400.json`, see the round report). This is a judgment call, not
a spec rule; say so if you want it bought anyway.

## Spend

| Item | Cost |
|---|---|
| P0: S1 + S2 on R2-C's names | $0.020 |
| P0: S4 (two windows) and two probes of the `statistics` schemas | $0.048 |
| Development half (S1 + S4 + two quote snapshots + pre-market hour) | $1.184 |
| **Task 0 total** | **$1.26** (cap $3.00) |

What the design thread asked for: (1) a one-row-a-day source of true auction prices exists and is cheap
(S4 open + S1 close: about $0.03 per month of 400 names), so a multi-year auction panel is affordable if a
later round needs one; the quote snapshots, not the prices, are the expensive part. (2) The 09:27 Nasdaq
quote is a poor guide to the open outside the top 50 names (median miss 36 bp, half the "mids" are last
trades), which limits any rule that must pick names before the 09:28 cutoff.
