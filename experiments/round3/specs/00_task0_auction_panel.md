# Task 0: the auction-to-auction panel

Slot: mandatory, first. Folder: `experiments/r3_task0_panel/`. Data under
`data/r3/panel/`. Cap **$3.00** for both halves (development about $1.70, test
about $1.30).

## 1. What and why

R3-A and R3-B both need the same table: for each stock and day, the price it
opened at and the price it closed at, **as auction prices we could have
traded at**, plus the quote a few minutes before each auction (what we would
know when the order has to go in).

"Auction price" matters. A daily bar's open is usually the first trade of the
day, which for a Nasdaq feed is a 4 a.m. pre-market print; R2-B found the
daily close includes after-hours prints. A first or last trade also bounces
between the bid and the ask, and that bounce looks exactly like the reversal
R3-B is testing. The official open and close are single auction prices with no
bounce. So the first job is to find the cheapest source that reproduces the
cross prints R2-C already identified.

**Terms.** *Opening cross / closing cross*: Nasdaq's auctions at 09:30 and
16:00 ET; their prices are the official open and close for Nasdaq-listed
stocks. *bbo-1m*: Databento's one-record-a-minute best bid and ask. *Name-day*:
one stock on one day.

## 2. Universe (fixed list, no purchase needed)

From `experiments/e2_pond/results/prefilter.csv` (March 2025 statistics):
`listing == "Nasdaq"`, `category == "common"`, `px >= 10`, sorted by `dv`
(Nasdaq dollar volume) descending, **first 400 rows**. (When I ran the filter
the 400th name had about $13.5M a day; 467 names have at least $10M. The file
has no very high-priced names such as META or NFLX; leave that as it is.)
Write the list to `universe.csv` and commit it.

The universe is fixed with March 2025 information and all panel dates are
later, so a stock that collapses or is delisted afterwards stays in the sample
until it stops trading. Do not drop names for any reason that uses later data.

## 3. Dates

* Development half: **2025-03-17 to 2026-02-27**.
* Test half: **2026-03-02 to 2026-11-27**. Bought only when the README's rule
  3 is met.
* All times below are ET; convert to UTC per day (daylight saving changes),
  as `experiments/r2c_close_auction/get_data.py` does. Skip half days (early
  closes) and say which days were skipped.

## 4. Step P0: which source gives the official open and close? (a few cents)

Test candidates in this order on R2-C's name-days (`dev_namedays.csv`,
`test_namedays.csv`: 3,600 closing crosses and 3,600 next-morning opening
crosses). Equality checks only; see the README rule on R2-C's files.

| | Source | How |
|---|---|---|
| S1 | `EQUS.SUMMARY`, schema `ohlcv-1d` | Databento's normalisation of Nasdaq's end-of-day summary. Its catalog shows history from 2024-07-01. Take `open` and `close` as given. Also look at its `statistics` schema if `ohlcv-1d` fails |
| S2 | `XNAS.ITCH`, schema `ohlcv-1s`, windows [09:30:00, 09:30:03) and [16:00:00, 16:00:03) | Take the second with the largest volume; use its price only if open = high = low = close in that second, otherwise mark the name-day ambiguous |
| S3 | `XNAS.ITCH`, schema `trades`, windows [09:30:00, 09:30:02) and [16:00:00, 16:00:02) | R2-C's rule: the largest print with side 'N' |

For each source: buy it for the R2-C names and days (S1 and S2 cost cents; for
S3 use what R2-C already has on disk), then report for the open and for the
close separately: share of name-days within $0.005 of the R2-C cross price,
share missing or ambiguous, and the distribution of the mismatch in bp.
Also get a quote (`metadata.get_cost`, free) for the full panel from each.

**Choose** the cheapest source with at least **99.5%** agreement and at most
0.5% missing, separately for the open and the close (a mix is fine, e.g. S1
for the close and S2 for the open). Ambiguous name-days are dropped, not
guessed. Write the choice and the numbers into the report.

**Stop:** if only S3 qualifies, quote it for 150 names (top 150 by `dv`) and
both halves. If that is above $2.50, **stop Task 0**: R3-A and R3-B cannot run
this round; report the quotes. R3-C is unaffected.

## 5. Step P1: build the development half

Per name-day:

| Field | Source | Window (ET) | Use |
|---|---|---|---|
| `O`, `C`, volume | chosen in P0 | | official open and close |
| `q0925_*`, `q0927_*` (bid, ask, last trade) | `XNAS.ITCH` `bbo-1m` | [09:24, 09:28) | what is known before the 09:28 order cutoff; 09:25 is the latency check |
| `q1550_*` | `XNAS.ITCH` `bbo-1m` | [15:49, 15:51) | what is known before the closing-auction cutoff |
| `pm_vol` | `XNAS.ITCH` `ohlcv-1h` | [08:00, 09:00) | pre-market volume (a "is there news" proxy) |
| SPY at 09:25, 09:27, 09:30, 15:50, 16:00 | `data/e3/spy_ohlcv1m.csv.gz` | | market adjustment at decision time |

"SPY at 09:30" is the open of its 09:30 bar; "SPY at 16:00" is the close of its
15:59 bar; the other SPY times are the close of the bar ending at that time.
"Quote at 09:27" means the best bid and ask in force at 09:27:00. Check from a
pilot day whether a `bbo-1m` timestamp marks the start or the end of its
minute (R2-C's reader already handles this) and write the convention into the
report. One request per day and schema, all 400 symbols, as R2-C did.

**Sizing rule.** Quote the development half before buying. Expected with S1:
about $0.50; with S2 for one or both prices: up to $1.60. If the quote is above
**$1.70**: first drop `pm_vol`, then `q0925`, then cut the universe to the top
300, then 200 names. If 200 names without those fields still quote above
$1.70, stop and report. The test half uses whatever configuration the
development half ended with.

**Derived columns** (computed once here so both experiments use the same
numbers): $r^N$, $r^D$, the break flag, universe means $\bar r^N_t$,
$\bar r^D_t$ and the excess returns, SPY's overnight and intraday returns,
20-day median dollar volume, 20-day standard deviations of $r^N$ and $r^D$
(using only earlier days), `mid0927`, `mid1550`, `spread0927_bp`,
`spread1550_bp`. If the 09:27 spread is above 100 bp use the last trade price
in place of the mid and flag it; if there is neither, the field is missing.

Output: `data/r3/panel/panel_dev.parquet` (later `panel_test.parquet`), one row
per name-day, plus `panel_schema.md` in the experiment folder describing every
column and unit.

## 6. Checks before handing the panel over

1. Coverage: name-days with both `O` and `C`, by month; names that vanish and
   the date they vanish.
2. $r^N + r^D$ summed over a month agrees with the month's close-to-close
   return from the same source, to rounding.
3. Break flags: list them (date, name, size). Spot-check five against a public
   split or news record.
4. Sanity numbers to print in the report: mean and standard deviation of
   $r^N$ and $r^D$ (bp), the universe's mean overnight and intraday return per
   day, the correlation between $r^N_{i,t}$ and $r^D_{i,t}$ pooled.
5. Pre-open quote quality: share of name-days with a 09:27 quote, median
   09:27 spread in bp, and the median of $|\log(O/\text{mid0927})|$ in bp (how
   well the 09:27 quote predicts the open).

## 7. What I want back

`experiments/r3_task0_panel/REPORT.md` with: the P0 table (three sources, open
and close, agreement, missing, quote), the choice, the spend against the cap,
the five checks, and two figures: `P_coverage.png` (names with data per day)
and `P_gap_hist.png` (histogram of $r^N$ with the break threshold marked).
`summary.json` with the same numbers. Commit the code, `universe.csv`,
`panel_schema.md` and the report; the panel itself stays local.

What I am looking for: (1) whether a one-row-a-day source gives true auction
prices, because that decides how large and long a panel later rounds can
afford; (2) how close the 09:27 quote is to the open, which bounds how well
R3-B can pick its names in time.
