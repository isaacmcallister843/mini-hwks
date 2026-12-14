# Task 0 (round 4): a faster pipeline, and two fresh blocks of the auction panel

**Bottom line.** The data part of a round is now about four times faster. A 365-request panel block takes
3.5 minutes to quote and download, where round 3 took about 20. A round like round 3 would now take
25 to 30 minutes instead of 51. The 3-minute target for a ~190-request block was **missed** (4.9 min):
Databento's price-quote call alone now takes 1.2 to 2 s, whatever the thread count. Both fresh blocks were
bought and built: **backward** 2024-07-02 to 2025-03-14 (173 days) and **forward** 2026-03-02 to
2026-11-25 (188 days). They cost **$1.41** against an estimate of $1.42 and a cap of $1.80. They pass every
check the spec allows: on average 387 to 399 of 400 names a day have both official prices, the returns add
up exactly, and the official-close sources agree on 99.95% or more of name-days. No mean return or signal
was computed in Task 0.

Details of the speed work: [`timing.md`](../timing.md).

## Part S in brief

| | Round 3 | Round 4 |
|---|---|---|
| Downloader | quote pass, then a second quote inside every download, 4 threads | `dbget.get_many`: one paced quote pass, cap on the total, 8 threads, no re-quote, atomic files, locked ledger |
| Download rate | 0.59 requests a second | 1.21 a second at 16 threads (four `504` errors, "gateway timed out"); 1.37 a second at 8 threads with no failures |
| 365-request block, quote and download | about 20 to 25 min | 3.5 min |
| Compute steps (panel, R3-A, R3-B, site) | not timed | 3.2 min in total; under the 5-minute bar, so not changed |
| Reproduction | | `panel_dev.parquet` rebuilt byte-identical (same SHA-256); R3-A gives 23.1 bp, t 1.98 and 14.7 bp, t 1.90 |

**Largest remaining cost.** Databento's own latency, which is not ours to fix. Each price quote takes 1.2 to
2 s and each file 5 to 6 s, at every thread count we tried.

## Part D: what was bought

| Block | Days | Prices (`EQUS.SUMMARY` daily bars + `XNAS.ITCH` statistics) | 15:50 quotes (`bbo-1m`) | Total |
|---|---|---|---|---|
| forward | 188 | $0.30 | $0.45 | $0.75 |
| backward | 173 | $0.24 | $0.42 | $0.66 |
| **both** | 361 | $0.54 | $0.87 | **$1.41** (estimate $1.42; cap $1.80) |

The 09:24 to 09:28 quotes and the pre-market hour were **not bought** (no round 4 experiment uses them).
Those columns are NaN in `panel_back.parquet` and `panel_test.parquet`.

**Dataset ranges** (free `metadata.get_dataset_range`, 2026-12-14). `EQUS.SUMMARY` starts on **2024-07-02**,
not 2024-07-01, so the backward block starts there. It has more than 120 days, so it was built with volume
and nothing was dropped from R4-A's test. `XNAS.ITCH` starts on 2018-05-01. Half days skipped: 2024-07-03,
2024-11-29, 2024-12-24 and 2026-11-27.

**`panel_all.parquet`** stacks the three blocks with a `block` column (`back`, `dev`, `fwd`). Every rolling
column is recomputed across block boundaries from the raw daily rows, half days included (as
`build_panel.build` does), so the first day of `dev` and of `fwd` has a previous close and 20-day statistics.
Check: on the development rows after day 25 (where history no longer matters), every column equals
`panel_dev.parquet` to within 1e-15.

## Checks on the fresh blocks (the only ones run)

![coverage](figs/P_coverage_all.png)

| Check | backward | development | forward |
|---|---|---|---|
| Names a day with both official prices (monthly range) | 387 to 395 | 395 to 397 | 397 to 399 |
| Adding-up: overnight + intraday = close-to-close, worst error over stock-months without gaps | 1.2e-15 (2,347 stock-months) | 1.1e-15 (3,564) | 1.3e-15 (3,177) |
| Break flags (missing price or overnight move above 25%), excluding each block's first day | 1,256 of 68,926 | 716 of 94,661 | 409 of 75,090 |
| Name-days with a 15:50 quote | 99.94% | 99.99% | 99.98% |
| Median 15:50 spread | 6.3 bp | 6.2 bp | 7.0 bp |
| Close (`EQUS.SUMMARY`) agrees with Nasdaq's closing cross within half a cent | 99.95% | 99.99% | 99.999% |

The adding-up check skips months that contain a half day: that day is not a row, so the month's chain of
returns has a gap there.

**When the rolling columns start in the backward block:** previous close 2024-07-05, 20-day median dollar
volume 2024-07-17, 20-day standard deviations 2024-07-25 (for all names from those dates). Before
those dates the rows are breaks or have NaN statistics.

## What R4-A and R4-C need to know

* The backward block has about twice as many break flags as the development block. Most are names that did
  not trade yet, or were not in their current form, in mid-2024. Three names first appear after July 2024:
  **EXE, NBIS, SNDK** (listings or ticker changes). None of the 400 is missing entirely.
* The universe was ranked on March 2025 data, so for backward nights membership looks ahead. The list of
  leveraged ETFs holds funds alive in December 2026, so funds that closed earlier are missing. R4-A states
  both limits.
* Split flags: no extra handling. A split shows up as an overnight move above 25% and is flagged as a break,
  as in round 3.
* The funds' daily bars for both fresh blocks (R4-A, $0.06) are in `data/r3/letf/letf_{back,test}.*`. The
  universe's hourly bars for the development block (R4-C, $0.89) are in `data/r4/hourly/dev/`.

## Files

`get_round4.py` (every round 4 download), `build_all.py` (blocks, stacking, checks), `time_steps.py`
(timers), `results/` (logs, `checks.json`, `dl_*.json`), `summary.json` (in `report/`).
