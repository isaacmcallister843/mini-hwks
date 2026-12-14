# Task 0: make the round faster, then extend the panel

Mandatory, first. Folder: `experiments/r4_task0/`. Data cap **$1.80**.
Two parts: S (speed, no spend) and D (data).

## Part S: speed (Isaac's request; at most 45 minutes of work)

Isaac's words: the first task should be "some optimizations because it is
taking forever". Everything stays on one laptop in one thread, so the time has
to come out of the pipeline itself. Measure first, fix the largest items, stop.

### S1. Measure

Write `experiments/r4_task0/timing.md` with one table: step, wall-clock
before, wall-clock after, what changed. Fill "before" from two sources:

* **Logs** (no rerun needed). `experiments/r3_task0_panel/results/get_data.log`
  and the timestamps in `data/spend_ledger.csv` show what I read from them:

  | Round 3 step | Wall-clock |
  |---|---|
  | One quote pass for the development block (713 requests, 6 threads) | about 30 s (19:59:14 to 19:59:44) |
  | Development download: 713 requests on 4 threads, each quoted **again** inside `dbget.get` | about 20 min (20:05 to 20:25), 0.6 requests a second |
  | Quote pass for the forward block (565 requests), with two `504` retries | ended 20:34:57; start not logged |

  So the download alone was at least 20 of the roughly 50 minutes between
  the spec commit and the results commit, and a quote takes about a quarter
  of a second while a download took about 6.7 seconds of thread time.
  Confirm or correct these numbers, and say where the other 30 minutes went.
* **Timers** on the compute steps, run once each as they are:
  `r3_task0_panel/build_panel.py --half dev`,
  `r3a_night_shift/analysis.py --half dev`,
  `r3b_morning_gap/analysis.py` (development), `build_reports_html.py`.
  For any step over 60 seconds, add the top 15 lines of a `cProfile` run
  sorted by cumulative time.

### S2. Fix the downloader (mandatory)

In `experiments/common/dbget.py` add `get_many(reqs, cap, experiment,
threads=16)` and move the round 3 panel code onto it:

1. Quote every request once, on a thread pool, at no more than 15 metadata
   calls a second.
2. Compare the **total** with `cap`; abort above it, before any download.
3. Download with `threads` workers **without quoting again**; write each file
   to a temporary name and rename it when complete (today a file cut off by a
   killed run counts as "exists" and is skipped for ever).
4. One writer for `data/spend_ledger.csv` behind a lock (appends from several
   workers have raced since round 1), logging each file's quoted cost.
5. Keep the retry with backoff for 5xx and timeouts; on a 429 sleep and retry.
6. Keep `get()` working as it is for single requests.

Databento's documented limits are 100 concurrent connections, 100 time-series
requests a second and 20 metadata requests a second per team
([rate limits](https://databento.com/docs/api-reference-historical/basics/rate-limits));
read the page and cite what it says today. If 16 threads produce 429s or more
504s than round 3 saw, halve and say so.

**Target:** a block of about 190 daily `bbo-1m` requests in under 3 minutes
including its quote pass. Report requests a second and the failure count.

### S3. Fix whatever else the timers show (only if it is worth it)

If all compute steps together take under 5 minutes, write that down and do
nothing more. Otherwise fix items above 60 seconds, largest first. Likely
candidates, from reading the code (not measured): decoding hundreds of small
`.dbn.zst` files one by one in `build_panel.py` (decode on a small process
pool; cache one parquet per raw folder); the per-symbol Python loops with
rolling windows in `r3a_night_shift/analysis.py::prepare`; a permutation
placebo that reruns the whole pipeline 200 times (permute the signal within
each day in numpy and reuse the prepared returns).

### S4. Nothing may change

* Rebuild `panel_dev.parquet` from the raw files on disk with the new code and
  show it equals the existing file (`pandas.testing.assert_frame_equal` on the
  sorted frames, or equal hashes).
* Rerun R3-A on the development block and reproduce, to the printed digits:
  `P:letf y<=-3 F>med` 23.1 bp a day, t 1.98; `T:S60 top2 tstat` 14.7 bp a
  day, t 1.90. (This is also R4-A's reproduction check.)

### What I want back (part S)

`timing.md` with the before/after table; requests a second; the single
largest remaining cost and whether it is ours to fix (code) or not (the
network, the model writing the report). One paragraph, in plain words, that
Isaac can read: how long a round like round 3 would take now.

## Part D: two fresh blocks of the panel

The round 3 panel covers 2025-03-17 to 2026-02-27. Add:

| Block | Dates | File | Used by |
|---|---|---|---|
| forward (`fwd`; round 3 called it "test") | 2026-03-02 to 2026-11-25 (188 days; 2026-11-27 is a half day) | `data/r3/panel/panel_test.parquet` | R4-A test, R4-C test |
| backward (`back`) | 2024-07-01 to 2025-03-14 (about 174 days; half days 2024-07-03, 2024-11-29, 2024-12-24 skipped) | `data/r3/panel/panel_back.parquet` | R4-A test, R4-C peer lists |

The three blocks are contiguous: the first day of each follows the last day
of the one before.

**Fields (both blocks).** Same universe file, same sources, same code path as
round 3: official open from `XNAS.ITCH` `statistics` (stat_type 1), official
close and consolidated volume from `EQUS.SUMMARY` `ohlcv-1d`, `C_s4` kept, and
the 15:50 quote from `XNAS.ITCH` `bbo-1m` (window 15:49 to 15:51). **Do not
buy** the 09:24 to 09:28 quotes or the pre-market hour: no experiment this
round uses them (those columns are NaN in the new files; say so in the schema
note).

**Backward block: check the range first.** `EQUS.SUMMARY` appears to start on
2024-07-01 (Databento's catalog pages; not confirmed). Ask
`metadata.get_dataset_range` (free) for `EQUS.SUMMARY` and `XNAS.ITCH`.
* If `EQUS.SUMMARY` starts later than 2024-07-01, start the block on its first
  day. If that leaves fewer than 120 trading days before 2025-03-17, still
  build the block with **prices only** (`O` and `C` both from `XNAS.ITCH`
  `statistics`, which agreed with the official close on 99.99% of development
  name-days; `volume`, `dv`, `dv20` NaN) and tell R4-A, which then drops the
  backward block from its test (its spec says how).
* The 45 days of history that round 3 requested before a block's first day
  cannot exist before the dataset's first day. Request from the first
  available day; the 20-day statistics then start about 20 trading days into
  the block. Say on which date each rolling column first has a value.

**Expected cost** (from round 3's quotes, scaled by days): forward prices
$0.30 and 15:50 quotes $0.45; backward prices about $0.26 and 15:50 quotes
about $0.41. Total about **$1.42**; cap $1.80. If the total quote is above the
cap, cut the backward block's 15:50 quotes to the top 200 names by rank and
say so (R4-A then reports the backward block for the leveraged-ETF rule only).

**Checks on the fresh blocks (and only these).** Coverage per month (names
with both official prices; the round 3 coverage figure, extended); the
adding-up identity (overnight plus intraday log returns equal close-to-close,
per stock-month without gaps); the count of break flags; the share of
name-days with a 15:50 quote and the median 15:50 spread. **Do not** print or
plot mean returns, return distributions by any grouping, or anything derived
from a signal for these blocks: R4-A's test reads them first.

**Concatenated file.** Also write `data/r3/panel/panel_all.parquet`: the
three blocks stacked, with a `block` column (`back`, `dev`, `fwd`) and every
rolling column (`C_prev`, `rN`, `dv20`, `sdN20`, `sdD20`, `mN`, `mD`, `eN`,
`eD`) recomputed across block boundaries, so that the first day of `dev` and
of `fwd` has a previous close and 20-day statistics. Keep `panel_dev.parquet`
untouched (check S4 depends on it).

### What I want back (part D)

`experiments/r4_task0/REPORT.md` (short): dataset ranges found; what was
bought and what it cost against the estimates above; the coverage figure over
all three blocks (`figs/P_coverage_all.png`); the checks listed above; the
dates on which rolling columns start in the backward block; anything about
the blocks R4-A or R4-C must know (names missing early in the backward block,
ticker changes, splits flagged). `summary.json` with the same numbers.
