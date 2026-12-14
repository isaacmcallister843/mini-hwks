# Task 0 part S: where the time went, and what changed

Measured on Isaac's laptop (Windows on ARM, 12 cores), 2026-12-13 evening (Pacific). Timers:
`time_steps.py` (log `results/timers.log`); downloads: `results/get_round4.log`, `results/dl_*_fetch.json`.

## Round 3, reconstructed from its logs and commits

| Round 3 step | Clock (local) | Wall-clock |
|---|---|---|
| Spec commit to first log line (reading, writing code) | 19:45:47 to 19:49:00 | 3 min |
| P0 source check, then three full quote passes (dev twice, test once) | 19:49 to 20:05 | 16 min (quotes about 6 min of it; the rest P0 downloads and choices) |
| Development download: 713 requests on 4 threads, each quoted again inside `dbget.get` | 20:05:10 to 20:25:14 | **20 min** (0.59 requests a second, 5 retries after `504`) |
| Convert 713 DBN files to CSV | to 20:25:30 | under 1 min |
| Build panel, checks | to 20:26:42 | 1 min |
| R3-A, R3-B analyses; forward-block quote (20:32 to 20:35, two `504`s); reports; site | 20:26 to 20:37:07 | 11 min (compute about 3 min; the rest writing) |
| **Total** | 19:45:47 to 20:37:07 | **51 min** |

The design thread's reading is confirmed: the download was 20 of the 51 minutes. The other 31 were
quoting (about 6), the model writing code and reports (about 20), and compute (about 4).

## Before and after

| Step | Before (round 3) | After (round 4) | What changed |
|---|---|---|---|
| Quote pass, ~190 daily `bbo-1m` requests | about 8 s (round 3's rate, 24 a second) | 139 s at 16 threads (1.4 a second) | nothing of ours: Databento's `get_cost` took 1.2 to 2 s a call tonight, serial or threaded alike (`results/` benchmark: 32 calls in 14 s on 16 threads, shared or per-thread client) |
| Download, ~190 daily `bbo-1m` requests | about 5.3 min at 0.59 a second | 156 s at 16 threads (1.21 a second, 4 `504` retries); 8 threads: 1.37 a second, 0 failures | `get_many`: one quote, no second quote per file, more workers; 8 threads beat 16 (fewer gateway timeouts), so the rest of the round used 8 |
| Whole forward-block bench (quote + download, 188 requests) | about 6 min | **4.9 min** (target was 3 min: **missed**) | the quote pass is the remaining half |
| Panel block of 365 requests (prices + 15:50 quotes), quote + download | about 20 to 25 min (scaled from round 3) | **3.5 min** (78 s quote + 129 s download, 8 threads, 0 failures) | same |
| 237 hourly requests (R4-C) | about 7 to 8 min at round 3's rate | 4.7 min (106 s + 175 s) | same |
| Convert 365 DBN files | under 1 min | 36 s | nothing needed |
| `build_panel.py --half dev` | | 23 s | nothing needed (rebuild is byte-identical: same SHA-256) |
| `r3a_night_shift/analysis.py --half dev` | | 79 s | nothing needed (see below) |
| `r3b_morning_gap/analysis.py` (development) | | 90 s | nothing needed |
| `build_reports_html.py` | | 0.6 s | nothing needed |

**S2 (downloader).** `experiments/common/dbget.py` now has `get_many(reqs, cap, experiment, threads)`:
one paced quote pass (at most 15 metadata calls a second), the total checked against the cap before any
download, threaded downloads without re-quoting, each file written as `*.part` and renamed when complete
(a killed run no longer leaves a file that looks done), one locked ledger writer, retry with backoff on
`5xx`/timeouts and a longer sleep on `429`. `get()` is unchanged for single requests. Databento's rate-limit
page (read 2026-12-14 through a fetcher that summarised it) states 100 concurrent connections, 100
time-series requests a second, 20 metadata requests a second, and `429` with `Retry-After` when exceeded.
No `429` was seen at any thread count; 16 threads produced 4 `504`s in 188 requests (round 3: 5 in 713),
so per the spec the rest of the round ran at 8.

**S3.** All four compute steps together take 3.2 minutes, under the 5-minute bar, so nothing was changed.
The two analyses over 60 s were not profiled further for that reason.

**S4 (nothing changed).** `panel_dev.parquet` rebuilt with the round 4 `build_panel.py` (which now
tolerates the quote parts round 4 did not buy) has the same SHA-256 as round 3's file
(`6a704ce2...`). `r3a_night_shift/analysis.py --half dev` reproduces `P:letf y<=-3 F>med` 23.1 bp a
day, t 1.98 and `T:S60 top2 tstat` 14.7 bp, t 1.90; its `summary.json` and figures came out
byte-identical (no git diff). This run happened before the fresh blocks' fund bars were on disk.

**Single largest remaining cost: Databento's own latency**, about 1.2 to 2 s per quote and about 5 to 6 s
per download under load, which no thread count beat. Not ours to fix in code, except by asking for
fewer, larger requests (one request per block for prices already does this; the daily quote windows
cannot be merged without paying for the minutes in between).

## In plain words, for Isaac

A round like round 3 would now take about **25 to 30 minutes instead of 51**. The data part fell
from about 26 minutes to about 6. What is left is mostly the AI writing code and reports (about 20
minutes), which is the actual work, and about 4 minutes of computing. Round 4 itself bought about four
times as much data as round 3 in under 20 minutes of download time.
