# Round 4 specs (design only; nothing here has been run)

Written 2026-12-13 (Pacific) by the design thread, from branch
`claude/project-thread-iczhos` at commit `1968dff` (round 3 results; engine
frozen at tag `engine-freeze-r2`, v0.4.0). Specs live on branch
`claude/project-thread-pnysk9`.

**Read first, in this order:**
1. `docs/PROJECT_CONTEXT.md` (standing constraints; read-only; its six tests in
   section 1 are pass/fail checks in every spec below).
2. `experiments/DESIGN_LOG.md` (the research tree: alive, dead, parked, and why).
3. `experiments/ROUND3_REPORT.md` and `experiments/r3a_night_shift/report/REPORT.md`.
4. This file, then the spec you are implementing.

## What this round is about

Round 3 produced no pass and one near miss. Buying at the close and selling
at the next open made money on two kinds of night (after a fall in a stock
that has leveraged ETFs; in stocks whose gains habitually arrive overnight),
with t-statistics of 1.98 and 1.90 against a required 2. A t of 1.98 picked
as the best of 14 rules is not evidence, and adjusting the rule until it
clears 2 would be worse than stopping. So this round does three different
things:

| File | What | Slot | Data cap | My odds of a pass |
|---|---|---|---|---|
| [00_task0_speed_and_blocks.md](00_task0_speed_and_blocks.md) | Make the round faster (Isaac's request), then extend the price panel to two blocks of nights nobody has looked at | mandatory, first | $1.80 | n/a |
| [01_r4a_night_shift_replication.md](01_r4a_night_shift_replication.md) | R4-A: the two near-miss rules, frozen exactly as they were, tested once on the fresh blocks | improvement on R3-A | $0.20 | about 18% (either rule) |
| [02_r4b_volatility_carry.md](02_r4b_volatility_carry.md) | R4-B: hold a short-volatility ETF only while the VIX term structure slopes upward, else cash; one decision a day from free public numbers | my choice | $0.25 | about 12% |
| [03_r4c_aftershocks.md](03_r4c_aftershocks.md) | R4-C: a Hawkes (aftershock) model of price shocks spreading between related stocks over hours and days, against simple baselines, traded through the closing auction | dark horse; the slow-clock Hawkes test Isaac asked for | $1.70 | about 6% tradable; high that it answers the Hawkes question |

Round hard cap: **$4.00** (the guide is about $7 a round; a dollar or two over
a per-experiment cap needs no approval, per Isaac's standing instruction;
report it). Ledger total before this round: $13.20. The odds are judgment.

## Order of work (one thread, one laptop)

Isaac decided on 2026-12-14 that all implementation runs in one thread on the
laptop, without parallel threads competing for cores. Within the thread:

1. **Task 0 part S** (speed), at most 45 minutes of work.
2. **Commit `experiments/r4a_night_shift_replication/PREREG.md`** (its full
   text is in the R4-A spec) *before* any file of the fresh blocks is opened
   by analysis code.
3. **All downloads in one go** with the new downloader: Task 0 part D (the two
   blocks), R4-A's fund bars, R4-B's two symbols, R4-C's development hourly
   bars. Downloads are I/O bound and can overlap with step 4.
4. **R4-B**, then **R4-A**, then **R4-C** (smallest compute first; R4-C is the
   only one with real compute). At most two experiments computing at once, at
   most 3 worker processes each, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
   `OPENBLAS_NUM_THREADS=1` in workers.
5. R4-C's forward hourly bars are bought only if R4-C commits its own
   `PREREG.md`.
6. Each experiment writes only inside its own folder
   (`experiments/r4_task0/`, `experiments/r4a_night_shift_replication/`,
   `experiments/r4b_volatility_carry/`, `experiments/r4c_aftershocks/`). Data
   under `data/r3/panel/` (panel blocks) and `data/r4/` (gitignored).
   `src/minihawks` stays frozen; R4-C imports it and does not edit it.

## Who may read which rows

| Rows | R4-A | R4-B | R4-C |
|---|---|---|---|
| Development block, 2025-03-17 to 2026-02-27 (already used in round 3) | reproduction check only | n/a | all development work |
| Backward block, 2024-07-01 to 2025-03-14 | **test** (after its PREREG) | n/a | daily returns for peer lists only, after R4-A's PREREG is committed |
| Forward block, 2026-03-02 to 2026-11-25 | **test** (after its PREREG) | n/a | **test** (after its own PREREG) |

Task 0 may check the fresh blocks for coverage and for the adding-up identity
only. Nobody computes a mean return, a signal or a P&L from a fresh block
before the PREREG that covers it is committed. R2-C's files sit inside the
forward block; they stay price-check-only.

## Rules for every experiment

Unchanged from round 3 (`experiments/round3/specs/README.md`, sections "Rules
for every experiment", "Common notation", "Cost model", "Two books",
"Statistics", "The six context tests"): binding stages and gates;
pre-registration through git before test data is read; downloads only through
`experiments/common/dbget.py` with a free quote first; excess returns over the
equal-weight universe mean as the edge measure with the plain number beside
it; the $2,500 auction round trip (about 4 bp, so the cost test needs about
12 bp gross); a research book and a retail book; the day as the unit of
evidence; the six-test table at the end of each report. Never print the API
key. Free public data is not Databento spend, but log what was fetched, from
where and when, and send no personal details in any request (a generic client
name only).

Two changes this round:

* **Shorter reports.** Round 3's reports were good and long. This round each
  `report/REPORT.md` is at most about 150 lines: bottom line first, terms
  defined on first use, the figures the spec lists and no others, components
  of P&L shown separately, the six-test table, and the three closing items
  (which gate or stop was hit and the number that decided it; the most
  surprising thing in the data; what you would test next if it were your
  money). `report/summary.json` carries the numbers.
* **No rescue variants, more strictly than before.** R4-A is a replication:
  any change to its rules, however sensible, voids it.

End the round with `experiments/ROUND4_REPORT.md` and
`experiments/round4_results.json` in the shape of the round 3 files, rebuild
the HTML site with `experiments/build_reports_html.py`, commit and push, then
tell the coordinator the branch, the report paths and the spend.

## Data already on disk (reuse before buying)

Everything in the round 2 and round 3 READMEs still holds. Added in round 3:

| Path | Content |
|---|---|
| `data/r3/panel/panel_dev.parquet` | 400 Nasdaq-listed stocks x 237 days, 2025-03-17 to 2026-02-27: official open and close, quotes at 09:25, 09:27 and 15:50, pre-market volume (`experiments/r3_task0_panel/panel_schema.md`) |
| `data/r3/panel/dev/{bbo_open,bbo_close,pm_1h}/`, `s1_*`, `s4_*` | the raw files behind it |
| `data/r3/letf/` | daily bars of 109 leveraged single-stock ETFs over the development block |
| `experiments/r3a_night_shift/letf_list.csv` | 193 funds on 77 universe stocks (ticker, underlying, leverage), from the Nasdaq Trader symbol directory as of December 2026 |
| `experiments/r3_task0_panel/results/quote_test_400.json` | the forward block's quote: prices $0.30, 15:50 quotes $0.45, 09:27 quotes $0.12, pre-market hour $0.07 |
| `data/e3/spy_ohlcv1m.csv.gz` | SPY 1-minute bars, January 2019 to November 2026 |

Unit prices seen so far: daily bars about $1.5 per million rows; `bbo-1m`
about $0.4 per million rows; one hourly bar for 400 names over 237 days cost
$0.09 (many names have no trade between 08:00 and 09:00, so regular-hours
bars may cost up to twice that per bar); `XNAS.ITCH` `statistics` $0.21 for
400 names over 237 days.
