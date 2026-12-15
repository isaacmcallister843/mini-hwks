# Round 6 specs (design only; nothing here has been run)

Written 2026-12-14 by the design thread, on branch
`claude/project-thread-ei4f4e`, which was first fast-forwarded to the round
5 results (`claude/project-thread-qgekr1`, commit `ecc204c`). **This is the
last implementation round.** After it the design thread writes the final
report, so every report this round should be written to be quoted.

**Read first, in this order:**
1. `docs/PROJECT_CONTEXT.md` (standing constraints; read-only; its six tests
   in section 1 are pass/fail checks in every spec below).
2. `experiments/DESIGN_LOG.md` (the tree after round 5, what R5-B's pass does
   and does not show, and the answer to the scoring question from R5-A).
3. `experiments/ROUND5_REPORT.md`.
4. This file, then the spec you are implementing.

## What this round is about

Round 5 produced the first pass in five rounds: hold the Treasury ETF IEF
over the last five trading days of each month (R5-B, +19.0 bp a month over
bills after costs, t 2.39 on 94 unread months). It is one test of one small
effect, about $71 a year on a $2,500 sleeve. Round 6 does three things:

1. **Lean on the pass from sides it has not been leaned on** (other
   countries, the mechanism, other bond funds) and hand Isaac what he needs
   to run it: R6-A. The frozen rule is not changed.
2. **Look for a second sleeve that uses the cash on other days**: the turn
   of the month in stocks, the oldest calendar rule there is, with the fair
   yardstick: R6-B.
3. **Test the one trade where being small is the advantage**: closed-end
   fund discounts: R6-C. It depends on finding a history of fund values.

| File | What | Slot | Data cap | My odds |
|---|---|---|---|---|
| [00_task0.md](00_task0.md) | Yardstick, foreign yield curves, bond ETF closes, R5-A's closing numbers | mandatory, first | $0.30 | n/a |
| [01_r6a_month_end_abroad.md](01_r6a_month_end_abroad.md) | R6-A: the month-end bid in four other countries, why it exists, and the run kit | improvement on the survivor | $0.50 | about 35% that the foreign replication passes |
| [02_r6b_turn_of_month.md](02_r6b_turn_of_month.md) | R6-B: hold SPY over the last trading day of the month and the first three of the next | my choice | $0.10 | about 10% |
| [03_r6c_closed_end_discounts.md](03_r6c_closed_end_discounts.md) | R6-C: buy closed-end funds at unusually wide discounts | dark horse | $2.00 | about 8% (data about 55%, then about 15%) |

Round hard cap: **$4.00** (a dollar over a per-experiment cap needs no
approval, per Isaac's standing instruction; report it). Ledger before this
round: $16.94 of $35. Do not spend to use the budget up.

**A pass in R6-B or R6-C means "a candidate for paper trading", not
"proven".** R6-A's replication cannot un-pass R5-B; it decides how the
final report describes it.

## Two things that need Isaac, neither of which blocks the round

* **R6-C's data.** If no fund sponsor's own site yields a NAV history, the
  only source is CEFConnect, a public site run by Nuveen with Morningstar
  data, whose terms speak of personal, non-commercial use. The implementer
  uses it **only if Isaac has said yes in the project** (the coordinator
  will pass the answer on). No answer means no.
* **`SEC_USER_AGENT`.** If it is set when the round starts, also run R3-C
  (insider purchase clusters) exactly as specified in
  `experiments/round3/specs/03_r3c_insider_clusters.md`, as a fourth
  experiment, cap $1.50 (round cap becomes $5.50). If not, one line in the
  round report.

## Order of work (one thread, one laptop)

1. **Task 0**: downloads and the R5-A closing numbers. It computes no
   month-end or turn-of-month statistic on any new series.
2. **R6-A stage K (the kit)** first, because the first live window opens at
   the close of 2026-12-23. Then commit R6-A's `PREREG.md`, then A1 to A4.
3. **R6-B**: development (rows to 2018-12-31) → `PREREG.md` → test.
4. **R6-C**: C0 (data) → development (rows to 2018-12-31) → `PREREG.md` →
   test. If C0 stops, write the two paragraphs it asks for and move on.

Compute is trivial (daily data). No worker processes.

## Who may read which rows

| Rows | R6-A | R6-B | R6-C |
|---|---|---|---|
| foreign yield curves, any year | after R6-A's PREREG | not used | not used |
| US market and Treasury returns to 2018-12-31 | descriptive tables | development | not used |
| SPY, QQQ, IEF and other ETF rows, 2019 on | descriptive tables (IEF's test rows were read in R5-B; say so beside each table) | **test**, after its PREREG | not used |
| closed-end fund rows to 2018-12-31 | | | development |
| closed-end fund rows, 2019 on | | | **test**, after its PREREG |

R5-A's information run and R5-C read SPY's 2019 to 2026 daily returns
conditional on their own signals. No turn-of-month statistic has been
computed on them. The designer knows the broad history of those years,
which is why R6-B's rule has no free choice at all.

## Rules for every experiment

Unchanged from round 5 (`experiments/round5/specs/README.md`, "Rules for
every experiment"), with these changes:

* **The yardstick.** Alpha is computed with idle cash earning the bill
  rate: `timing.run(pos, ret, costs, rf=rf, idle=rf)`, then `timing.stats`.
  The "cash earns nothing" version is dropped; it charged an idle rule the
  bill rate and that was my mistake in round 5. Alpha stays the judge of
  any rule that holds stocks: it asks whether the rule beat holding the
  same average market risk all year. "On minus off" and the placebo rank
  are reported beside it and cannot replace it (design log, "The scoring
  question").
* **The unit of evidence** is the month in R6-A and R6-B (plain t across
  months, or Newey-West with 3 lags where a spec says so) and the trade,
  clustered by entry month, in R6-C.
* **Cost model.** As round 5: research 2 bp a side on $10,000; retail
  $2,500 sleeve with `timing.retail_cost`. R6-C has its own (thin funds).
* **No order is placed anywhere, on any account, paper or live, and nobody
  logs in to a broker.** R6-A's kit is built and tested against a mock. If
  a broker page asks for a login, stop.
* Free sources: a generic client name, no personal details, log URL and
  time in `data/r6/free/fetched_utc.txt`. If a source asks for a key, a
  login or a captcha, or returns a "blocked" page, do not work around it;
  use the fallback the spec names.
* **No rescue variants.** Count the configurations examined and print the
  count. Reports at most about 150 lines, bottom line first, terms defined
  on first use, the six-test table, and the three closing items.

End the round with `experiments/ROUND6_REPORT.md` and
`experiments/round6_results.json` in the shape of the round 5 files, rebuild
the HTML site with `experiments/build_reports_html.py`, commit and push,
then tell the coordinator the branch, the report paths and the spend.

For the final report I will also need, in `ROUND6_REPORT.md`: one table of
**every experiment of all six rounds** (name, one-line question, verdict,
the number that decided it), built from the six `roundN_results.json`
files, and the total spend by round.

## The six context tests, at design time

| Test (`PROJECT_CONTEXT.md` section 1) | R5-B as run in R6-A's kit | R6-B turn of the month | R6-C closed-end discounts |
|---|---|---|---|
| Latency: survives 0.5 to 2 s | yes: dates known a year ahead | the same | yes: decided in the evening, filled at the next close |
| Cost: gross ≥ 3x round trip | 28.6 bp against about 5 bp (round 5) | needs about 15 bp beyond the ordinary four-day return; it is a gate | needs about 60 bp against about 20 bp; it is a gate |
| Exit: explicit, not a mid markout | MOC in, MOC out | the same | MOC in, MOC out, official closes |
| Robustness: months and regimes | adds four countries and ten funds | 93 years of development, 13 of them after the second paper, 94 test windows | development to 2018 with 2008 and 2013, eight test years with 2020 and 2022 |
| Executable via the IBKR API, US products | two MOC orders a month in IEF; no data | two MOC orders a month in SPY; no data | one look at fund values each evening; a few MOC orders a month in NYSE-listed funds |
| Account: no leverage, no options, a few thousand USD | cash; $2,500 for 5 days a month | cash; a second $2,500 sleeve for 4 days a month | cash; $2,500 in up to three funds. The funds themselves borrow (flag for Isaac). Holding periods run to 12 weeks, longer than the brief's "weeks" |

## Data already on disk (reuse before buying)

| Path | Content |
|---|---|
| `data/r5/daily.parquet` | 1961-06-14 to 2026-11-25: `mkt`, `rf` (to 2026-10-30), Fed zero-coupon yields and `tsy5/10/20`, closes and total returns for SPY, QQQ, IEF, TLT, BIL, 15:50 prices, `vix`, `dtb3`, `eom_k`, `early_close` |
| `data/r5/free/ff3_daily.zip` | French daily market return and bill rate from 1926-07-01 |
| `data/r5/free/{ief,tlt}_page.html`, `distributions.csv` | iShares pages with embedded distribution tables, and the parsed table |
| `data/r5/db/xnas_statistics_QQQ_IEF_TLT_*.dbn.zst` | Nasdaq closing cross for three ETFs, May 2018 on |
| `experiments/common/timing.py` | `run`, `stats`, `placebo`, `blocks`, `components`, `retail_cost`, `ols_nw`, `nw_mean` |
| `experiments/r5b_month_end_treasuries/analysis.py` | window returns, inside-minus-outside, the shift test |

Unit prices seen: Nasdaq closing cross about $0.0015 per symbol-year;
official daily bars about $0.001 per symbol-year; one-minute bars about
$0.13 per symbol-year.
