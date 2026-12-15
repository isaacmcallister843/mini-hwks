# Round 5 specs (design only; nothing here has been run)

Written 2026-12-14 by the design thread, from branch
`claude/project-thread-vqskhy` at commit `329e767` (round 4 results). Specs
live on branch `claude/project-thread-ei4f4e`.

**Read first, in this order:**
1. `docs/PROJECT_CONTEXT.md` (standing constraints; read-only; its six tests in
   section 1 are pass/fail checks in every spec below).
2. `experiments/DESIGN_LOG.md` (the research tree, the step back, and why
   these three).
3. `experiments/ROUND4_REPORT.md`.
4. This file, then the spec you are implementing.

## What this round is about

Round 4 left nothing alive. Eleven ideas are dead, and they share a cause:
each looked for a mispricing in single stocks worth a few basis points (bp,
0.01%), against noise fifty times larger and costs of about 4 bp. The step
back in the design log sorts what is left by who would be paying us. One
kind needs nobody's permission and has not been tried: **trades that large
funds must make by rule, at the level of the whole index, on a daily
clock.** A pension fund that must sell stocks after they rise, an index fund
that must buy longer bonds on the last day of the month, a leveraged seller
that must cut in a panic. The instruments are the most liquid ETFs there are
(spread about 1 cent), the order is one market-on-close order a day at most,
the published effects are 15 to 25 bp a trade, and free official data goes
back decades, so the tests have power that 598 days of single stocks never
had.

| File | What | Slot | Data cap | My odds of a pass |
|---|---|---|---|---|
| [00_task0_daily_library.md](00_task0_daily_library.md) | Free daily histories, ETF bars for the test years, one shared harness for once-a-day rules | mandatory, first | $1.90 | n/a |
| [01_r5a_index_reversal.md](01_r5a_index_reversal.md) | R5-A: hold the index ETF for a day after a week-weighted fall of 1% or more | best-supported next idea (nothing survived round 4) | $0.10 | about 15% |
| [02_r5b_month_end_treasuries.md](02_r5b_month_end_treasuries.md) | R5-B: hold a Treasury ETF only over the last three or five trading days of each month | my choice | $0.10 | about 15% |
| [03_r5c_rebalancing_pressure.md](03_r5c_rebalancing_pressure.md) | R5-C: hold the index ETF on days when 60/40 funds must buy stocks | dark horse (a 2025 paper) | $0.10 | about 12% |

Round hard cap: **$3.00** (a dollar over a per-experiment cap needs no
approval, per Isaac's standing instruction; report it). Ledger before this
round: $15.65. The odds are judgment. They are low because the test periods
are short (8 years, 8 years, 3.7 years) and the bars are meant to be hard to
clear by luck.

**A pass here means "a candidate for paper trading in round 6", not "proven".**
Each spec says what a pass would be worth in dollars a year on a $2,500
sleeve. The numbers are small (tens to low hundreds of dollars). That is the
honest scale of this account.

## If `SEC_USER_AGENT` is set when the round starts

Then also run **R3-C** (insider purchase clusters) exactly as specified in
`experiments/round3/specs/03_r3c_insider_clusters.md`, as a fourth
experiment after the three below, cap $1.50 (round cap becomes $4.50). If it
is not set, do nothing about it and say so in one line of the round report.

## Order of work (one thread, one laptop)

The three experiments look at overlapping years of the same market, so the
order below is binding. It keeps each test period unread until every
pre-registration that covers it is committed.

1. **Task 0** (data and harness). Task 0 may check coverage, prices and the
   harness; it computes no rule's return on any test period.
2. **R5-A development** (rows to 2018-12-31 only) → commit R5-A `PREREG.md`.
3. **R5-B development** (rows to 2018-12-31 only) → commit R5-B `PREREG.md`.
4. **R5-C development** (rows to 2023-03-17 only; it may now read 2019 to
   March 2023 because R5-A's and R5-B's rules are frozen) → commit R5-C
   `PREREG.md`.
5. **The three tests**, in any order.

If an experiment stops at a development gate it commits no `PREREG.md`; the
others carry on. Compute is trivial this round (daily data); no worker
processes are needed.

## Who may read which rows

| Rows | R5-A | R5-B | R5-C |
|---|---|---|---|
| to 2018-12-31 | development | development | development |
| 2019-01-02 to 2023-03-17 | **test** (after its PREREG) | **test** (after its PREREG) | development, only after the R5-A and R5-B PREREGs are committed |
| 2023-03-20 to 2026-11-25 | **test** | **test** | **test** (after its PREREG) |

SPY minute bars for 2019 to 2026 are on disk from E3, and SPY hourly bars
from R4-B. Neither round computed a daily reversal, a month-end or a
rebalancing statistic from them, so the periods count as unread for these
hypotheses. The designer knows the broad history of 2019 to 2026 (March
2020, 2022, April 2025); that is why every rule and threshold below is fixed
from the papers or from pre-2019 data.

## Rules for every experiment

Unchanged from round 3 (`experiments/round3/specs/README.md`, "Rules for
every experiment"): binding stages and gates; pre-registration through git
before test rows are read; Databento only through
`experiments/common/dbget.py` with a free quote first; P&L components shown
separately; the six-test table at the end of each report; never print the
API key. Free public data is not Databento spend, but log the URL and the
time fetched, and send no personal details in any request (a generic client
name only). If a free source asks for a key, a login or a captcha, do not
work around it: use the fallback the spec names.

What is different for index rules:

* **The unit of evidence is the day** (R5-A, R5-C) or **the month** (R5-B).
  t-statistics on daily series use Newey-West standard errors with 10 lags.
* **The benchmark is not "zero".** A rule that holds the stock index on some
  days earns the stock market's ordinary return on those days. Every equity
  result is reported three ways: plain; as **alpha** (the intercept of a
  regression of the rule's daily excess return on the market's daily excess
  return, annualised); and against a **placebo** (the same on/off pattern
  shifted in time, which keeps the number of invested days and breaks their
  timing).
* **Cost model.** One order per change of position, filled at the official
  close (market-on-close). Research sleeve $V = \$10{,}000$ at a flat **2 bp
  a side**. Retail sleeve $V = \$2{,}500$: commission
  $\min(\max(\$0.35,\ 0.0035\,n),\ 0.01\,V)$, clearing $0.0002\,n$, SEC fee
  on sales, plus **1 bp a side** for the closing auction. At SPY's price
  that is about 2.5 bp a side, 5 bp a round trip, so the context file's cost
  test needs **about 15 bp gross per round trip**. Report costs doubled as a
  sensitivity.
* **Cash earns nothing in the scored version.** Beside it, report the same
  rule with idle days in a Treasury-bill ETF (`SGOV`, or `BIL` before May
  2020), ignoring settlement, as information only.
* **Timing.** A signal that uses today's close cannot be traded at today's
  close. Three versions, named the same way in every spec: **L0** = signal
  from the close, traded at that same close (an upper bound; the only
  version possible before 2019); **L15** = signal from the 15:50 price,
  traded at the close (the scored version in every test period); **L1** =
  signal from the close, traded at the next close (a lower bound).
* **Shorter reports**, as in round 4: `report/REPORT.md` at most about 150
  lines, bottom line first, terms defined on first use, only the figures the
  spec lists, the six-test table, and the three closing items (which gate
  decided it and the number; the most surprising thing; what you would test
  next with your own money). `report/summary.json` carries the numbers.
* **No rescue variants.** The variants are listed in each spec. Count the
  configurations you examined and print the count.

End the round with `experiments/ROUND5_REPORT.md` and
`experiments/round5_results.json` in the shape of the round 4 files, rebuild
the HTML site with `experiments/build_reports_html.py`, commit and push,
then tell the coordinator the branch, the report paths and the spend.

## The six context tests, at design time

Each report fills in the standard table from its own numbers. This is what
the designs expect, so a surprise is easy to spot.

| Test (`PROJECT_CONTEXT.md` section 1) | R5-A index reversal | R5-B month-end Treasuries | R5-C rebalancing |
|---|---|---|---|
| Latency: survives 0.5 to 2 s | yes by construction: the signal is read at 15:50 and the order fills at 16:00; L1 shows a full day's delay | yes: the dates are known a year ahead | as R5-A |
| Cost: gross ≥ 3x round trip | about 15 to 20 bp against 5 bp at the 1% threshold; it is a gate | 17 bp (IEF) or about 40 bp (TLT) against 5 bp, if the paper holds; it is a gate | about 16 bp per standard deviation of signal; it is a gate |
| Exit: explicit, not a mid markout | market-on-close in, market-on-close out, official closing prices | the same | the same |
| Robustness: months and regimes | five-year blocks, crisis months removed, two indexes, eight test years | five-year blocks from 1972, two ETFs, 94 test months | five blocks, crisis months removed, 3.7 test years (thin; said so) |
| Executable via the IBKR API, US products | one MOC order a day in SPY or QQQ; one snapshot quote | two MOC orders a month in IEF or TLT; no data | one MOC order a day in SPY; two snapshot quotes |
| Account: no leverage, no options, a few thousand USD | cash account; one $2,500 sleeve; no day trades | cash account; $2,500 for 3 to 5 days a month | cash account; one $2,500 sleeve; no day trades |

## Data already on disk (reuse before buying)

| Path | Content |
|---|---|
| `data/e3/spy_ohlcv1m.csv.gz` | SPY 1-minute bars (Nasdaq prints), 2019-01-02 to 2026-11-30 |
| `data/r4/svxy/SPY_ohlcv1h_2018-05-01_2026-11-28.*` | SPY hourly bars from May 2018 |
| `data/r4/svxy/eqsum_ohlcv1d_2024-07-02_2026-11-28.*` | official daily bars for SPY and SVXY from July 2024 |
| `data/r4/free/{VIXCLS,VXVCLS,DTB3}.csv` | VIX, VIX3M and the 3-month bill rate from FRED, fetched in round 4 |
| `experiments/r4b_volatility_carry/` | R4-B's code for Newey-West alpha, drawdown and the shift placebo; reuse it in the harness |

Unit prices seen so far: daily bars about $1.5 per million rows; SPY
1-minute bars for eight years cost $0.94.
