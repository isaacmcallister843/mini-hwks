# Round 3 specs (design only; nothing here has been run)

Written 2026-12-13 (Pacific) by the design thread, from branch
`claude/project-thread-xacrsa` at commit `e5aa1ae` (round 2 results; engine
frozen at tag `engine-freeze-r2`, v0.4.0). Specs live on branch
`claude/project-thread-f2dn4j`.

**Read first, in this order:**
1. `docs/PROJECT_CONTEXT.md` (standing constraints; read-only; its six tests in
   section 1 are pass/fail checks in every spec below).
2. `experiments/DESIGN_LOG.md` (the research tree: alive, dead, parked, and why).
3. `experiments/ROUND2_REPORT.md` (what round 2 found).
4. This file, then the spec you are implementing.

## What this round is about

Round 2 left one lesson and one tool. The lesson: effects measured over
seconds or minutes are real but smaller than the cost of leaving (E2: 7 c at
two minutes, nothing at the close; R2-C: a 5 bp auction deviation against 4 bp
of costs). The tool: the opening and closing auctions. In an auction everyone
trades at one price at the same instant, so there is no speed race and no
spread to cross, and R2-C showed the mechanics work (every name-day had both
crosses; LOC and MOO orders are standard at IBKR).

So round 3 keeps the auctions as the way in and out and looks for **moves that
are 10 to 100 times larger than R2-C's 5 bp, on signals that are known minutes
to days in advance**:

| File | What | Slot | Data cap | My odds of a pass |
|---|---|---|---|---|
| [00_task0_auction_panel.md](00_task0_auction_panel.md) | Build one table of official opening and closing prices (plus two quotes a day) for 400 liquid Nasdaq stocks, March 2025 to November 2026. Shared by R3-A and R3-B | mandatory, first | $3.00 | n/a |
| [01_r3a_night_shift.md](01_r3a_night_shift.md) | R3-A: buy in the closing auction, sell in the opening auction, on the nights where the overnight move is predictable: after a forced-selling day (incl. stocks with leveraged ETFs) and in stocks whose gains keep arriving overnight | improvement on R2-C | $0.30 | about 10% |
| [02_r3b_morning_gap.md](02_r3b_morning_gap.md) | R3-B: buy in the opening auction the stocks that fell overnight for no market-wide reason, sell at that day's close or one to five days later | my choice | $0 beyond the panel | about 12% |
| [03_r3c_insider_clusters.md](03_r3c_insider_clusters.md) | R3-C: buy after several company insiders report buying their own stock within days of each other (public SEC filings), hold one to twelve weeks | dark horse | $1.50 | about 10% |

Round hard cap: **$5.50** (the coordinator's guide is about $6 a round; a
dollar or two over a per-experiment cap does not need Isaac's approval as long
as the round stays near $6, per his standing instruction; report it). Spend
before this round: about $13.35 (`data/spend_ledger.csv`). The odds are
judgment. The chance that at least one passes is roughly one in four.

## Order of work

1. **Task 0 and R3-C start together.** Task 0 builds the development half of
   the panel. R3-C does not use the panel and can run from the first minute.
2. **R3-A and R3-B start when the development panel is validated**, as two
   parallel processes. Give each experiment at most 3 worker processes and set
   `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` in
   workers. Downloads (`.venv-x64`) are I/O bound and can overlap with compute.
3. **The test half of the panel is bought once**, only after *both* R3-A and
   R3-B have either committed their `PREREG.md` or stopped at a gate. Neither
   experiment may read test rows before its own `PREREG.md` is committed.
4. Each experiment writes only inside its own folder:
   `experiments/r3_task0_panel/`, `experiments/r3a_night_shift/`,
   `experiments/r3b_morning_gap/`, `experiments/r3c_insider_clusters/`. Data
   goes under `data/r3/` (gitignored). `src/minihawks` stays frozen; none of
   these experiments needs it. Reuse round 2 code by importing it
   (`experiments/common/`, `experiments/r2c_close_auction/get_data.py` and
   `analysis.py` for the per-day request windows, the ET-to-UTC conversion and
   the `bbo-1m` reader).

## Rules for every experiment

**Stages and gates.** A later stage runs only if the earlier one passes its
gate. Stop conditions are binding. When a stop triggers, write the report for
what was run and stop; do not add variants to rescue it.

**Pre-registration through git.** Before any test-set file is downloaded or
read, commit `PREREG.md` in the experiment folder with the frozen
configuration, dates, names and pass rule, and record how many configurations
were tried on development data. Never tune on test data. If something forces a
deviation, say so in the report under "Deviations from the spec".

**R2-C's files are inside the test period** (June and September 2026). Task 0
may use them to check prices (is this source's open equal to the cross
print?). Nobody may compute a return, a signal or a P&L from them.

**Downloads.** Only through `experiments/common/dbget.py` (quotes with the free
`metadata.get_cost`, refuses above the cap, logs to `data/spend_ledger.csv`).
Print the quote before each purchase. If a quote is above what the spec
expects, shrink the request by the rule the spec gives; if the floor still
does not fit, do not buy: report the quote. Never print the API key. Free
public data (SEC files in R3-C) is not Databento spend, but log what was
fetched and from where in the report.

**Common notation (R3-A and R3-B).** For stock $i$ and trading day $t$:

* $C_{i,t}$ = official closing price (the Nasdaq closing cross), $O_{i,t}$ =
  official opening price (the opening cross).
* Overnight return $r^{N}_{i,t} = \log(O_{i,t}/C_{i,t-1})$; intraday return
  $r^{D}_{i,t} = \log(C_{i,t}/O_{i,t})$.
* $\bar r^{N}_t$, $\bar r^{D}_t$ = equal-weight means over the universe names
  valid that day. **Excess** return $e = r - \bar r$: what the stock did beyond
  the average stock. This is the edge measure. Round 2's lesson (R2-C) was that
  a long-only overnight number is mostly market drift; every headline number
  here is an excess return, with the plain long-only number beside it.
* **Break flag**: $|r^{N}_{i,t}| > 0.25$ or a missing price. Such a name-day is
  treated as missing in every signal and is not traded that day or the next
  (splits and the most extreme news; prices are not split-adjusted).
  Dividends are ignored; say so in the report.

**Cost model (auction round trip, per `docs/PROJECT_CONTEXT.md` section 4).**
Position value $V$, price $p$, shares $n = \lfloor V/p \rfloor$. Report each
component separately, never only a net number.

| Item | Base case | Sensitivity to report |
|---|---|---|
| Commission (IBKR Pro tiered), each order | $\min(\max(\$0.35,\ 0.0035\,n),\ 0.01\,V)$ | |
| Clearing, each order | $0.0002\,n$ | |
| Closing cross / opening cross fee | 0.16 c / 0.15 c per share (R2-C could not verify the 2026 figures; look again and cite) | doubled |
| Regulatory, on the sale | SEC $0.0000206 \times$ value; CAT $0.000003\,n$ per order | |
| Spread | none inside an auction; where an order crosses a quote (R3-C), the quote itself is the price | |
| Position size | $V = \$2{,}500$ (Isaac's capital is a few thousand USD) | $1,000 and $5,000 |

At $V = \$2{,}500$ and a $50 stock this is about 3.7 bp a round trip, so the
context file's cost test (gross edge at least 3x cost) needs **about 12 bp of
gross excess return per trade**.

**Two books in every experiment.**
* *Research book*: every name the rule selects, equal-weighted. This is where
  the statistics are done (it has the most observations).
* *Retail book*: what Isaac could run. Capital $5,000, at most 2 positions of
  $2,500 at a time (R3-C: 3 of $1,650), names chosen by the rule's own ranking
  *before* the outcome is known. Report its equity curve, its return over the
  window, the share of positive weeks and the worst week. A rule that only
  works spread over 40 names a day is not a pass.

**Statistics.** The unit of evidence is the day (the mean excess return of
that day's trades); t-statistics are clustered by day (R3-C: by entry month).
For holds longer than a day use the daily return of the book of open positions
with Newey-West standard errors, lag = holding days. Always report mean,
median, share of positive days, worst day, and the count of configurations
examined. Give P&L in bp of the position and in dollars for the retail book.

**The six context tests.** Each report ends with this table filled in:

| Test (`PROJECT_CONTEXT.md` section 1) | Result | Evidence |
|---|---|---|
| Latency: survives a 0.5 s to 2 s delay | pass/fail | number |
| Cost: gross edge per trade at least 3x all-in round-trip cost | pass/fail | number |
| Exit: scored with an explicit exit, not a mid markout | pass/fail | which exit |
| Robustness: holds in separate months / regimes | pass/fail | per-window numbers |
| Executable through the IBKR API on US products | pass/fail | order types, orders per day, data lines, cutoffs |
| Account: works with no leverage, no options, a few thousand USD | pass/fail | cash or unleveraged margin; day trades per week; settlement |

**Reports.** Each experiment writes `report/REPORT.md` (bottom line first,
terms defined on first use, figures in `report/figs/`, components of P&L shown
separately, negative results stated plainly) and `report/summary.json` with the
numbers named in its spec's "What I want back" section. End the round with
`experiments/ROUND3_REPORT.md` and `experiments/round3_results.json` in the
shape of the round 2 files, and rebuild the HTML site with
`experiments/build_reports_html.py`. Commit and push, then tell the
coordinator the branch, the report paths and the spend.

**What the design thread needs from the round.** Beyond the tables and plots
each spec lists, three things stated plainly in each report: (1) which gate or
stop was hit and the number that decided it; (2) the single most surprising
thing in the data; (3) what you would test next if it were your money.

## Data already on disk (reuse before buying)

Everything in the round 2 README's table still holds. Added in round 2:

| Path | Content |
|---|---|
| `data/r2c/{imbalance,close_trades,open_trades,close_bbo,open_bbo,ohlcv1d}/` | 80 + 10 Nasdaq-listed names, 20 days from 2026-06-01 and 20 days from 2026-09-08: closing and opening cross prints, 1-minute quotes around both, imbalance messages. **Price checks only this round** |
| `experiments/r2c_close_auction/results/{dev,test}_namedays.csv` | One row per name-day with the identified cross prices |
| `data/r2b/` | Daily bars for 35 share-class pairs, March 2025 to October 2026 |
| `data/e3/spy_ohlcv1m.csv.gz` | SPY 1-minute bars including pre-market, January 2019 to November 2026 (UTC timestamps) |
| `experiments/e2_pond/results/prefilter.csv` | 4,151 Nasdaq-traded symbols with March 2025 price, Nasdaq dollar volume, listing venue, category and median spread. The universe for Task 0 comes from here |

Unit prices seen so far (use them to sanity-check quotes): daily bars about
$1.5 per million rows; `bbo-1m` about $0.4 per million rows; `trades` about
$5.6 per GB (ten seconds after the open for 90 mid-liquidity names cost $0.02
a day, far too much for a 400-name panel); `imbalance` about $0.00065 per
symbol-day whatever the window.
