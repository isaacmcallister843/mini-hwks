# Round 2 specs (design only; nothing here has been run)

Written 2026-12-13 (Pacific) by the design thread, from branch
`claude/project-thread-p54tc1` at commit `8b66a8d`. Specs live on branch
`claude/project-thread-h67dno`.

**Read first, in this order:**
1. `docs/PROJECT_CONTEXT.md` (standing constraints; read-only; its five tests in
   section 1 are pass/fail checks in every spec below).
2. `experiments/DESIGN_LOG.md` (the research tree: alive, dead, parked, and why).
3. This file, then the spec you are implementing.

| File | What | Slot | Data cap | My odds of a pass |
|---|---|---|---|---|
| [00_task0_hawkes_speedup.md](00_task0_hawkes_speedup.md) | Make Hawkes fitting fast, cache it, then freeze the engine | mandatory, first | $0 | n/a |
| [01_r2a_pond_inventory.md](01_r2a_pond_inventory.md) | R2-A: does the wide spread in thin names pay for *holding* the shares? Fill audit, long-horizon markouts, inventory simulation, three later windows | improvement on E2 | $2.00 | about 8% |
| [02_r2b_twin_classes.md](02_r2b_twin_classes.md) | R2-B: quote the thin share class of a company that has two classes, priced off the liquid class and hedged with it | my choice | $2.00 | about 8% |
| [03_r2c_close_auction.md](03_r2c_close_auction.md) | R2-C: supply liquidity in the closing auction, hold overnight, sell in the opening auction | dark horse | $2.50 | about 12% |

Round hard cap: **$6.50**. Spend before this round: about $9.67 (D1 $1.45 +
round 1 $8.22, `data/spend_ledger.csv`). The odds are judgment. No single
experiment is more likely than not to pass; the chance that at least one
passes is roughly one in four.

## Order of work

1. **Task 0 alone, first.** It edits `src/minihawks`. Nothing else runs until
   it is committed and tagged `engine-freeze-r2`.
2. **R2-A, R2-B, R2-C as three parallel processes** in one thread. The laptop
   has 12 logical cores: give each experiment at most 3 worker processes and set
   `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` in workers.
   Downloads (`.venv-x64`) are I/O bound and can overlap with compute.
3. After the freeze, experiments write only inside their own folder:
   `experiments/r2a_pond_inventory/`, `experiments/r2b_twin_classes/`,
   `experiments/r2c_close_auction/` (Task 0: `experiments/r2_task0_engine/`).
   Reuse round 1 code by importing it (`experiments/e2_pond/...`,
   `experiments/e1_quote_depth/e1lib.py`, `experiments/common/`), not by editing
   it. A bug found in `src/minihawks` after the freeze is fixed only with a new
   test and a line in that experiment's report.

## Rules for every experiment

**Stages and gates.** A later stage runs only if the earlier one passes its
gate. Stop conditions are binding. When a stop triggers, write the report for
what was run and stop; do not add variants to rescue it.

**Pre-registration through git.** Before any test-set file is downloaded or
read, commit `PREREG.md` in the experiment folder with the frozen
configuration, dates, names and pass rule, and record how many configurations
were tried on development data. Never tune on test data. If something forces a
deviation, say so in the report under "Deviations from the spec".

**Downloads.** Only through `experiments/common/dbget.py` (`get` quotes with the
free `metadata.get_cost`, refuses above the cap, logs to
`data/spend_ledger.csv`). Print the quote before each purchase. If a quote is
above what the spec expects, shrink the request by the rule the spec gives; if
the floor still does not fit, do not buy: report the quote. Never print the API
key. Add `data/cache/` to `.gitignore` if it is not covered.

**Cost model (all experiments, per `docs/PROJECT_CONTEXT.md` section 4).**
Report every component separately, never only a net number.

| Item | Base case | Sensitivity to report |
|---|---|---|
| Commission (IBKR Pro tiered) | 0.35 c/share, **minimum $0.35 per order**, max 1% of value | minimum charged per fill (pessimistic) and per order-day (base) |
| Clearing | 0.02 c/share | |
| Adding liquidity on Nasdaq (passive fill) | rebate 0.20 c/share (unconfirmed) | rebate 0 |
| Taking liquidity | fee 0.30 c/share | |
| Closing / opening cross | look up Nasdaq's current price list (Equity 7, Section 118) and IBKR's pass-through, cite the page in the report; if it cannot be verified use 0.16 c (close) and 0.15 c (open) per share | double it |
| Regulatory | SEC fee on sales and FINRA CAT per the context file | |
| Short borrow | 3%/year on short thin-name positions where a variant shorts | variant without shorts |

**Statistics.** The unit of evidence is the name-day (or pair-day, or
portfolio-day). t-statistics are clustered by day. Always report mean, median,
share of positive days, worst day, and the count of configurations examined.
Give P&L in dollars and also in basis points (bp, 0.01%) of the capital the
position limit ties up, so names with different prices can be pooled.

**The five context tests.** Each report ends with this table filled in:

| Test (`PROJECT_CONTEXT.md` section 1) | Result | Evidence |
|---|---|---|
| Latency: survives 0.5 s and 2 s delay | pass/fail | number |
| Cost: gross edge per trade at least 3x all-in round-trip cost | pass/fail | number |
| Exit: scored with an explicit exit, not a mid markout | pass/fail | which exit |
| Robustness: holds in separate months | pass/fail | per-window numbers |
| Executable through the IBKR API on US products | pass/fail | order types, messages per day, data lines, capital |

**Reports.** Each experiment writes `report/REPORT.md` (bottom line first,
terms defined on first use, figures in `report/figs/`, components of P&L shown
separately, negative results stated plainly) and `report/summary.json` with the
numbers named in its spec's "What I want back" section. End the round with
`experiments/ROUND2_REPORT.md` and `experiments/round2_results.json` in the
shape of the round 1 files, and rebuild the HTML site with
`experiments/build_reports_html.py`. Commit and push, then tell the
coordinator the branch, the report paths and the spend.

**What the design thread needs from the round.** For each experiment the spec
lists exact tables and plots. Beyond those, I need three things stated
plainly in each report: (1) which gate or stop was hit and the number that
decided it; (2) the single most surprising thing in the data; (3) what you
would test next if it were your money.

## Data already on disk (reuse before buying)

| Path | Content |
|---|---|
| `data/mbo/XNAS.ITCH/<SYM>/` | Nasdaq order-by-order (MBO). 8 mid-caps ATAT VITL ZLAB DRS WSBC SRRK CRNX FORM, 3 to 21 Mar 2025 (15 days). 8 thin names DJCO QVCGP DHIL OBT BFC PLPC UTF BHFAL, 17 to 28 Mar 2025 (10 days) |
| `data/e1cache/<SYM>/` | Prepared days (events, timeline, prints) for those 16 names |
| `data/e2/nbbo/` | Best bid/offer (mbp-1) from 15 other venues for the 8 thin names, 17 to 28 Mar 2025 |
| `data/e2/screen/` | Nasdaq trades + 1-minute quotes, 885 names, 11 to 13 Mar 2025 |
| `data/e2/prefilter_bbo1m*`, `experiments/e2_pond/results/prefilter.csv`, `candidates.csv`, `screen_names.csv` | 4,151 Nasdaq-traded candidates with price, dollar volume, listing venue, category, median spread; the 885 screened names with realised-spread statistics and `LCB_c` |
| `data/e2/venues/` | Trades on BYX, EDGA, BX for the 8 mid-caps, 10 to 21 Mar 2025 |
| `data/raw/{ARCX.PILLAR,BATS.PITCH,XNYS.PILLAR}/` | mbp-1 for the 8 mid-caps, 3 to 21 Mar 2025 |
| `data/raw/XNAS.ITCH/IWM.bbo1s*` | IWM 1-second quotes, 3 to 21 Mar 2025 |
| `data/e3/spy_ohlcv1m.*` | SPY 1-minute bars on Nasdaq, Jan 2019 to Nov 2026 |
| `data/e3/trades/` | SPY Nasdaq trades 15:00 to 15:30 ET, 1,641 days, Mar 2020 to Nov 2026 |
| `data/screen/ohlcv1d.csv` | Daily bars, all Nasdaq-traded symbols, from 3 Mar 2025 |

Unit prices seen so far: thin-name MBO about $0.0008 per name-day; mid-cap MBO
about $0.006 per name-day; other-venue mbp-1 for thin names about $0.0005 per
name-day for all 15 venues; 1-second quotes for a very liquid name about $0.012
per day; SPY 1-minute bars about $0.0005 per day.
