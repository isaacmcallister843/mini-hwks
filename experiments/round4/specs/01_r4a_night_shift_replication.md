# R4-A: the night shift, read once more. Do the two near misses hold on nights nobody has looked at?

Slot: improvement on the most promising path (R3-A). Folder:
`experiments/r4a_night_shift_replication/`. Needs Task 0's blocks. Extra data
cap **$0.20**. My odds: about 12% for the leveraged-ETF rule, about 8% for the
tug-of-war rule, about 18% that either passes.

## 1. What this is, and what it is not

Round 3 tried 14 rules for "buy in the closing auction, sell in the next
opening auction". Two came close to the gate (a t-statistic of 2 on the
development block) and none reached it:

| Rule (name in `analysis.py`) | In words | Trades a day | Gross excess | Cost | Net a day | t |
|---|---|---|---|---|---|---|
| `P:letf y<=-3 F>med` | a stock with leveraged single-stock ETFs has fallen 3% or more since yesterday's close by 15:50, and its fund-volume proxy $F$ is above that day's median among such stocks | 3.1 | 17.5 bp | 4.1 bp | +23.1 bp | 1.98 |
| `T:S60 top2 tstat` | the stock is in the top 2% of the universe by the t-statistic of its excess overnight return over the last 60 nights | 6.0 | 18.3 bp | 3.6 bp | +14.7 bp | 1.90 |

The gate was binding, so round 3 has no pass and that stands. A t of 1.98
that is the best of 14 is roughly what luck alone produces. What makes the
first rule worth one more look is not its t but the two regression
coefficients behind it, each predicted before the data were read and each
about three standard errors from zero: stocks with large funds are pushed
into the close in the direction of the day's move, and reverse overnight.

**This experiment is a replication, not a new design.** Nothing is chosen:
the two rules above are run once, exactly as coded in round 3, on two blocks
of nights that no analysis has touched. The development t does not count
toward the verdict. There is no development stage, no gate before the test,
and no variant of any kind. If you see a way to improve a rule, write it in
the report's last section; do not run it.

**Terms** (as in round 3). *Closing / opening auction*: Nasdaq's
single-price auctions at 16:00 and 09:30. *LOC*: limit-on-close order.
*MOO*: market-on-open order. *LETF*: leveraged or inverse single-stock ETF; a
fund with assets $A$ and leverage $L$ must trade $A(L^2-L)r$ dollars of the
stock at the close after a return $r$. *Excess return*: the stock's return
minus the equal-weight universe mean that night. *bp*: 0.01%. *t*: mean over
standard error, with the day as the unit. *Research book*: every selected
name. *Retail book*: the two names with the strongest signal, $2,500 each.

## 2. Step 0: pre-registration (before anything else)

Create `experiments/r4a_night_shift_replication/PREREG.md` with the text
between the lines below and commit it **before** analysis code opens any
fresh-block file. Record that commit's hash in the report.

---

> **R4-A pre-registration.** Code: `experiments/r3a_night_shift/analysis.py`
> and `experiments/r3_task0_panel/r3lib.py` at commit `1968dff` (functions
> `prepare`, `rule_mask`, `trades_for`, `summarize`, `retail`, `cluster_ols`,
> `r3lib.costs`), unchanged. LETF list: `experiments/r3a_night_shift/letf_list.csv`
> at the same commit, unchanged (193 funds on 77 universe stocks).
> Universe: `experiments/r3_task0_panel/universe.csv`, unchanged.
>
> **Rules tested (two, no others):** `P:letf y<=-3 F>med` and
> `T:S60 top2 tstat`, position $2,500, marketable LOC buy at `ask1550` x 1.02
> filled at the official close, MOO sell at the next official open, costs from
> `r3lib.costs`.
>
> **Fresh nights:** trade dates in the backward block (2024-07-01 to
> 2025-03-14) and the forward block (2026-03-02 to 2026-11-25). Signals are
> computed on the three blocks stacked in date order, so rolling inputs may
> use earlier blocks. If Task 0 could not build the backward block with
> volume, the leveraged-ETF rule is tested on the forward block only; if it
> could not build it at all, both rules are.
>
> **Pass rule, per rule, all required, on fresh nights only:**
> 1. Research-book net excess per day > 0 with day-clustered t ≥ 2.5.
> 2. Mean > 0 in each fresh block separately, and t ≥ 1.5 in the forward
>    block alone.
> 3. Gross excess per trade at least 3x the round-trip cost.
> 4. Net excess per day > 0 with auction fees doubled, and > 0 with the 1% of
>    trades with the largest absolute overnight return removed.
> 5. Retail book (two names, $2,500 each, every night): net excess > 0 and
>    plain net return > 0 over the fresh nights.
> 6. Permutation placebo: each day's signal values reassigned to random
>    names (for the P rule, among that day's LETF names) 200 times; the real
>    t is above the 97.5th percentile of the placebo t's.
> 7. Leveraged-ETF rule only: in the pooled regression of next-night excess
>    return on $y$ and $y \times F$ over fresh nights, the coefficient on
>    $y \times F$ is negative with a day-clustered t ≤ −2.
>
> **Verdicts.** All conditions met: PASS. Anything else: FAIL, and
> close-to-open trading in single stocks is closed for this project; no
> further backtest of either rule or of a variant will be run. A rule with
> 2.0 ≤ t < 2.5 that meets conditions 2 and 3 is reported as "consistent but
> unproven" and is still closed for backtests.
>
> **Configurations examined before this test:** 14 on the development block
> (round 3). Configurations examined in this test: 2.

---

## 3. Data

* Task 0's `panel_all.parquet` (three blocks) and the untouched
  `panel_dev.parquet`.
* **Fund bars for the fresh blocks** (cap $0.20, expected about $0.10):
  extend `experiments/r3a_night_shift/get_letf.py` to the backward and
  forward blocks (`EQUS.SUMMARY` `ohlcv-1d`, all tickers in `letf_list.csv`,
  from the dataset's first day), written next to the existing files in
  `data/r3/letf/` so that `letf_F` finds them. A fund counts only on days it
  has bars, as in round 3.

Two limits of the backward block, to state in the report: the universe was
chosen with March 2025 data, so membership looks ahead for nights before
that; and the LETF list holds funds alive in December 2026, so funds that
closed earlier are missing. Condition 2 exists because of these.

## 4. Steps

1. **Reproduce** (after Task 0 S4): `analysis.py --half dev` on
   `panel_dev.parquet` alone gives 23.1 bp, t 1.98 and 14.7 bp, t 1.90. If
   not, stop and find out why before going on.
2. **Run once** on `panel_all.parquet`: `prepare` on the stacked panel, then
   `trades_for` for the two rules; split trades by `block`. A thin wrapper
   script in this folder may import the round 3 functions; it must not copy
   or edit them. Note that the development block's own numbers shift a little
   in the stacked run (its first weeks now have history); report the
   stand-alone development numbers as the reference.
3. **Score** each rule on: backward, forward, fresh (both), development (for
   reference), all three. Per cell: nights with trades, trades a day, fill
   rate, gross excess, plain gross, market drift, each cost component, net
   per trade, net per day with t, share of positive days, worst day.
4. **Pass-rule items 1 to 7**, each with its number.
5. **Mechanism, reported whatever the verdict.** The two round 3 regressions
   (next-night excess, and the push $\log(C/\text{mid}_{15:50})$, each on $y$
   and $y \times F$, standard errors clustered by day) on backward, forward
   and fresh nights. Mean next-night excess for LETF names by quintile of
   $y \times F$ among name-nights with $y < 0$, fresh nights only (labelled
   exploratory; it decides nothing). The number of live funds, the number of
   stocks with a fund, and the median and 90th percentile of $F$ by month
   from July 2024 to November 2026.
6. **Appendix table, for the record only:** the other 12 round 3 rules on
   fresh nights. They have now been seen on all the data and can never be
   promoted; say so above the table.

## 5. How this would run through IBKR

Round 3's section 7 stands (LOC at the close, MOO with `tif="OPG"` at the
open, two orders per position, decision at 15:50, cutoffs 15:58 and 09:28,
overnight holds only, cash account at one position a night or an unleveraged
margin account at two). Add, since a pass would send this to paper trading:

* The leveraged-ETF rule needs a 15:50 quote for at most 77 names (inside
  IBKR's 100 streaming lines) and the previous days' volumes of the funds
  (daily bars). The tug-of-war rule needs daily official opens and closes for
  the 400 names and a 15:50 quote only for the handful selected.
* Still unconfirmed from round 3, look once more and cite: IBKR's own cutoff
  for a Nasdaq LOC, and whether it accepts a LOC priced 2% through the
  market. If no page settles it, say "test on paper".

## 6. What I want back

`report/REPORT.md` (about 150 lines at most) and `report/summary.json`:

* Bottom line: PASS or FAIL per rule, with the fresh t.
* The table of step 3 (rule x block).
* The pass-rule table (item, required, achieved).
* `figs/A_equity.png`: cumulative research-book net excess (bp) for each rule
  over all nights in date order, the three blocks shaded, and the retail book
  in dollars below it.
* `figs/A_by_month.png`: monthly mean net excess per rule, development
  months in grey.
* `figs/A_mechanism.png`: the coefficient on $y \times F$ with its 95%
  interval for development, backward, forward, fresh (both regressions), and
  the quintile plot.
* `figs/A_letf_growth.png`: funds, stocks with a fund, and $F$ by month.
* `figs/A_placebo.png`: placebo t distribution with the real t marked.
* The six context tests, the IBKR items, spend, the PREREG commit hash.

What I am looking for, in order: (1) the fresh t of each rule and whether
the forward block alone has the right sign; (2) whether the coefficient on
$y \times F$ replicates, because a mechanism that replicates while the rule
fails says "real but too small to trade", and a mechanism that vanishes says
round 3 was noise; (3) whether the effect grows with the number and size of
funds from 2024 to 2026; (4) how far the retail book (two names) is from the
research book.
