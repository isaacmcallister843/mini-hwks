# R4-A pre-registration

Committed before any analysis code opened a file of the backward or forward panel block. Text copied
verbatim from `experiments/round4/specs/01_r4a_night_shift_replication.md` section 2.

Implementation note (fact, not a choice): `EQUS.SUMMARY` history starts on 2024-07-02 (free
`metadata.get_dataset_range`, queried 2026-12-14), so the backward block runs 2024-07-02 to 2025-03-14.
It is built with volume (more than 120 trading days), so both rules are tested on both fresh blocks.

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
