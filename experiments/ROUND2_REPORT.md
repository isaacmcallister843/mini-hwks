# Round 2: faster Hawkes engine, three directions tested

**Bottom line. Nothing survived as a tradeable strategy.** All three experiments stopped, each at a
pre-registered rule. R2-A: holding the shares of E2's thin names loses what the spread earns (best of 96
runs −$2.3 a name-day, t −0.25). R2-B: no share-class pair passes the filters, so there is nothing to
trade. R2-C: the closing-auction reversal is still there (slope about −1), but an order placed at 15:54:30
catches only 1 to 2 bp of a 5 bp deviation against about 4 bp of costs. It failed the pre-registered test
window (hedged −1.8 bp a day, t −0.21). Task 0 delivered: the Hawkes engine is 27x to 105x faster from
cold and is frozen as `engine-freeze-r2`. Round spend: **$3.68** (cap $6.50).

| | R2-A pond inventory | R2-B twin share classes | R2-C closing auction |
|---|---|---|---|
| Question | Does the wide spread in thin names pay for holding the shares? | Can we quote the thin class of a two-class stock, hedged with the liquid class? | Does supplying liquidity at the close and selling at the open pay? |
| Headline | E2's +7.2 c markout fades to +0.6 c (t 0.06) by the next close; spread +$44.6, price moves on inventory −$54.8 a name-day | 0 of 35 pairs pass; 3 pass the spread and volume filters, none the premium filters | b = −1.06 (June), −1.55 (Sept); captured 0.6 / 1.6 bp; test net +5.1 bp unhedged (t 0.74), −1.8 bp hedged |
| Stop rule | Stage 1 gate failed | Stage 0: fewer than 4 pairs | Test items 1 to 4 failed |
| Spend / cap | $0 / $2.00 | $0.05 / $2.00 | $3.63 / $2.50 (overrun approved) |
| Status | **closed** | **closed** | **closed in this form** |

Reports: [Task 0](r2_task0_engine/REPORT.md) · [R2-A](r2a_pond_inventory/report/REPORT.md) ·
[R2-B](r2b_twin_classes/report/REPORT.md) · [R2-C](r2c_close_auction/report/REPORT.md).
Numbers: [`round2_results.json`](round2_results.json).

---

## Ranked by what survived

1. **R2-C: a real effect that is too small to collect.** The closing price still overshoots and comes
   back overnight: regression slope −1.06 (se 0.68) to the 09:45 mid on development and −1.55 (se 0.85) on
   test, against the paper's −0.85. The imbalance at 15:57:30 predicts the sign of the deviation 84% of the
   time. But the mean deviation is 5.5 bp, and a limit-on-close order set minutes early captures a third of
   it. All long-only rules looked profitable on June data (+10 to +17 bp a trade) only because stocks
   drifted up overnight that month. The long-short and SPY-hedged versions were about zero, and the
   pre-registration said so before the test data was bought.
   ![R2-C placebos](r2c_close_auction/report/figs/C4_placebo.png)
2. **R2-A: E2's pond is closed.** The inside-quote markout is a 2-minute effect: +7.2 c at 2 min, +4.4 c
   (t 0.85) at the close, −1.4 c against the closing-auction price. Real participants who pennied in these
   names lost 9.5 c a share by the close (t −2.0). Half of our fills would not be offset by the close.
   Surprise: simulated rivals *improve* the result, because they take the toxic fills.
   ![R2-A components](r2a_pond_inventory/report/figs/A1_pnl_components.png)
3. **R2-B: no candidates.** The "liquid" class of most two-class companies is not liquid (Liberty pairs
   15 to 30 bp on both legs). Where one class is truly thin, it trades a few thousand dollars a day.
   ![R2-B filters](r2b_twin_classes/report/figs/B0_pair_filters.png)

## Engine (Task 0)

Numba-compiled recursions, an L-BFGS-B solver with a diagonal preconditioner on the concave
fixed-decay likelihood, warm starts and a SHA-1 disk cache. Benchmarks (best of 3): E3-like 64.9 s → 2.4 s,
D1-like 82.3 s → 2.7 s, synthetic 94.6 s → 0.9 s; the log-likelihood went up on every workload. All 1,641
E3 days refit in 39 s on 3 processes. Tests: 62 passed, 1 expected failure. Version 0.4.0, tag
`engine-freeze-r2`. In R2-A, the Hawkes bid filter did not beat the simple trade-count filter, the third
study in a row where Hawkes state adds nothing over activity counts.

## Notes for the next design round

* The recurring pattern: effects measured against a mid at short horizons (E2's markout, R2-C's
  deviation) are real but smaller than the cost of leaving. Score any new idea with an explicit exit from
  the start.
* Overnight drift contaminates any long-only overnight test. June 2026 had +16 bp close-to-open in our
  names. Hedge or go long-short before reading a number.
* Databento's `imbalance` schema is billed about $0.00065 per symbol-day whatever the time window. Slicing
  the window into several requests costs more, not less.
* XNAS `ohlcv-1d` closes include after-hours prints; they are not official closes.
* Simulator bug caught: the first R2-A Stage 1 run left fees and rebate out of daily P&L. The corrected run
  is reported; the gate failed in both.
* Branch `claude/project-thread-xacrsa`. Data and `results/` are local only (gitignored). Spend log:
  `data/spend_ledger.csv`. Cumulative ledger: $11.91, plus the first study.
