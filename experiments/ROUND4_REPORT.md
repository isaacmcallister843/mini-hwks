# Round 4: the near misses read on fresh nights, a volatility fund, and aftershocks

**Bottom line. Nothing passed. The two round 3 near misses failed on fresh data, and the two new ideas
stopped at their development gates.** R4-A ran round 3's two best overnight rules, unchanged and
pre-registered, on 361 nights nobody had looked at (July 2024 to March 2025, March to November 2026).
The leveraged-ETF rule made **−14.7 bp a day (t −0.92)** and the tug-of-war rule **−3.4 bp (t −0.41)**.
The mechanism behind the first rule did not replicate either. Per the pre-registration, close-to-open
trading in single stocks is closed for this project. R4-B (hold the short-volatility fund SVXY only when
the VIX curve slopes up) earned no alpha over the same stock-market exposure: the best variant made +3.0%
a year with **t 0.25**, a drawdown of −38%, and a loss of about 48% on 5 February 2018. R4-C (do big price
moves come in aftershocks, across related stocks?) found that they do. About half of all 3-sigma moves are
aftershocks, and a Hawkes model predicts *when* they come out of sample. But it predicts **no direction**:
the best trading rule had t 1.27 and the Hawkes signal never beat a plain shock count. R3-C (insider buying)
stays **parked** on Isaac's instruction. Task 0 made the data pipeline about four times faster and bought
both fresh panel blocks for **$1.41**. Round spend: **$2.46** (cap $4.00).

| | Task 0: speed and fresh blocks | R4-A: night shift, replicated | R4-B: volatility carry | R4-C: aftershocks |
|---|---|---|---|---|
| Question | Can a round's data come in minutes, and are fresh blocks clean? | Do round 3's two near misses hold on unseen nights? | Does SVXY with a curve switch earn more than its stock-market risk? | Do big moves cluster across related stocks, and does it predict returns? |
| Headline | 365 requests in 3.5 min (was about 20); blocks back (173 d) and forward (188 d) pass every check | LETF rule −14.7 bp/day (t −0.92); tug of war −3.4 (t −0.41); mechanism c −8.1 (t −1.24) | V1 alpha +3.0%/yr (t 0.25), Sharpe 0.36 vs SPY 0.47, max drawdown −38% | Half of shocks are aftershocks; peers add a little, mostly opposite-sign; best rule t 1.27, Hawkes < count |
| Stop rule | delivered; 3-min target missed (4.9 min) | pre-registered pass rule: FAIL both | B1 gate | C2 gate (forward bars not bought) |
| Spend / cap | $1.41 / $1.80 | $0.06 / $0.20 | $0.10 / $0.25 | $0.89 / $1.70 |
| Status | **done** | **closed** (pre-registered) | **closed** | **closed; Hawkes line ends** |

Reports: [Task 0](r4_task0/report/REPORT.md) · [R4-A](r4a_night_shift_replication/report/REPORT.md) ·
[R4-B](r4b_volatility_carry/report/REPORT.md) · [R4-C](r4c_aftershocks/report/REPORT.md).
Numbers: [`round4_results.json`](round4_results.json).

---

## Ranked by what survived

1. **R4-C: a true description, no trade.** At a clock of hours to days, shocks (a slot return 3 standard
   deviations from the market's) come in clusters. Of every 100, about 50 are background, 25 follow the
   stock's own earlier shocks (a half-life of a quarter of a trading day), 6 to 12 follow market-wide
   shocks, and 13 to 15 follow shocks in the stock's 10 most correlated peers (1-day half-life). Adding
   peers improves the out-of-sample fit in 4 of 6 months, and weighting by shock size in all 6. But an
   up-shock is as likely to be followed by a down-shock as an up-shock, and peers lean toward the
   *opposite* sign. So the model forecasts volatility, not direction. Every Hawkes trading rule lost, and
   none beat counting recent shocks.
   ![R4-C sources](r4c_aftershocks/report/figs/C1_sources.png)
2. **R4-A: a clean negative.** The pre-registration (`e76e993`) was committed before any fresh row was
   read. The LETF rule made +21 bp per trade in the forward block but −13 bp per day. Nights with fewer than
   ten qualifying names all lost; 65 broad sell-off nights gained. The tug-of-war rule split by block
   (+8.1 backward, −10.4 forward). Round 3's t of 1.98 was the top of a noisy heap.
   ![R4-A equity](r4a_night_shift_replication/report/figs/A_equity.png)
3. **R4-B: stock-market risk in another wrapper.** SVXY's return is mostly equity beta (about 0.8). The VIX
   curve switch barely changes the average day (+0.17%, t 0.38 for V1), and it acts a day late: all
   variants were long through 5 February 2018. Shown afterwards for information only, 2023 to 2026 was
   worse (alpha −16%/yr, −21% on 5 August 2024). Plainly, for Isaac: it is a commodity pool, it issues a
   K-1, it needs IBKR's complex-products permission, and one day can take half of it.
   ![R4-B equity](r4b_volatility_carry/report/figs/B_equity.png)
4. **Task 0: infrastructure.** Parallel downloads with one paced quote pass cut a 365-request panel block
   from about 20 minutes to 3.5; a round like round 3 would now take 25 to 30 minutes instead of 51. The compute steps already took 3.2 minutes, so they were not touched. The panel
   now covers 598 trading days (2024-07-02 to 2026-11-25) in three blocks.
   ![coverage](r4_task0/report/figs/P_coverage_all.png)

## Gates and the numbers that decided them

| Experiment | Gate | Required | Achieved |
|---|---|---|---|
| R4-A LETF rule | pre-registered pass rule on fresh nights | net > 0, t ≥ 2.5 on fresh nights alone (and six more items) | −14.7 bp/day, t −0.92; mechanism c −8.06 (t −1.24) |
| R4-A tug of war | same | same | −3.4 bp/day, t −0.41 |
| R4-B | B1: alpha > 0 with t ≥ 2, Sharpe ≥ SPY's and buy-and-hold's, drawdown ≤ 35%, on-minus-off > 0 | all four | best alpha t 0.25; Sharpe 0.36 vs 0.47; drawdown −38% |
| R4-C into C2 | (a) peer continuation \|t\| ≥ 2 or (b) peers help OOS and asymmetry stable | either | (a) t −0.73; (b) 4/6 months and 5/6 refits, exactly at threshold |
| R4-C C2 | net > 0, t ≥ 2, gross ≥ 2x cost, retail > 0 | all | best t 1.27 (peer-return rule, not Hawkes); G − count t −0.23 to −1.22 |

## Most surprising, per experiment

* **Task 0:** the slow part is Databento's *price quote* call (1.2 to 2 s each, server side), not the
  download. More threads do not help it.
* **R4-A:** in the forward block the per-trade and per-day means have opposite signs. A few broad
  sell-off nights with many trades carry the per-trade mean; most nights lose.
* **R4-B:** the curve switch is worth almost nothing, and the tighter versions are worse. Switching on the
  close sits out the rebound and is still in on the first day of the next spike.
* **R4-C:** how symmetric the clustering is. "Volatility spreads", not "news spreads".

## What this round closes

* Close-to-open trading in single stocks (pre-registered; no variants).
* Short-volatility funds with a curve switch, at daily frequency.
* The Hawkes line at the hours-to-days clock. This is the fifth time a fitted Hawkes model has failed to
  beat a simple baseline, and the first at a clock where speed does not matter. Without options, a
  volatility forecast with no direction cannot be traded.
* Still open: R3-C (insider clusters), parked until Isaac has time for the SEC data.

**Spend.** Task 0 $1.4109, R4-A $0.0619, R4-B $0.0974, R4-C $0.8867: **$2.4569** of a $4.00 cap.
The ledger over all rounds is now **$15.65**. Not bought: R4-C forward hourly bars (cap $0.70).
