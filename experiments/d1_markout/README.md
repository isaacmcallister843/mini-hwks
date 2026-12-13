# Direction 1: passive quoting with a Hawkes toxicity filter

Source: "From Hawkes project to trading algo: directions most likely to be
tradeable", direction 1, with direction 3's signed, marked, multi-timescale
model as the engine. Estimated odds of a positive result after costs: 10 to 20%.

## The question

If we had posted one tick inside the spread in a wide-spread stock, would our
fills have made money after costs, and does a Hawkes forecast of one-sided
order flow separate the good fills from the bad ones *out of sample*?

## Stop conditions (decide these are binding before looking at results)

1. Unfiltered net markout is deeply negative and the filtered (calm) half does
   not get above zero in walk-forward testing: stop.
2. The filter works at 0 s decision lag but the effect is gone at 0.2 s: the
   idea needs speed a retail setup does not have. Stop.

## Pipeline

| Step | Code | Key choice |
|---|---|---|
| 0. Pick 5 to 10 names | `screen_universe.py` | median spread at least 3 ticks, enough dollar volume |
| 1. Load MBO day | `minihawks.data.load_mbo_csv` | regular hours only; reads Databento CSV exports |
| 2. Rebuild the book | `minihawks.book.reconstruct_top_of_book`, `book_timeline` | per venue (Nasdaq ITCH), not consolidated; prices read only after each event's last record |
| 3. Signed events | `minihawks.events.MBOEventEncoder` | 6 types: market buy/sell, limit add at best bid/ask, cancel at best bid/ask; sweeps merged; fill-induced cancels dropped |
| 4. Simulated fills | `minihawks.toxicity.InsideSpreadQuoter` | conservative queue rule, quotes based on a book that is `latency` old |
| 5. Markouts | `add_markouts` | 5, 30, 120 s; split into spread capture, adverse move, rebate, fees, net |
| 6. Toxicity scorer | `HawkesFlowScorer` (vs `TradeImbalanceScorer` baseline) | decays fixed at 1 s, 10 s, 100 s; EM fits only mu and alpha; log-size marks |
| 7. Walk-forward split | `WalkForwardStudy` | fit on 5 days, threshold at training median, test next day |

Steps 1 to 5 are wrapped by `minihawks.toxicity.prepare_day`. Any part can be
replaced by an object with the same methods: a different quoter
(`simulate_fills`), scorer (`fit` / `score`) or event encoder (`transform`).

### Why each choice

* **Signed events from MBO.** The old states came from 1-second quote
  snapshots, so a buyer lifting the ask and a seller cancelling it looked
  alike. Adverse selection *is* the side of aggressive flow, so the model
  needs to know who acted.
* **Fixed decays, several of them.** One theta forced a single memory length.
  Three fixed rates approximate the slowly decaying kernels seen in real data
  and keep the fast fixed-theta EM: the per-event decay sums do not depend on
  parameters, so they are computed once and every EM step is vectorised.
* **Forecast counts, not intensities.** `expected_counts` integrates the
  intensity over the next few seconds including the cascade (events triggering
  events), using a matrix exponential. That is a forecast of flow, which is
  what decides whether a fill is about to be run over.
* **Score at `t_fill - decision_lag`, strictly before the fill.** Using the
  trade that filled you would be look-ahead. The lag also implements stop
  condition 2 directly.
* **Threshold from training data only.** Choosing the calm/toxic cut on the
  test day would leak.
* **Toy market first.** `minihawks.synthetic` builds adverse selection in by
  construction. Run `python experiments/d1_markout/run_markout_study.py --synthetic`:
  the calm half should beat the toxic half. If it does not, the pipeline is
  broken; if it does, that proves nothing about real markets.

### Known simplifications (revisit after the first real run)

* Inventory is ignored; every fill is scored alone.
* Our quote would change what others do; simulated markouts are optimistic.
* Single-venue book; NBBO and other venues' liquidity are invisible.
* Costs in `CostModel` are stand-ins. The summary reports spread capture,
  adverse move, rebate and fees as separate columns so their effect is visible.
* EM converges slowly; check `n_iter_`. A 5-day fit on a busy name can take minutes.

## Before running on real data

* Verify on one file that a fill shows up as T, then F, then C for the resting
  order (the fill-induced cancel rule depends on it). Print 20 trades with
  their surrounding records.
* Check the share of events per type; cancels usually outnumber trades by far.
