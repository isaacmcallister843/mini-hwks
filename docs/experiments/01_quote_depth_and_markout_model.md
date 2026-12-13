# E1: where and when to quote in the names we already have

Lever: the model. Same 8 Nasdaq mid-caps, better decisions.
Odds of a net-positive, confirmed result: about 5%.
Spend: $0 for stage 1 (optional extras $0.24), about $1.05 for stage 2 (only if
stage 1 passes). Cap for the whole experiment: $1.30.
Folder: `experiments/e1_quote_depth/`.

## Terms

* **Touch**: the best displayed bid or ask on the exchange.
* **Inside quote**: a quote at a better price than the touch (what the first
  study simulated, one tick better).
* **Depth** `delta`: our price relative to the touch, in ticks. +1 is one tick
  inside, 0 joins the touch, -2 is two ticks behind it.
* **Sweep**: one aggressive order that trades through several price levels.
* **Markout**, **capture**, **adverse move**: as in `toxicity/markout.py`.

## Why it could clear costs (and why it probably will not)

The first study tested one placement (delta = +1) and one decision variable
(predicted flow direction, with an assumed sign). `docs/experiments/README.md`
lists what its fills show: the touch earns about zero, one tick inside earns
about minus one tick, spread width does not help, and the only state that
matters so far is whether the filling order was a surprise.

Three levers are untested:

1. **Depth.** A quote behind the touch is filled only by sweeps. It captures
   more spread per fill, and a sweep may overshoot (the book refills and the
   price comes part of the way back). Whether the price two minutes after a
   sweep sits beyond the *deepest* price it reached, or only beyond the first,
   is not known. If it stops short, deep quotes make money on few fills.
2. **Surprise.** Quote only when an order like the one that would fill us is
   expected (section C of `00_shared_components.md`). On the development days
   this is worth about 0.4 cents at delta = +1.
3. **Fair value inside the spread.** The 4-venue mid sat 0.3 cents on the
   wrong side of our fills, so other venues' quotes carry information the
   Nasdaq mid lacks. The index (IWM or SPY) may carry more.

Arithmetic at 120 s, in cents per share. Start: net -1.44 at delta = +1,
or about -0.44 for a hypothetical first-in-line fill at the touch
(-0.27 gross, +0.20 rebate, -0.37 fees). Surprise +0.4, other venues up to
+0.3, dropping the first 30 minutes +0.1. That reaches about +0.3 at the
touch *if* we could be first in line there, which a slow participant usually
cannot be. So the result hinges on depth: whether fills behind the touch are
less adversely selected than the touch itself. I do not know the answer, and
the honest prior is that the book is competitive at every depth.

## Hypotheses

* H1 (depth): for some delta <= 0, the all-fills net markout at 120 s is
  above zero under the pessimistic fill rule.
* H2 (surprise): fills with high `exc_same` have a higher net markout than
  fills with low `exc_same`, out of sample, at a 0.5 s decision lag, and the
  Hawkes feature beats the raw-state baseline.
* H3 (fair value): adding other-venue and index features to the markout model
  raises its out-of-sample rank correlation with realised net markout.
* H0 for the experiment: no (delta, rule) pair has positive net markout at
  120 s in walk-forward testing with at least 20 fills per stock-day.

## Data

| Set | Dates | What | Cost |
|---|---|---|---|
| Development | 2025-03-03 to 03-21 (15 days) | Nasdaq MBO, 8 names: in hand | $0 |
| Development, optional | same | other venues `mbp-1` for 03-03 to 03-07 (ARCX.PILLAR, BATS.PITCH, XNYS.PILLAR; 03-10 to 03-21 in hand) | $0.07 |
| Development, optional | same | IWM `bbo-1s` from XNAS.ITCH | $0.17 |
| Confirmation | 2025-06-02 to 06-23 (15 trading days; request end 2025-06-24) | Nasdaq MBO, same 8 names | $0.60 |
| Confirmation | same | other venues `mbp-1`, three venues | $0.21 |
| Confirmation | same | IWM `bbo-1s` | about $0.20 |

June 2025 is chosen because it is clear of the April 2025 tariff sell-off and
of most first-quarter earnings dates. The universe is fixed: all 8 names stay
in even if a spread has narrowed. Report each name's share of time with a
spread of 3 ticks or more.

The confirmation set is not downloaded until `PREREG.md` is committed.

## Method

### Stage 1 (development days, $0)

**1a. Set the record straight on flow sign.** Reproduce the three-way table in
`docs/experiments/README.md` with walk-forward thresholds (no thresholds chosen on
test days), at lags 0.5 s and 2 s, for 30 s and 120 s. Add the time since the
last trade as a plain feature. Output: one figure and a paragraph that
replaces the "against recent flow" wording.

**1b. Depth ladder.** Generalise `InsideSpreadQuoter` to `LadderQuoter(delta, ...)`:

* Quote price from the book as it was `latency` = 0.5 s ago:
  bid = seen best bid + delta ticks, ask = seen best ask - delta ticks,
  only if the seen spread is at least `min_spread_ticks` (3) and the two
  quotes do not cross.
* delta = +1: as now (we are alone; any market order on that side fills us).
* delta <= 0: other orders may be ahead of us at our price. Two fill rules,
  both reported:
  * *pessimistic*: we fill only if the sweep traded strictly through our
    price (some print worse than our price);
  * *optimistic*: we fill if any print is at or through our price.
  The truth lies between. If the two disagree in sign, build the exact queue
  (below) before concluding anything.
* Fill size: min(quote size 100, shares the sweep traded at or through our
  price). This needs per-print prices: extend `build_event_table` to keep the
  individual prints of each merged market order (for example a
  `prints` list column, or a second frame keyed by event index).
* After a fill that side is dark for `latency`.
* Markouts exactly as `add_markouts`, plus the 300 s horizon. For delta = +1
  also report the own-impact credit used in the first report (when the trade
  was no larger than our fill, the touch would not have been hit).

Run delta in {+1, 0, -1, -2, -3, -5}. Run delta = +1 at latency 0.2 s as well, to
check that it reproduces the first report before anything else is read. For each: fills per stock-day, shares
per fill, capture, adverse move at 5/30/120/300 s, rebate, fees, net, t, and
dollars per stock-day (sum over fills of size times net). Figure: net at
120 s against delta with both fill rules, and the markout curve per delta.

**Exact queue (only if needed).** Track every order at our price level from
MBO: size ahead of us when we join, reduced by executions and by cancels of
orders that were ahead. We fill when the size ahead reaches zero and a print
occurs at our price. `reconstruct_top_of_book` already replays all orders;
this needs per-level FIFO lists instead of level totals.

**1c. Markout model.** For the best two deltas from 1b and for +1:

* Target: net markout at 120 s in cents (also fit 30 s).
* Features, all read at `t - 0.5 s`, signed relative to our side:
  1. surprise features and the raw-state baseline (`00_shared_components.md` C),
     from a 5-day walk-forward `MultiScaleHawkes` with the seasonal baseline;
  2. seconds since the last trade; signed market-order volume over 10, 60, 300 s;
  3. spread in ticks; displayed size at both touches; queue imbalance
     `bid_sz / (bid_sz + ask_sz)` signed to our side;
  4. minutes since the open (13 half-hour dummies);
  5. other venues: (4-venue mid - Nasdaq mid), signed, where data exists;
  6. index: IWM mid return over the last 1, 10, 100 s, signed, times the
     name's beta from the training days (regression of 10 s returns).
* Model: ridge regression on standardised features, penalty chosen by
  leave-one-day-out inside the training window. A gradient-boosted model
  (`xgboost`, already an optional dependency) is a challenger only if ridge
  shows out-of-sample rank correlation above 0.03.
* Feature sets, nested: {2, 3, 4} (no Hawkes), + raw state, + surprise,
  + 5, + 6. Report out-of-sample rank correlation with realised net markout
  for each, per horizon, with a day-clustered t.
* Rule: quote only when predicted net is above the training-window quantile
  that keeps a share q of fills, q in {0.5, 0.25, 0.1}. Primary q = 0.25.
* Walk-forward: train on 5 days, test the next, 10 test days per name, as in
  `WalkForwardStudy`.
* Also run with the online model (`OnlineHawkes`, half-life 2 hours) as the
  source of intensities, as a comparison only.

**Selection.** Choose at most one configuration (delta, feature set, q) by
walk-forward net at 120 s under the pessimistic fill rule. Count every
configuration looked at and report the count.

### Stage 2 (confirmation days, about $1.05)

Commit `PREREG.md` with the frozen configuration, then download. Run the
same walk-forward inside the June window (5 training days, 10 test days per
name, 80 stock-days), with coefficients refitted on each training window and
nothing else changed. One run, one headline number.

## Metrics

Per group and horizon: n fills, fills per stock-day, capture, adverse move,
rebate, fees, net (cents per share), day-clustered t, share of stock-days
with positive net, dollars per stock-day. Costs from `CostModel`; before
stage 2, replace the stand-in numbers with IBKR Canada's current tiered
schedule for US stocks and the Nasdaq rebate IBKR passes through, and rerun
the cost-sensitivity figure from the first report.

## Stop conditions

1. Stage 1: if no configuration has walk-forward net at 120 s above zero with
   t >= 3 (the bar is 3, not 2, because about 30 configurations are tried) and
   at least 20 fills per stock-day, **stop and do not buy the June data**.
   Write the negative result up; the depth ladder figure is still worth
   having.
2. Stage 1: if the positive configurations exist only under the optimistic
   fill rule, build the exact queue. If the exact-queue result is not
   positive, stop.
3. Stage 2: the frozen configuration must show net at 120 s above zero with
   day-clustered t >= 2 and positive net on at least 5 of the 8 names.
   Otherwise stop: direction closed for these names.
4. Any result that disappears when the lag goes from 0.5 s to 2 s is recorded
   as speed-dependent and treated as a failure.

## If it passes

Not part of this spec, listed so the result is read correctly: a positive
per-fill markout still ignores inventory (positions pile up on one side),
our own effect on other traders, and hidden orders. The next step would be
a round-trip simulation with a position limit and a forced exit, then paper
trading.

## Reuse and additions

| Reuse | Add |
|---|---|
| `load_mbo_csv`, `reconstruct_top_of_book`, `book_timeline`, `.day.pkl` caches | per-print detail in `build_event_table` |
| `add_markouts`, `CostModel`, `summarise_fills` | `LadderQuoter` in `toxicity/quoting.py` (keep `InsideSpreadQuoter` as delta = +1; test that they agree) |
| `MultiScaleHawkes`, `LogSizeMarks`, `states_at`, `expected_counts` | `MarkoutModel` scorer with the `fit(train_days)` / `score(day, fills)` interface, in `toxicity/scorers.py` |
| `WalkForwardStudy` pattern, `run_full_study.py` as the script template | `toxicity/crossvenue.py`: build a multi-venue best bid and offer from `mbp-1` files; index features |
| `minihawks.synthetic` for pipeline tests | optional exact queue in `book/` |
