# R2-B: quoting the thin share class of a two-class company

**Bottom line: STOP at Stage 0.** None of the 35 candidate pairs passes the spec's filters, and the spec
needs at least 4. No market data beyond daily bars was bought (spend $0.05). The idea needs a pair where
one class is cheap to trade (narrow spread) and the other is expensive (wide spread) but still trades, and
where the price ratio between the two classes is stable. In 2025 those three conditions almost never hold
together.

## Terms

* **Share classes.** Some companies list two kinds of stock with the same economic claim (e.g. Alphabet's
  GOOGL and GOOG). The two prices should move together; the gap between them is the **premium**,
  here log(price A / price B).
* **Thin leg / liquid leg.** The class with lower dollar volume is the thin leg; the idea was to post quotes
  on it, priced off the liquid leg, and hedge any fill in the liquid leg.
* **Spread** = ask minus bid, in basis points (bp, 1/100 of a percent) of the price. Wide spread on the
  thin leg = what we could earn; narrow spread on the liquid leg = what the hedge costs.

## The filters (spec section 2) and what failed

A pair is kept if all hold: daily premium change has standard deviation under 1%; no one-day jump in the
ratio over 2%; thin-leg median spread at least 15 bp; liquid-leg spread at most a third of the thin leg's;
thin-leg Nasdaq dollar volume at least $50k a day.

![filters](figs/B0_pair_filters.png)

* **Spread and volume filters** (left panel): only RUSHA/RUSHB, LEN/LEN.B and BF.A/BF.B pass with the
  spec's March 2025 spreads (3 pairs, fewer than 4, so this alone is a stop). With September 2025 spreads
  (I bought two days of 1-minute quotes to check, $0.01) BATRA/BATRK joins them: 4 pairs.
  The usual failure is that the "liquid" class is not liquid: in the Liberty family (LBRDA/K, FWONA/K,
  LLYVA/K, BATRA/K, LILA/K) both classes have spreads of 15 to 30 bp, so hedging costs as much as quoting
  earns. Where one class is genuinely thin (KELYB, SENEB, MOG.B, TAP.A, WSO.B...) it trades only a few
  thousand dollars a day on Nasdaq.
* **Premium filters** (right panel): only GOOGL/GOOG (the control) passes. The four spread-passing pairs have
  daily premium sd of 1.09% to 1.49% and jumps of 4.8% to 9.5%.

Full table: `results/stage0_table.csv` (every candidate, its numbers and the reasons it was dropped);
also in `summary.json` under `pairs`.

**Caveat on the premium numbers.** They come from Databento XNAS.ITCH daily bars (`ohlcv-1d`), whose close
is the last Nasdaq print *including after-hours trades*, not the official closing price. For a thin class
a stray late print moves that close, so the sd and jump figures overstate the true premium noise. This does
not change the decision: the spread and volume filters alone leave 3 pairs (March) and the premium filters
would have to be relaxed to well above 1% for the remaining ones.

## Deviations from the spec

* `data/screen/ohlcv1d.csv` only covers 3 to 7 March 2025, too short for a premium sd. I bought daily bars
  for every candidate for March 2025 to October 2026 instead ($0.0425).
* The September spread check is an addition (it only adds information; the decision uses March spreads as
  specified).
* M1 to M5, the simulation, the gate and the test window were not run.

## The three statements

1. **Stop hit:** Stage 0, "fewer than 4 pairs qualify". 0 pairs pass all filters; 3 pass the spread and
   volume filters with the specified March spreads.
2. **Most surprising:** the liquid leg is rarely liquid. Of 17 Nasdaq-listed pairs, only GOOGL/GOOG has a
   liquid leg under 5 bp, and there both legs are tight, so there is nothing to earn.
3. **Next, if it were my money:** not this. If anything, the 3 to 4 borderline pairs (RUSHA/B, LEN/LEN.B,
   BF.A/B, BATRA/K) with the official closing prices to recompute the premium noise; only worth it if their
   true sd is under 0.5%.

## The five context tests

| Test | Result | Evidence |
|---|---|---|
| Latency | not tested | stopped at Stage 0 |
| Cost (gross >= 3x cost) | not tested | stopped at Stage 0 |
| Exit | not tested | stopped at Stage 0 |
| Robustness | not tested | stopped at Stage 0 |
| IBKR executable | not tested | stopped at Stage 0 |

Spend: $0.0527 (cap $2.00).
