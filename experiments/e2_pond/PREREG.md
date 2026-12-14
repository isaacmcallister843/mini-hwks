# E2 step 2 pre-registration (frozen before any confirmation data is downloaded)

Committed 2026-12-13, before the W2 order-by-order data was requested or read.

## Names (frozen)

Top 8 eligible names by `LCB = mean(inside) - 1 SE` on the screen week, at most 4
from any one (category, dollar-volume) stratum. Screen: Nasdaq `trades` + `bbo-1m`,
2025-03-11..13 (W1 cut to three days and names sampled within strata to fit the
$2.70 cap, as the spec prescribes), 834 eligible names (>= 30 qualifying trades a day).

| Symbol | Category | W1 trades/day | Median spread (ticks) | W1 R (c) | W1 inside (c) | W1 LCB (c) |
|---|---|---|---|---|---|---|
| DJCO | common, $1-3M | 98 | 427 | 32.84 | 31.67 | 21.03 |
| QVCGP | unknown (QVC preferred/note), $0.2-1M | 109 | 40 | 13.50 | 12.33 | 6.66 |
| DHIL | unknown (Diamond Hill), $0.2-1M | 167 | 78 | 9.11 | 7.94 | 6.52 |
| OBT | common, $0.2-1M | 56 | 32 | 9.17 | 8.00 | 6.39 |
| BFC | common, $0.2-1M | 265 | 41 | 9.03 | 7.86 | 6.05 |
| PLPC | common, $0.2-1M | 227 | 87 | 8.73 | 7.56 | 4.93 |
| UTF | closed-end fund, $0.2-1M | 30 | 25 | 6.20 | 5.03 | 4.43 |
| BHFAL | preferred/note, $0.2-1M | 44 | 21 | 8.90 | 7.73 | 4.41 |

These W1 numbers are biased upward (picked for looking good on the same days).

## Confirmation window (frozen)

W2 = 2025-03-17 .. 2025-03-28, 10 trading days, XNAS.ITCH `mbo`, regular hours.
Disjoint from W1.

## Pipeline (frozen, unchanged from the first study except latency and horizon list)

Book replay -> 6-type events (with per-print detail) -> `InsideSpreadQuoter(tick=0.01,
min_spread_ticks=3, latency=0.5, quote_size=100)` -> `add_markouts` at 5, 30, 120, 300 s
-> `CostModel()` defaults (commission 0.35 c, clearing 0.02 c, rebate 0.20 c per share;
these equal IBKR's tiered US rate for under 300k shares a month plus clearing; IBKR may
pass on less than the full exchange rebate). No model, no filter: all fills.

Secondary (reported, not part of the test): `LadderQuoter(delta=0)` with both fill rules.

## Success test (frozen)

Primary horizon 120 s; unit of evidence = stock-day; t = mean of per-stock-day means / SE.

1. Pooled net at 120 s above zero with day-clustered t >= 3, **and** positive net on at
   least 5 of the 8 names. Otherwise stop (inside quoting closed as an idea).
2. If 1 holds but dollars per stock-day are under $5: real but too small to trade; stop.

## Development effort

One screen statistic (`inside`, as specified), one ranking rule (LCB with the
stratum cap), no tuning. Configurations tried on development data: 1.
