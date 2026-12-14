# R2-C pre-registration (test window)

Written and committed on 2026-12-13, after the development-window analysis and before any test-window
data is requested. Nothing below changes after the test data arrives.

## Universe

`prereg/universe_floor.csv` (copy of results/universe_floor.csv, committed with this file): the 80 sampled names (27 low, 27 mid, 26 high
dollar-volume tercile; spec sizing floor) trade; the 10 controls are used for C1 only. Same names as the
development window. Names with no data on a day are skipped that day.

## Test window

The 20 trading days from 2026-09-08 (spec says 30; the development window was cut to the 20-day floor
under the spec's sizing rule and the test window keeps the same size), plus the next morning's open after
the last day. Same requests and slices as development (`get_data.py fetch --window test --max-days 20
--names universe_floor.csv`).

## Variants examined on development (all reported in report/summary.json)

14 rules (against the imbalance with |x| >= 0, 0.3, 0.6 x kappa in {0, 1} x tau in {15:54:30, 15:57:30};
blind buy at 15:54:30 x kappa in {0, 1}), each long-only and long-short: 26 rows (blind is long-only).

## Frozen variant

Best long-only variant by day-clustered t of the hedged daily book:
**blind, kappa = 0, tau = 15:54:30, long-only.** A buy LOC every day for every name with a Nasdaq quote
at 15:54:30, limit = Nasdaq mid at 15:54:30, size = min($5,000 / price, 1% of paired shares at tau),
skip under 10 shares. Filled only if the cross price is strictly below the limit. Exit MOO at the next
opening cross (if none, the bid of the 09:32 bbo-1m bar). Costs as README / analysis.py. Evening SPY
hedge of the net dollar exposure, 16:00 to 09:30 bars, 1 cent plus commission per round trip.

Development numbers of the frozen variant: 726 trades, net +15.1 bp per trade (day-clustered t 1.43),
deviation captured +0.6 bp, overnight move +18.0 bp, fees 3.5 bp; hedged daily book +4.0 bp of gross
(t 0.26, 50% of days positive). Unconditional close-to-open return of the universe over the same days:
+16.3 bp. The development gain is therefore almost all overnight drift, which the hedge removes; the
gate passed on its letter (net > 0 and hedged > 0), not on a visible auction effect.

## Pass rule (spec section 6; all required)

1. Net per-trade mean > 0, day-clustered t >= 3, pessimistic fills, base costs.
2. Hedged daily book mean > 0 with t >= 2.5, and at least 55% of days positive.
3. Still > 0 with auction fees doubled and with the commission minimum on a $2,000 position.
4. Gross gain per trade at least 3x the all-in round-trip cost.
5. The flipped-side placebo is not also positive. The frozen rule is blind (no side signal), so the
   flipped placebo is a blind *sell* LOC each day; it must not be positive.

Stop: fail 1 or 2, closed in this form. Pass but under $20 a day at the 1%-of-paired cap: real but too
small, report and stop.
