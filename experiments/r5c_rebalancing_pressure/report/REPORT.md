# R5-C: ahead of the rebalancers (hold the index when 60/40 funds must buy stocks)

**Bottom line: STOP at reproduction gate C0.** Half of the paper reproduces from free data and half does not.
The **calendar** signal (funds rebalance at month-end, so stocks that ran ahead of bonds during the month are
sold in the last week) reproduces at full size: $b_4$ = −0.27 (t −3.94; paper −0.26, t −3.8), and the paper's
long-short strategy earns a Sharpe ratio of 0.91 (paper 1.11). The **threshold** signal (funds rebalance when
the stock weight drifts far enough) comes out at half the paper's size: $b_1$ = −0.18 (t −2.13) against the
paper's −0.37 (t −3.4); the gate needs t ≤ −2.5. No pre-registration, no test. An information-only look at the
test years (2023-03 to 2026-11) finds nothing at all: the paper's strategy averaged zero (t −0.04).

**Terms.** *60/40 fund*: holds 60% stocks and 40% bonds and trades back to that mix. *Drift*: the stock weight
after a day of returns, $D(w) = w(1+R^S)/(w(1+R^S)+(1-w)(1+R^B))$. *Thr*: the average, over 26 thresholds
from 0 to 2.5%, of how far a threshold-rebalanced portfolio's stock weight has drifted above 60%. *Cal*: the
drift since the start of the month of a portfolio rebalanced on the first trading day. Positive means funds
hold too many stocks and must sell. *w*: the paper's strategy weight, $\tfrac12(-\text{Thr}/1.5\% + \text{CalMod})$,
positive when funds must buy stocks. *Alpha*, *on − off*, *L0/L15/L1*: as in R5-A.

## C0: reproduction (market and 10-year zero, 1997-09-10 to 2023-03-17)

Reading chosen on rebalance counts only: "as written" gives 10.8 rebalances a year at δ = 1.1% (paper about 12)
and 2.7 at δ = 2.5% (paper about 4); inside the pre-set band, so the as-written reading is used. Alignment:
"one day earlier" (b4 t −3.94, closer to the paper's −3.8 than the as-written −2.45).

| | ours 1997-2023 | paper | ours 1972-1997 |
|---|---|---|---|
| $b_1$ (Thr), s.e. | **−0.183 (0.086), t −2.13** | −0.37 (0.11) | −0.087, t −1.30 |
| $b_4$ (Cal x last week), s.e. | −0.267 (0.068), t −3.94 | −0.26 (0.07) | −0.057, t −0.81 |
| paper strategy: return, vol, Sharpe | 9.9%, 10.8%, **0.91** | 10.2%, 9.2%, 1.11 | −3.6%, 6.6%, −0.55 |
| Sharpe without 2008-09 and March 2020 | 0.72 | 0.90 | |
| stock leg, bp per s.d.: Thr / Cal in last week | −6.6 / −19.7 | about −16 / −17 | |

Gate: $b_1$ t ≤ −2.5 fails; $b_4$ and the Sharpe ratio pass. Nothing before 1997, as the paper says. The
difference in $b_1$ may come from the inputs (the paper used S&P 500 and Treasury futures; we used the CRSP
market and a fitted zero-coupon bond) or from its macro controls, which the spec dropped.

![signals](figs/C_signals.png)

![calendar, development](figs/C_calendar_dev.png)

## C1 (computed, but moot after the C0 stop)

| θ | round trips | on − off (t) | alpha a year (t) | gate failed |
|---|---|---|---|---|
| 0.10 | 581 | 16.7 bp (4.08) | +4.2% (2.14) | c (needs 2.5) |
| 0.25 | 476 | 20.3 bp (4.00) | +4.0% (2.09) | c |
| 0.50 | 229 | 24.9 bp (3.01) | +1.8% (1.16) | c |

It would have stopped here too. Gate (f) passed: with R5-A's signal in the same regression, $w_t$ keeps
t 3.28 (correlation of the two signals 0.48), so the rebalancing signal is more than the rubber band.
Configurations examined: 2 readings + 2 alignments + 3 thresholds = 7.

## Information only: 2023-03-20 to 2026-11-25 (not a test)

Run after every round 5 pre-registration was committed, θ = 0.10 (the freeze rule's choice). SPY and IEF,
inputs to 15:50.

| | result |
|---|---|
| paper strategy (L15): mean, t, Sharpe | −0.04 bp a day, t −0.04, −0.02 |
| $b_1$, $b_4$ in the test years | +0.16 (t 0.75), −0.03 (t −0.18): no effect |
| long-only rule, L15: total, on − off (t), alpha (t) | +22.3%, 11.1 bp (0.99), −4.3% a year (−1.20) |
| placebo rank | 89th percentile (needs 95th) |
| with R5-A's signal: t on w | −0.13 (overlap, correlation 0.36) |

Against the planned pass rule it would have failed items 1, 2, 4 and 5. The test span (3.7 years) gives the
paper's strategy an expected t of about 2.1 at full size, so a zero is weak evidence that the effect is gone;
here, though, the estimate is zero rather than small.

![coefficients](figs/C_coef.png)

![profile](figs/C_profile.png)

![calendar, test](figs/C_calendar_test.png)

![timing](figs/C_timing.png)

![equity](figs/C_equity.png)

![components](figs/C_components.png)

![placebo](figs/C_placebo.png)

![overlap](figs/C_overlap.png)

## How it would run through IBKR

Two 15:50 snapshots (SPY, IEF); the 27 portfolio weights are rebuilt each day from a stored CSV of daily SPY and
IEF total returns (date, two returns, ex-dates), so a missed day costs nothing. One MOC order a day at most in
SPY, with the same NYSE Arca cutoff question as R5-A (IBKR's page says 15:50 for NYSE markets). Cash account, no
day trades.

## Six context tests

| Test | Result |
|---|---|
| Latency | 15:50 signal; a day late (L1) keeps almost nothing in the information run (+2.2% total) |
| Cost ≥ 3x round trip | development gross 45 bp per round trip at θ 0.10 vs 5 bp: passes |
| Explicit exit | MOC at official closes |
| Robustness | development blocks pass; reproduction of $b_1$ fails |
| Executable via IBKR | yes (cutoff caveat) |
| Account | cash, $2,500, no leverage |

**Which gate decided it:** C0, $b_1$ t −2.13 (need ≤ −2.5). **Most surprising:** the month-end calendar
signal reproduces almost to the decimal, while the threshold signal comes out at half size, and in the test
years both vanish. **What I would test next with my own money:** nothing from this experiment; the month-end
part is better traded in bonds (R5-B). Spend: $0 beyond Task 0.
