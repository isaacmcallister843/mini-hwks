# R5-A: the rubber band (hold the index for a day after a week-weighted fall)

**Bottom line: STOP at development gate A1(c).** The published fact reproduces from free data: since 1999 a fall
in the stock index is partly given back over the next days (MAC(5) −0.069, t −2.98 on the US market; −0.100,
t −4.44 on the Nasdaq-100). The long-only rule finds it too: on the days it holds the market, the market
returns **30 bp more** than on other days (t 2.78, at the 1% threshold). But gate (c) asks for **alpha**
(return beyond the market exposure) with t ≥ 2, and the best threshold has t 0.52. Without a pre-registration
there is no test. An information-only look at 2019 to 2026 (not a test, after every round 5 pre-registration
was committed) shows the same picture: the reversal is still there, the alpha is not.

**Terms.** *Index*: the whole US stock market (CRSP, via the French data library) or the Nasdaq-100.
*Reversal*: tomorrow's return tends to have the opposite sign of the last few days'. *Signal* $S_t$ =
$-(4r_t+3r_{t-1}+2r_{t-2}+r_{t-3})/10$, a "week-weighted fall" (positive after falls). *MAC(5)*: the spec's
weekly autocorrelation measure, $\overline{r_{t+1}(4r_t+\dots)}/(5\hat\sigma^2)$; the paper's variance-ratio form
is twice that. *On minus off*: the market's mean return on days the rule holds it minus on days it does not.
*Alpha*: the intercept of the rule's daily excess return (over the bill rate) regressed on the market's; it
asks whether the rule beats the same average market exposure. *L0/L1/L15*: signal from the close and traded at
it (upper bound) / traded a day late / signal from the 15:50 price, traded at the close (the scored version).

## A0: does the paper reproduce? Yes

| Series, period | MAC(5) | t | VR(5)−1 (paper's form) | AR(1) | research strategy Sharpe |
|---|---|---|---|---|---|
| market 1999-03 to 2016 | −0.069 | −2.98 | −0.137 | −0.053 | 0.53 |
| Nasdaq-100 1999-03 to 2016 | −0.100 | −4.44 | −0.200 | −0.074 | 0.86 |
| market 1962 to 1999-03 | **+0.140** | +6.97 | +0.279 | +0.171 | −0.78 |
| paper (S&P 500, after 1999) | | | −0.087 (ETF, since 1993) | | 0.67 |

The sign flip around 1999 is there, as published. Gate passed on both series.

## A1: the long-only rule, 1999-03 to 2018, market, L0, 2 bp a side

| Threshold | round trips | gross per round trip | on − off (t) | alpha a year (t) | beta | gate failed |
|---|---|---|---|---|---|---|
| 0.5% | 361 | 21.6 bp | 9.0 bp (1.51) | −0.5% (−0.24) | 0.36 | b, c, e, f |
| **1.0%** | 153 | 48.3 bp | **30.4 bp (2.78)** | +0.7% (**0.52**) | 0.20 | **c only** |
| 1.5% | 55 | 97.2 bp | 66.1 bp (2.68) | +0.2% (0.17) | 0.14 | c, d |

At 1%: alpha positive in 3 of 4 five-year blocks, on − off t 2.79 without September 2008 to March 2009, and
on − off positive on the Nasdaq-100 (22.9 bp, t 2.16). Everything but alpha passes.

**Why the two measures disagree.** The rule holds the market about 5% of the time, mostly on violent days, so
its beta (0.20) is four times its share of days invested. The regression charges it for that variance-weighted
exposure, and idle cash earns nothing in the scored version, which costs about 1.4% a year of alpha against
a bill rate of about 1.7%. For information only (not a gate): with idle cash in bills, the 1% rule's alpha is
+2.3% a year, **t 1.75**. Still short of 2.0, so the stop does not hinge on the cash rule.

Configurations examined: 3 thresholds x (L0, L1) on the market, 3 on the Nasdaq-100, plus the replication
table: 12.

![profile, development](figs/A_profile_dev.png)

![episodes, development](figs/A_episodes_dev.png)

**The 1987 replay.** On Friday 16 October 1987 the signal was +2.96%, so the 1% rule would have been fully
invested for Monday 19 October (market −17.4%): **−$435 on a $2,500 sleeve** in one day.

## Information only: the test years 2019 to 2026 (not a test)

Same code as the planned A2, run after the R5-B and R5-C pre-registrations were committed, threshold 1%
(the one the freeze rule would have picked). Nothing below changes the decision.

| | SPY | QQQ | book (half each) |
|---|---|---|---|
| MAC(5) (t) | −0.095 (−1.80) | −0.101 (−2.29) | |
| research strategy, L15: mean, t, Sharpe | 0.057 bp, 1.89, 0.48 | 0.096 bp, 2.57, 0.80 | t 2.32, Sharpe 0.65 |

| Long-only rule, book | L0 | **L15** | L1 |
|---|---|---|---|
| total net return | +40.8% | **+48.7%** | +27.3% |
| on − off, bp (t) | 29.1 (1.76) | **36.8 (2.24)** | 20.0 (1.28) |
| alpha a year (t) | −1.9% (−0.86) | **−1.2% (−0.58)** | −3.1% (−1.20) |
| gross per round trip | 54.7 bp | 62.9 bp | 40.4 bp |

Against the planned pass rule it would have passed items 1, 3, 5, 6, 7 and failed 2 and 4 (alpha < 0).
It beat every one of 200 time-shifted placebos (+48.7% against a 95th percentile of +25.0%), the $2,500 retail
SPY sleeve made **+$709** over the eight years (about $89 a year; $1,443 with idle cash in BIL), with a
maximum drawdown of 20% and 6.3 round trips a year. 125 QQQ days near quarterly ex-dates were dropped
(no distribution table). The give-back arrives about evenly overnight (+18.9 bp) and during the next day
(+21.1 bp), against +3.5 and +1.8 bp on other days.

![profile](figs/A_profile.png)

![timing](figs/A_timing.png)

![equity](figs/A_equity.png)

![overnight](figs/A_overnight.png)

![episodes](figs/A_episodes.png)

![components](figs/A_components.png)

![placebo](figs/A_placebo.png)

## How it would run through IBKR

One 15:50 snapshot of SPY, one market-on-close order a day at most, cash account, no day trades (8 of the
entries in the information run fell on the day right after an exit). **Timing problem:** IBKR's MOC page says
orders for NYSE markets (SPY is listed on NYSE Arca) must reach the exchange by 15:50 ET, and elsewhere asks for
MOC orders 15 minutes before the close ([IBKR MOC page](https://www1.interactivebrokers.com/en/trading/orders/moc.php);
[NYSE closing fact sheet](https://www.nyse.com/publicdocs/nyse/NYSE_Auctions_Closing_Process_Fact_Sheet.pdf)).
A filing by Cboe says Arca's own cutoff is 15:59; the sources conflict. Nasdaq (QQQ) takes MOC to 15:55 and
LOC to 15:58 ([Nasdaq closing cross FAQ](https://www.nasdaqtrader.com/content/productsservices/Trading/ClosingCrossfaq.pdf)).
If the 15:45 broker rule applies, the signal must be read at 15:40.

## Six context tests

| Test | Result |
|---|---|
| Latency | passes by construction (15:50 signal, 16:00 fill); L1 keeps about half |
| Cost ≥ 3x round trip | gross 48 bp per round trip at 1% (development) vs 5 bp: passes |
| Explicit exit | MOC in and out at official closes |
| Robustness | 3 of 4 blocks; survives removing 2008-09; **alpha fails** |
| Executable via IBKR | yes, with the MOC cutoff caveat above |
| Account | cash, $2,500, no leverage |

**Which gate decided it:** A1(c), alpha t 0.52 at 1% (need 2.0). **Most surprising:** the timing effect is
large and still alive after 2018 (on − off 37 bp, beating every placebo), yet the alpha is negative: a rule
invested 5 to 8% of the time pays for its cash and its crisis-day beta. **What I would test next with my own
money:** the same rule judged on on − off and placebo rank, with idle cash in a bill ETF, as a fresh
pre-registration on QQQ; that is a design question for round 6, not a rescue of this one.

Spend: $0 beyond Task 0. No PREREG (stopped in development).
