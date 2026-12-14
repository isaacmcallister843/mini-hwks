# E3: last-half-hour momentum on the S&P 500, gated by Hawkes reflexivity

**Bottom line.** The published "intraday momentum" effect (the day's return so far predicts the last half hour) is **mostly gone** in SPY over 2019–2026. Trading it every day earns +0.49 bp gross (t 0.7) and **−0.67 bp after costs** (t −0.9). Its R² is 0.08%, against the 1.6% published for 1993–2013. It was positive in 2020 and 2022 and negative in 2024–2026. The Hawkes gate does not rescue it. Across 1,580 days, the branching ratio of the 15:00–15:30 trades does not make momentum stronger: the interaction t is **−1.57**, below the pre-registered threshold of 2, and its sign is the opposite of the hypothesis. **Stop condition 2 is triggered.** Nothing here is tradeable.

![Cumulative](figs/A1_cumulative.png)

| | |
|---|---|
| Stage A data | SPY 1-minute bars, Nasdaq, Jan 2019–Nov 2026, 1,942 kept days ($0.94) |
| Stage B data | SPY trades on Nasdaq, 15:00–15:30 each day, 26 Mar 2020–30 Nov 2026, 1,641 days ($3.90) |
| A1 (trade sign of day-so-far, 15:31→16:00) | gross +0.49 bp, cost 1.17 bp, **net −0.67 bp/day** (t −0.9), Sharpe −0.33 |
| Doubled costs | net −1.84 bp (t −2.5) |
| Test 1: Hawkes n × direction | **t = −1.57** (needed ≥ 2 to continue, ≥ 3 to pass) |
| Test 2: walk-forward, from day 500 | every rule negative; gated −1.13 bp/day vs always-on −1.86 |
| Verdict | **Stop.** |

---

## 1. Terms

* **SPY**: the largest S&P 500 fund, used here as a cheap stand-in for the **MES** micro future that a live version would trade.
* **Basis point (bp)**: 0.01%. The last half hour of SPY moves about 32 bp (standard deviation).
* **Cost**: two MES ticks per round trip (one tick of spread plus commission and exchange fees), about 1.17 bp at these prices. It is subtracted separately everywhere.
* $r_{\text{ROD}}$ = return from yesterday's close to 15:30 (the "rest of day"); $r_{\text{FH}}$ = return to 10:00 (first half hour); $r_{\text{LH}}$ = return from 15:31 to the close (what we can earn).
* **Rules**: A1 = position sign($r_{\text{ROD}}$); A2 = sign($r_{\text{FH}}$); A3 = A1 only when $|r_{\text{ROD}}|$ is above its 60-day median.
* **Branching ratio n**: in a Hawkes model of buy and sell trades, the average number of further trades each trade triggers. Near 0, trading is driven from outside. Near 1, the market is mostly reacting to itself. **Herding h**: same-side triggering minus opposite-side triggering.

## 2. Stage A: is the base effect still there?

| rule | gross bp | net bp | net t | Sharpe | hit rate |
|---|---|---|---|---|---|
| A1 day-so-far | +0.49 | −0.67 | −0.9 | −0.33 | 50.3% |
| A2 first half hour | −0.21 | −1.38 | −1.9 | −0.68 | 48.6% |
| A3 A1 on big days | −0.22 | −0.80 | −1.2 | −0.46 | 48.0% |

![Scatter](figs/A2_scatter.png)

By year, A1's gross return was +0.9, **+5.3**, −0.2, **+3.1**, +0.2, −2.3, −0.6 and −2.8 bp (2019 to 2026). The effect shows up in years of stress (2020, 2022) and is negative since 2024. That fits the hedging story (dealers short options must chase large moves) and the usual decay of a published anomaly.

![By year](figs/A3_by_year.png)
![Cost sensitivity](figs/A4_cost_sensitivity.png)

A1's gross mean was above zero, so stop condition 1 (both A1 and A2 gross ≤ 0) did not trigger and stage B went ahead, as the spec requires.

## 3. Stage B: does reflexivity sharpen it?

For each day, a two-type Hawkes model (buy-aggressor and sell-aggressor trades, four memory scales from 0.1 s to 100 s) was fitted to the 15:00–15:30 Nasdaq trades: about 3,800 events per day after merging same-timestamp prints. 11% of prints, by count and by volume, have no aggressor side and were dropped.

* Mean n is 0.72 and never above 1. Day-to-day autocorrelation is 0.20.
* n is partly just activity: its correlation is 0.50 with the event count and 0.47 with realised volatility. That is why those are controls.
* The online estimate (10-minute half-life, started from the previous day) correlates only 0.54 with the window fit.
* 25% of window fits stopped at the 3,000-iteration EM cap. Since n is only used relative to its own last 60 days, this matters little.

![Branching ratio](figs/B1_branching.png)

**Test 1** (pre-registered): $y = r_{\text{LH}}/\sigma_{60}$ is regressed on $x = \operatorname{sign}(r_{\text{ROD}})$ and on $x$ times each standardised variable (each z-scored against its previous 60 days), with HC1 robust t.

| interaction with direction | coefficient | t |
|---|---|---|
| **n (primary)** | −0.056 | **−1.57** |
| herding h | +0.050 | 1.90 |
| n, no controls | −0.047 | −1.71 |
| online n | −0.032 | −0.89 |
| events / volatility / abs(r_ROD) / imbalance | — | 0.93 / −0.93 / −1.43 / −1.27 |

No variable reaches |t| = 2. The primary coefficient has the opposite sign to the hypothesis: if anything, high reflexivity marks exhaustion rather than continuation. Herding comes closest, at 1.9. It was secondary and one of several, so it is not evidence.

![Test 1](figs/B2_test1.png)
![Quintiles](figs/B4_quintiles.png)

**Test 2** (walk-forward from the 500th day: 1,080 days, July 2022 – Nov 2026). Each day, refit Test 1 on all earlier days and trade only if the fitted gate is positive.

| rule | net bp/day | t | Sharpe | days traded |
|---|---|---|---|---|
| A1 every day | −1.86 | −2.8 | −1.34 | 1,080 |
| A1 gated by Hawkes | −1.13 | −2.2 | −1.05 | 589 |
| A1 gated by controls only | −0.99 | −2.2 | −1.04 | 613 |
| direction = order imbalance | −1.36 | −2.0 | −0.98 | 1,080 |

With costs doubled, all four are worse (−1.5 to −2.8 bp, t −3.2 to −4.2). Gating loses less only because it trades on fewer days of a losing rule. It does no better than gating on the controls.

![Walk-forward](figs/B3_walkforward.png)

## 4. What it means

* Last-half-hour momentum in SPY is not a tradeable edge at retail cost after 2023. Stop condition 5 (a rule with net t ≥ 3 under doubled costs) is not met: every net t is negative.
* Nasdaq trades are only part of SPY's volume, so n here is a thinned, biased-down estimate. It was used only relative to its own history, as specified. A futures (ES) version might measure reflexivity better, but with t = −1.6 and the wrong sign, the spec does not justify paying for it.
* The power statement made in advance still holds: a null here means "no large effect", not "no effect".

Files: `get_bars.py`, `stage_a.py`, `get_trade_windows.py` (now supports `--worker=k/K` for parallel downloads), `stage_b.py`. Numbers: `report/summary.json`.
