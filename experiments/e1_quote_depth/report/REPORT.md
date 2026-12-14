# E1: where and when to quote in the eight mid-caps we already have

**Bottom line.** No placement of a passive quote, from one tick inside the spread to five ticks behind it, makes money after costs in these eight Nasdaq mid-caps. The best is about **−0.5 ¢/share** at 120 s, and that needs an optimistic assumption about our place in the queue. A Hawkes "surprise" feature does not beat raw excitation counts, and neither beats a plain book-and-flow model. Out of 60 model-gated rules, none passed. **Stop condition 1 is triggered**, so the stage 2 (June) data was not bought. One finding replaces the first report's "reversed sign": fills that come **after recent trading** lose about 0.3 ¢ less than fills that come **after a quiet spell** (t 2.8). The longer the book has been quiet, the worse the fill.

![Depth ladder](figs/L1_depth_ladder.png)

| | |
|---|---|
| Data | Nasdaq MBO (order-by-order), 3–21 March 2025, the same 8 stocks as the first study; test days from 10 March (80 stock-days) |
| Spend | $0.24 (index ETF and other-venue extras). Cap $1.30 |
| Reproduction of the first study | inside quote, 0.2 s latency: net 120 s **−1.441 ¢** (first report: −1.44) ✓ |
| Best placement, all fills | join the touch, optimistic queue: −0.48 ¢ (pessimistic: −1.67 ¢) |
| Best gated rule (of 60) | 1 tick behind, top 10% by model: −0.55 ¢ (t −1.5), 7 fills/day; with a 2 s lag −1.11 ¢ |
| Verdict | **Stop.** H0 not rejected |

---

## 1. Terms

* **Touch**: the best displayed bid or ask. **Depth δ**: our price relative to the touch in ticks. δ = +1 is one tick better than the touch (inside), 0 joins it, −k sits k ticks behind it.
* **Markout** of a fill at price $p$, side $\sigma=\pm1$, horizon $h$: $\text{net}_h = \sigma(m_{t+h}-p) + \text{rebate} - \text{fees}$, where $m$ is the mid. It splits into **spread capture** $\sigma(m_{t^-}-p) > 0$ (what we earn by being passive) and the **adverse move** $\sigma(m_{t+h}-m_{t^-})$ (what the market takes back).
* **Costs** (per share, shown separately everywhere): rebate +0.20 ¢, commission 0.35 ¢, clearing 0.02 ¢. Net of costs, −0.17 ¢.
* **Fill rules behind the touch.** A quote at δ ≤ 0 has orders ahead of it. Under the **pessimistic** rule we are last in the queue: we fill only once every displayed share ahead of us is traded through. Under the **optimistic** rule we fill whenever a trade prints at our price. The truth is in between.
* **Sweep**: one aggressive order that trades through several price levels. Quotes behind the touch are filled only by sweeps.

## 2. Depth: is any placement profitable? (H1)

The ladder above shows the answer: no. Going deeper raises the spread we capture, but the adverse move grows by more. A sweep that reaches us usually keeps going.

![Components](figs/L2_components.png)

| δ | rule | fills / stock-day | capture ¢ | adverse 120 s ¢ | net 120 s ¢ | t |
|---|---|---|---|---|---|---|
| +1 | pessimistic | 386 | 2.21 | −3.51 | **−1.47** | −23.7 |
| 0 | pessimistic | 133 | 1.58 | −3.09 | **−1.67** | −19.5 |
| 0 | optimistic | 385 | 3.21 | −3.51 | −0.48 | −7.9 |
| −1 | pessimistic | 67 | 1.71 | −3.32 | −1.78 | −13.3 |
| −2 | pessimistic | 38 | 1.99 | −3.62 | −1.80 | −8.5 |
| −3 | pessimistic | 23 | 2.40 | −4.08 | −1.85 | −5.7 |
| −5 | pessimistic | 9 | 3.02 | −5.02 | −2.17 | −4.1 |
| +1, 2 s latency | pessimistic | 352 | 2.22 | −3.55 | −1.50 | −24.2 |

Net = capture + adverse + 0.20 rebate − 0.37 fees. t is day-clustered over 80 stock-days.

![Markout curves by depth](figs/L3_markout_curves.png)

## 3. What happened just before the fill

The first report said a trade-imbalance signal worked "with the opposite sign". That wording was wrong. The real contrast is between **recent trading and a quiet book**. Over the 10 s before each fill (read 0.5 s early):

* **quiet** (no trades): 67% of fills, net −1.55 ¢;
* **continue** (recent trades on the same side as the one that fills us): 27%, −1.25 ¢;
* **flip** (recent trades on the other side): 6%, −1.54 ¢.

"Continue minus quiet" is +0.30 ¢ (t 2.8; with a 2 s lag, +0.35 ¢, t 3.2). "Continue minus flip" is +0.29 ¢, but with t only 1.1. The time since the last trade tells the same story: −1.29 ¢ in the most active fifth and −1.64 ¢ in the quietest fifth. A market order that arrives into a quiet book is more likely to be informed. The effect is real, but it is 0.3 ¢ against a 1.5 ¢ hole.

![Quiet vs active](figs/F1_flow_sign.png)

## 4. Does a model pick the good fills? (H2, H3)

A ridge regression predicts the net markout of each potential fill. It is refit walk-forward (5 days train, 1 day test) with nested feature sets: F0 book, flow and time of day; F1 adds raw Hawkes excitation states; F2 adds the Hawkes surprise $\log(\lambda/\mu s)$; F3 adds other venues; F4 adds the index ETF. The out-of-sample Spearman rank correlation with the realised 120 s net (δ = −1, lag 0.5 s) is:

| F0 | F1 raw state | F2 surprise | F3 venues | F4 index | F2 online EM |
|---|---|---|---|---|---|
| 0.059 | 0.057 | 0.055 | 0.052 | 0.050 | about F2 |

All are significantly above zero (t ≈ 3–4), and all are tiny. The extra features add nothing: surprise minus raw is −0.003 (t −0.5). The online (forgetting-factor) estimate equals the batch one within noise. An xgboost challenger did no better (rank correlation 0.01; every rule negative).

![Model](figs/M1_model.png)
![Deciles](figs/M2_deciles.png)

Even the best decile loses money. Across 60 (depth, lag, feature set, quantile) rules, the best is δ = −1, F4, top 10%: −0.55 ¢ (t −1.5), 7 fills a day, positive on 38% of stock-days. It falls to −1.11 ¢ (t −3.3) at a 2 s lag. None passes the gate (positive, t ≥ 2, ≥ 20 fills/day).

## 5. Engine upgrades tested here (shared components)

* **Seasonal (time-of-day) baseline.** $\mu_i(t) = \mu_i s_i(\tau)$ with 13 half-hour bins. Over 120 per-day fits, the share of days with branching ratio above 1 fell from 12 to 5 (target ≤ 3: **not met**), and the mean ratio fell from 0.90 to 0.82. Next-day log-likelihood per event did not improve (−0.0011, t −0.7; seasonal better on 32% of days). It is kept as an option, not as the default.
* **Online forgetting-factor EM.** It matches batch EM on stationary data. After a regime switch it lags: an hour after a jump from 0.4 to 0.6 it reads about 0.50. A discounted batch refit overshoots to about 0.92, because a rate jump looks like near-criticality (the Filimonov–Sornette effect). The spec's 15%-after-one-hour test is kept as a **strict xfail** with this explanation (`tests/test_shared_components.py`).

## 6. What this rules out, and what it does not

* Ruled out: passive quoting in liquid-ish Nasdaq mid-caps at any depth, with any of these features, at retail latency (0.5–2 s). The book is competitive at every depth.
* Not ruled out: being first in the queue at the touch (that needs colocation-level speed); quoting on other venues with different fee schedules (see E2's venue check).

Files: `prepare_days.py`, `run_ladder.py`, `run_model.py`, `xgb_challenger.py`, `seasonal_acceptance.py`, `analyse_stage1.py` (figures). Numbers: `report/summary.json`.
