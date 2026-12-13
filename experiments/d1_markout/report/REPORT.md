# Passive quoting with a Hawkes toxicity filter: first real-data test

**Bottom line.** A quote one tick inside Nasdaq's spread in eight wide-spread mid-cap stocks loses about **1.1 cents per share** after a 30-second hold (t ≈ −20 across 80 stock-days). The Hawkes toxicity filter does not separate good fills from bad ones at any decision lag. **Stop condition 1 is triggered: stop this version of direction 1.** Two things are worth keeping. First, the losses happen mostly in the first tenth of a second after the fill, which is a speed problem. Second, the simple trade-imbalance baseline does carry information, but with the *opposite* sign to the one assumed.

![When the money disappears](figs/04b_when_lost.png)

| | |
|---|---|
| Data | Nasdaq order-by-order feed (XNAS.ITCH MBO), 3–21 March 2025, 8 stocks, 15 trading days each |
| Test set | 32,991 simulated fills on 80 out-of-sample stock-days (10 test days × 8 stocks) |
| Net P&L, 30 s hold | **−1.07 ¢/share** (95% CI ±0.11), calm half −1.13 ¢ |
| Filter effect (calm − toxic), 30 s, decided 0.2 s early | Hawkes −0.09 ¢ (t = −1.2), trade imbalance −0.15 ¢ (t = −2.2) |
| Databento spend | about $1.45 of the $5 budget |

---

## 1. The finance you need, in math terms

A **limit order book** is two sorted multisets of resting orders: **bids** (offers to buy at price ≤ $p$) and **asks** (offers to sell at price ≥ $p$). Prices live on a grid of **ticks** ($0.01 for these stocks). Write $b_t$ for the best (highest) bid and $a_t$ for the best (lowest) ask.

* **Spread** $s_t = a_t - b_t$, and **mid** $m_t = (a_t + b_t)/2$. The mid stands in for "the price" at time $t$.
* A **market order** (an *aggressor*) trades immediately against the best resting orders. The side that rests is the **maker** and the side that crosses is the **taker**. Exchanges pay makers a small **rebate** per share and charge takers a fee, and a retail broker also charges a commission.
* **Market making** means resting on both sides and earning roughly the spread. The risk is **adverse selection**: you tend to be filled exactly when someone knows the price is about to move through you. A buyer who lifts your ask just before the price jumps up has "picked you off". Order flow that does this is called **toxic**.
* The **markout** of a fill measures this. For a fill at price $p$ with sign $\sigma = +1$ if we bought and $-1$ if we sold:

$$
\underbrace{\sigma\,(m_{t+h} - p)}_{\text{gross}_h} \;=\; \underbrace{\sigma\,(m_{t^-} - p)}_{\text{spread capture}\;>\;0} \;+\; \underbrace{\sigma\,(m_{t+h} - m_{t^-})}_{\text{adverse move}_h}
$$

and $\text{net}_h = \text{gross}_h + \text{rebate} - \text{fees}$. Spread capture is what quoting inside the spread earns. The adverse move is what the market takes back. The strategy needs $\mathbb{E}[\text{net}_h] > 0$.

* **NBBO** (national best bid and offer) is the best price across all US exchanges. Our book is Nasdaq's alone, so Section 9 checks how much that matters.

## 2. The question and the stop conditions

If we had posted one tick inside the spread, would the fills have made money after costs? And does a Hawkes forecast of one-sided order flow pick out the good fills *out of sample*? Both stop conditions were fixed in the README before any results:

1. Unfiltered net markout is deeply negative **and** the calm half does not get above zero in walk-forward testing: **stop**.
2. The filter works at 0 s decision lag but not at 0.2 s: the idea needs speed that a retail setup lacks: **stop**.

## 3. Data and universe

Stocks were screened on Nasdaq's own book. I kept names priced $30–300 with $3–15M a day of Nasdaq dollar volume. From 4 March minute bars, I kept those whose median spread was 3–15 ticks and at least 3 ticks in 90% or more of minutes. Then I took the 8 with the most shares traded. They are ordinary mid-caps around $30–36, not especially volatile. Their spread is wide because few people quote them on Nasdaq.

![Universe](figs/01_universe.png)

About 15,000 book events a day per stock: 10% market orders, 57% limit-order adds at the best price, 33% cancels at the best price.

## 4. What is simulated

1. **Book.** Replay every MBO message (add, cancel, modify, trade, fill) to rebuild Nasdaq's best bid and ask. I checked on real data that a trade arrives as T, then F, then C for the resting order, which is the order the event encoder assumes.
2. **Quote.** Using the book as it was 0.2 s ago, if the spread was at least 3 ticks, quote bid $= b + 1$ tick and ask $= a - 1$ tick, for 100 shares.
3. **Fill.** A real market sell that hits Nasdaq's bid would have hit ours first, because we were alone at a better price. After a fill, that side stays dark for 0.2 s. Inventory is ignored.
4. **Markouts** at 5, 30 and 120 s, plus a fine grid from 0.1 s to 300 s.

![Four minutes of ATAT](figs/02_anatomy.png)

### The toxicity model

Six event types $c \in \{\text{MO}^\pm, \text{LO}^{\text{bid/ask}}, \text{CX}^{\text{bid/ask}}\}$ follow a marked multivariate Hawkes process with three fixed decay rates $\beta_k \in \{1, 0.1, 0.01\}\,\mathrm{s}^{-1}$:

$$
\lambda_i(t) = \mu_i + \sum_{j}\sum_{k=1}^{3} \alpha_{ijk}\,\beta_k \sum_{t_m < t,\; c_m = j} w_m\, e^{-\beta_k (t - t_m)}, \qquad w_m = \text{log-size mark}.
$$

EM fits $\mu \in \mathbb{R}^6$ and $\alpha \in \mathbb{R}^{6\times6\times3}$ on the previous 5 days. At time $t_{\text{fill}} - \ell$ (decision lag $\ell$) the model forecasts, cascade included, the expected counts $E_c$ of each event type over the next 5 s, through a matrix exponential. For a bid fill the score is

$$
\text{tox} = \frac{(E_{\text{MO}^-} + E_{\text{CX}^{\text{bid}}}) - (E_{\text{MO}^+} + E_{\text{CX}^{\text{ask}}})}{\text{sum}} \in [-1, 1],
$$

which is predicted selling pressure against us. Ask fills mirror it. The **baseline** is the same ratio built from realised signed market-order volume over the last 10 s, with nothing fitted. A fill is "toxic" if its score exceeds the median score of the *training* days' fills at the same lag.

## 5. Result 1: the fills lose money, and fast

![Waterfall](figs/03_waterfall.png)

On average we capture 2.16 ¢ of spread, and the market takes back 2.56 ¢ within 5 s, 3.12 ¢ within 30 s and 3.51 ¢ within 120 s. Rebate minus stand-in fees costs another 0.17 ¢. Net is **−0.56 / −1.07 / −1.44 ¢** at 5 / 30 / 120 s, with t-statistics of −11, −20 and −23. Here t is the day-clustered mean divided by its standard error over the 80 stock-days.

![Markout curves](figs/04_markout_curves.png)

The markout curve shows *when* the loss happens. At 0.1 s after the fill the mid has already moved 2.19 ¢ against us. That is the whole spread capture, so gross P&L is about zero after a tenth of a second. The top figure splits it up:

* **−0.62 ¢: the trade's own impact.** The market order that filled us also emptied Nasdaq's best level.
* **−1.59 ¢: reaction within 0.1 s.** Other quoters reprice almost immediately. That is faster than a retail round trip, and this is where adverse selection really lives.
* **−0.85 ¢: slow drift from 0.1 s to 30 s.**

**Is the loss an artefact?** The simulation is pessimistic in one respect. For a trade of 100 shares or fewer (76% of fills), our quote would have absorbed the whole trade, and the impact on Nasdaq's book would not have happened. Crediting all of that impact back still leaves **−0.60 ¢/share (t = −10)**. The right-hand panel of the top figure shows this. In other respects the simulation is optimistic: a real quote changes others' behaviour, real queue position is worse than "alone at the top", and Section 9 shows the Nasdaq-only view adds about 0.3 ¢ of flattery. The sign of the result is robust.

## 6. Result 2: neither filter rescues it

![Calm vs toxic per stock](figs/05_per_symbol.png)

For every stock the calm half loses money too: Hawkes calm half −1.13 ¢ (t = −18.5). **Stop condition 1 is met.**

![Each out-of-sample day](figs/08_daily_scatter.png)

Day by day, the calm half beats the toxic half on only 44% of stock-days for both scorers, which is a coin flip.

![Deciles](figs/07_deciles.png)

Ranking fills by score within each day shows why. The Hawkes score is essentially flat across deciles: rank correlation with the 30 s move is +0.025. The trade-imbalance score is informative but **backwards**: its "calmest" decile is the worst (−4.9 ¢) and its "most toxic" decile is the best (−2.1 ¢), rank correlation +0.041 (t = 5.1). A positive correlation means a higher "toxicity" score went with a *better* outcome for us.

The reading: a fill that arrives *against* the recent flow sees the price bounce back. One example is a sell hitting our bid after a burst of buying. A fill that arrives *with* the recent flow, the continuation of a one-sided burst, is the one that gets run over. This is short-term momentum in flow. The filter's sign convention assumed the opposite. The Hawkes score leans the same backwards way, only more weakly (its rank correlation is also positive).

## 7. Lag sweep

![Lag sweep](figs/06_lag_sweep.png)

The calm-minus-toxic gap is tested at decision lags of 0, 0.2, 0.5, 1 and 2 s. Hawkes stays within noise of zero at every lag and horizon, even at 0 s, so stop condition 2 is moot: there is no effect at zero lag to lose. The baseline's gap is negative at every lag and barely decays out to 2 s: −0.15 ¢ at 0.2 s and −0.21 ¢ at 2 s for 30 s holds. That slow decay is the one encouraging fact here, because a signal that survives 2 s of staleness is usable without colocation.

## 8. Parameter stability across days

![Stability](figs/09_stability.png)

I fitted the Hawkes model on each of the 120 stock-days separately.

* The **branching ratio**, the spectral radius of $n_{ij} = \bar w \sum_k \alpha_{ijk}$, is the share of events "caused" by earlier events. It averages **0.90** with a typical day-to-day standard deviation of 0.09. On 12 of 120 days it exceeds 1, which means the fitted process is non-stationary. Most likely these are days whose activity trend (busy open, quiet lunch) a constant $\mu$ cannot absorb, so the excitation term soaks it up.
* The structure is stable and sensible. Market buys trigger market buys (0.55) and bid adds (1.22, the book refilling behind a rising price), mirrored for sells. Large entries vary by about **30%** day to day, small ones much more, and baselines $\mu$ by about 38%.

The model is therefore well identified in its large entries. Its failure as a filter is not instability. The forecast it produces, near-term flow imbalance, simply does not predict markouts in the assumed direction.

## 9. Robustness

**Nasdaq-only book versus the national best quote.** I also pulled top-of-book from Cboe BZX, NYSE Arca and NYSE for the 10 test days ($0.11) and rebuilt a 4-venue best bid and offer.

![NBBO check](figs/11_nbbo.png)

* At 99.7% of fills our quote was at or better than every other venue's best price, and strictly better at 98.7%. The fills are therefore not "behind the NBBO". Any order that reached Nasdaq's book at our price would plausibly have reached us.
* Measured against the 4-venue mid, spread capture drops from 2.15 ¢ to **1.84 ¢**. The Nasdaq-only view *flatters* the strategy by about 0.3 ¢/share, so the true result is worse.
* Still missing: EDGX, IEX, MEMX and the dark pools. About a third of traded volume on a sample day hit hidden Nasdaq orders, which the event model cannot see.

**Costs.** The fee numbers are stand-ins: 0.35 ¢ commission plus 0.02 ¢ clearing, against a 0.20 ¢ rebate.

![Costs](figs/10_costs.png)

Even with a top-tier net rebate of 0.3 ¢/share, about what large market makers get, the calm half loses about 0.65 ¢. Costs are not the problem. Gross P&L at 30 s is already −0.90 ¢.

## 10. What this means, and what to try next

1. **Stop this version.** Quoting one tick inside a wide Nasdaq spread, with or without a flow filter, is adversely selected within 100 ms. Faster participants reprice before any retail-latency strategy can react.
2. **The backwards signal is the lead.** Treat "fill arrives against recent flow" as the *good* state. A walk-forward test with that sign fixed in advance, and with only the training-day threshold, is cheap to run on the data already downloaded. The decile figure uses within-day ranks, so its −4.9 vs −2.1 ¢ spread is in-sample. It needs that proper test before anyone gets excited. Even its best decile only roughly breaks even before costs at 30 s, so on its own it would make losses smaller, not turn a profit.
3. **Model changes, if the Hawkes route continues.** Use a time-varying baseline $\mu(t)$, since 12 of 120 days fitted as explosive. Fit the score's direction rather than assume it. Forecast the mid move directly, for example as a regression on the Hawkes state, instead of a flow ratio.
4. **Simulation upgrades before any re-test.** Model queue position, quote only at 4+ tick spreads (the money is in the 0.1 s reaction, so wider spreads give more cushion), and add the other venues to the book.

## Reproduce

```powershell
.venv-arm\Scripts\python experiments\d1_markout\run_full_study.py --data-dir data\mbo\XNAS.ITCH --symbols ATAT VITL ZLAB DRS WSBC SRRK CRNX FORM
.venv-arm\Scripts\python experiments\d1_markout\make_report_figures.py
```

The run takes about 20 minutes on 8 cores. Numbers are in `summary.json` and fill-level results in `../results/` (not in git; regenerate them). Download scripts are in `experiments/d1_markout/data_scripts/`. Downloads run from the x64 venv because `databento` has no Windows ARM wheel.
