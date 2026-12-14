# E2: looking for a pond (thin names where a passive quote is alone)

**Bottom line.** The pre-registered test **passed**, but the money is not really there. In eight thin, wide-spread Nasdaq names picked on one week, a quote one tick inside the spread earned **+7.2 ¢/share** marked at the mid two minutes later (t 5.4, positive in all 8 names, about $42 per stock-day) on a second, separate fortnight. The stress tests below then show that mark can't be cashed. These names have a national spread of about **38 ¢**, so the "mid" is not a price anyone can exit at. Exiting by crossing the spread turns the result into **−28 ¢/share** (t −6.8). Running the strategy honestly, with inventory and a flat position at the close, gives a mean of **−$50 per name-day**: median −$9, worst day −$1,780, and 39% of days positive. If a single rival pennies ahead of us, the fills dry up and the remaining ones lose money. **Verdict: a real effect in the markout, not a tradeable strategy as specified.** A passive-exit, inventory-aware version is the open question.

![Stress tests](figs/C4_stress.png)

| | |
|---|---|
| Idea | Find names where few market makers compete, so the spread is wide and a passive quote is rarely picked off |
| Screen (W1) | Nasdaq trades + 1-minute quotes, 11–13 March 2025, 885 sampled names → 834 eligible → 39 with lower confidence bound > 0 |
| Confirmation (W2) | MBO, 17–28 March 2025, 8 pre-registered names, 80 stock-days |
| Pre-registered result | net 120 s **+7.18 ¢** (t 5.41), 41 fills/stock-day, 8/8 names positive → **pass** |
| Stress: exit by crossing the spread | **−27.7 ¢** (t −6.8) |
| Stress: inventory, flatten at close | **−$50/name-day** (t −1.6), median −$9 |
| Spend | $3.16 of the $4.70 cap |

---

## 1. Terms

* **Realised spread** of a trade at price $p$ with aggressor sign $\varepsilon$ (+1 buyer, −1 seller): $R_h = -\varepsilon\,(m_{t+h}-p)$. It is what the passive side earned, marked at the mid $h$ seconds later. The screen uses it as a cheap proxy for "what a quote one tick inside would have earned": $\text{inside} \approx R - 1\text{ tick} + \text{rebate} - \text{fees}$.
* **LCB** (lower confidence bound) = mean − 1 standard error. Ranking by LCB rather than by the mean favours names whose good number is not just noise.
* **NBBO**: national best bid and offer, the best prices across all US exchanges. Here it is rebuilt from 15 venues.
* **Inventory**: the shares we hold after fills that don't offset. A market maker must sell what it bought; the mid markout ignores how.
* **Flatten**: close the position, here at 15:59 by crossing the spread (sell at the bid, buy at the ask), paying the 0.30 ¢ taker fee.
* **Pre-registration**: the names, window, test and pass rule were committed to git (`PREREG.md`, commit 4157067) *before* the confirmation data was downloaded.

## 2. Step 0: does the cheap screen measure what the full simulation measures?

On the eight first-study names: the exact realised spread from MBO (−0.35 ¢) matches the simulated inside quote plus one tick (−0.30 ¢), and the one-minute-quote proxy is within 0.17 ¢ of exact for every name. About 39% of volume is hidden (non-displayed) orders, which the screen can't see. **Pass**: the screen is usable.

![Calibration](figs/S0_calibration.png)

## 3. Step 1: the screen

From 4,151 Nasdaq-listed candidates, a free prefilter kept 2,786. A stratified sample of 885 was screened over three days. Pooled, the inside proxy is **−1.41 ¢** (t −19): passive quoting loses on the typical name, as in the first study. No stratum with at least 20 names is positive. The small positive pockets are the thinnest names ($0.2–1M a day) in closed-end funds and preferreds. 39 names had LCB > 0, enough to proceed (the stop rule needed 8).

![Pond map](figs/S1_pond_map.png)
![Spread vs realised](figs/S2_spread_vs_realised.png)

The eight names chosen (at most 4 per stratum):

| Symbol | What | Price | Trades/day | Median spread | W1 inside ¢ |
|---|---|---|---|---|---|
| DJCO | Daily Journal, common | $381 | 98 | **$4.27** | 31.7 |
| QVCGP | QVC preferred | $32 | 109 | 40 ¢ | 12.3 |
| DHIL | Diamond Hill, common | $148 | 167 | 78 ¢ | 7.9 |
| OBT | Orange County Bancorp | $25 | 56 | 32 ¢ | 8.0 |
| BFC | Bank First | $102 | 265 | 41 ¢ | 7.9 |
| PLPC | Preformed Line Products | $123 | 227 | 87 ¢ | 7.6 |
| UTF | Cohen & Steers infrastructure fund | $24 | 30 | 25 ¢ | 5.0 |
| BHFAL | Brighthouse debentures | $21 | 44 | 21 ¢ | 7.7 |

These are not mid-caps with a few cents of spread. They are very thin names with spreads of 20 ¢ to $4. That matters in section 6.

![Top names](figs/S3_top_names.png)

## 4. Step 2: the pre-registered confirmation

Full order-book replay on 17–28 March (disjoint from the screen), same simulator as the first study, 0.5 s latency, all fills, no model:

| | per share |
|---|---|
| spread capture | +29.8 ¢ |
| adverse move by 120 s | −22.5 ¢ |
| rebate − fees | −0.17 ¢ |
| **net at 120 s** | **+7.18 ¢** (t 5.41) |
| net at 300 s | +5.32 ¢ (t 3.3) |
| fills per stock-day / shares per fill | 41 / 23 |
| $ per stock-day | $41.9 |

All 8 names are positive. **Test passed** (needed t ≥ 3, ≥ 5 of 8 names, ≥ $5 a day). Joining the touch instead of improving it is weaker: +3.4 ¢ (t 1.3) with a pessimistic queue, +8.2 ¢ with an optimistic one.

![Confirmation](figs/C1_confirmation.png)
![Markout curves](figs/C2_markout_curves.png)

**Against the national market.** Our simulated quote sits at the NBBO 97% of the time. Marked against the national mid, net at 120 s is +5.7 ¢ (t 4.8); UTF turns slightly negative.

![NBBO check](figs/C3_nbbo_check.png)

**Other venues** (realised spread for the same names, 120 s): Cboe BYX −0.11 ¢, EDGA −0.29 ¢, Nasdaq BX +0.53 ¢ (only 27 trades a day), Nasdaq itself −0.45 ¢. No venue is clearly better after its fee.

![Venues](figs/S4_venues.png)

## 5. Why the markout overstates what can be earned

The markout marks every fill at the mid two minutes later. In a stock with a 1-cent spread that is close to a price you can trade at. In these names the median national spread is **38 ticks**. Buying at bid + 1 tick and "valuing" the shares at the mid assumes you can later sell them half a spread higher than the bid, which you cannot do on demand. Three stress tests (`stress.py`, data already on disk, $0):

**(a) Exit by crossing.** Close each fill $h$ seconds later at the national bid (if long) or ask (if short), paying the taker fee. Net: −26.0 ¢ at 30 s, **−27.7 ¢** at 120 s, −30.2 ¢ at 300 s (t ≈ −6.8). The ~35 ¢ gap from the mid markout is mostly the half-spread paid on exit, plus the taker fee. It is larger than the 19 ¢ median half-spread because the average is pulled up by DJCO, whose spread is several dollars.

**(b) Inventory and a flat close.** Quote both sides all day with a position limit $L$. A side goes dark when the limit is reached, and the remainder is flattened at 15:59 by crossing. P&L per name-day:

| limit | mean | t | median | worst day | best day | days positive | shares/day | open at close |
|---|---|---|---|---|---|---|---|---|
| 100 | **−$49.8** | −1.55 | −$9.2 | −$1,780 | +$1,061 | 39% | 550 | 71 |
| 300 | −$72.7 | −1.54 | −$6.0 | −$2,107 | +$1,247 | 41% | 838 | 186 |
| 1000 | −$154.3 | −2.09 | −$7.4 | −$3,306 | +$1,247 | 44% | 1,142 | 391 |

Bigger limits lose more. Fills are one-sided often enough that inventory piles up, and the close-out at the bid/ask hands back the spread.

**(c) Fill realism** (net at 120 s, mid-marked):

| variant | net ¢ | t | fills/day |
|---|---|---|---|
| as registered | +7.18 | 5.4 | 41 |
| quotes from a 2 s old book | +6.43 | 5.5 | 38 |
| join the touch, last in queue | +3.43 | 1.3 | 9 |
| **one rival pennies ahead of us** (we fill only past its 100 shares) | **−1.07** | −0.2 | 3 |

Latency barely matters. Competition does. The whole edge depends on being alone inside the spread. The day another algorithm does the same, the fills drop from 41 a day to 3, and those 3 are the toxic ones (large orders that sweep through both quotes).

**(d) Capacity.** Even on paper, quoting 100 / 300 / 1000 shares fills only about 1,030 / 1,290 / 1,470 shares per name-day. At +7 ¢ that would be $70–100 a name-day before the exit problem, and the exit problem is larger.

## 6. What it means

* The positive markout is real and out of sample. In very thin names, a quote alone inside a wide spread captures more than the adverse move over two minutes.
* It is not money yet. The mid is not an exit price when the spread is 38 ¢. A market maker earns the spread only when the *other* side also fills passively. These tests did not simulate that well: (b) quotes both sides but flattens by crossing.
* One competitor erases it.

## 7. What later-month data would need to confirm

1. **Persistence.** Both windows are in March 2025. Does the same selection rule pick profitable names in other months, and do these eight stay profitable? (A second screen + confirmation month is about $3.)
2. **A passive-exit, inventory-skewed strategy.** Quote the reducing side more aggressively (skew) and never cross except at the close. This is the version that could actually earn the spread. It needs a proper two-sided simulation with queue position on both sides; the data on disk is enough to build it, and later months are needed to test it.
3. **Queue competition.** Check how often someone else is already inside the spread in these names, from the MBO add/cancel messages (free with the data on disk), and in other months.
4. **Real costs.** IBKR may pass on less than the full Nasdaq rebate, and fees for these specific names (preferreds, closed-end funds) were not confirmed. At 7 ¢ of markout this matters little; at the exit-adjusted numbers nothing helps.

Files: `step0_calibrate.py`, `classify_symbols.py`, `prefilter.py`, `screen.py`, `PREREG.md`, `confirm.py`, `nbbo_check.py`, `venue_check.py`, `stress.py`. Numbers: `report/summary.json`.
