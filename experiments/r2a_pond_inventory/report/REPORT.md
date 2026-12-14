# R2-A: does the wide spread in thin names pay for holding the shares?

**Bottom line: STOP at the Stage 1 gate. The spread does not pay for the inventory.** In round 1, E2 found
that a quote alone inside the spread of 8 very thin Nasdaq names earns +7.2 c a share measured against the
mid 2 minutes later. Followed further, that gain fades: it is +4.4 c (t 0.85) at the close and +0.6 c
(t 0.06) at the next close, and against the closing-auction price it is −1.4 c and −4.1 c. In the
inventory simulation, none of the 96 runs (32 rule variants × 3 rival settings) makes money. The best
variant under realistic rivals collects **+$44.6** of spread a name-day and loses **−$54.8** to price moves
on the shares it holds. With the overnight move (+$9.7) and costs (−$1.8), that nets **−$2.3 a name-day**
(t −0.25). No market data was bought (Stage 2 not reached). Spend $0.

## Terms

* **Name-day**: one stock on one trading day. 80 here (8 names × 10 days, 17 to 28 March 2025).
* **Spread**: ask minus bid. **Tick**: one cent, the smallest price step. **Mid**: (bid + ask) / 2.
* **Improving / pennying**: posting a bid one tick above the best bid (or an ask one tick below the best
  ask). A **rival** is someone who then pennies *us*, standing ahead of our order.
* **Markout**: the mid some time after a fill, minus our fill price (for a buy), net of fees: what the fill
  would be worth if we could leave at the mid. It is not an exit: leaving costs the spread.
* **Inventory**: the shares we hold after buying and before selling. **MOC**: market-on-close, a sell in
  the 16:00 closing auction. **NBBO**: the best bid and ask across all US venues.
* **Day-clustered t**: t-statistic that treats each day (all names together) as one observation.

## Stage 0: three free diagnostics

### 0a. Does the E2 markout survive to the close?

![markout](figs/A0_long_markout.png)

| mark | 2 min | 30 min | close | next close |
|---|---|---|---|---|
| Nasdaq mid, c/share (t) | +7.18 (5.41) | +4.13 (1.53) | +4.39 (0.85) | +0.60 (0.06) |
| NBBO mid | +5.95 (5.14) | +2.26 (1.01) | +3.97 (0.77) | +0.34 (0.03) |
| closing-cross price | | | −1.38 (−0.21) | −4.06 (−0.31) |

The short-horizon gain is real and the long-horizon one is noise: the standard error grows from 1.3 c to
11 c, and the point estimate drifts to zero or below. Per-name table: `summary.json` `stage0.0a_by_name`.

### 0b. Does inventory turn over by itself?

* **Passive exit time** (time until later buyers would have lifted our would-be ask for the same size):
  median **2.4 trading hours**, 75th percentile 13 hours. **52%** of fills would not be offset by the close,
  **26%** not by the next close.
* Order flow is one-sided: median |buys − sells| / total over name-days 0.39; the trade-sign
  autocorrelation is 0.52 at lag 1, 0.19 at lag 5, 0.04 at lag 20.

![exit time](figs/A0_exit_time.png)
![flow](figs/A0_flow_persistence.png)

### 0c. What happened to real participants who did the same?

From the order-by-order data: 23,786 improving orders by others; 7,204 were pennied in turn.
Kaplan-Meier pennying time: median **112 s**, 25th percentile 14 s, 10th percentile 2.3 s (58.9% survive
60 s). Only **14.8%** of improving orders were filled. Their markout: +2.4 c at 120 s (t 0.99) and
**−9.5 c at the close** (t −2.0). The spread is at least 4 ticks 98% of the time and at least 10 ticks
93%. 45% of continuous-session volume executes against hidden orders; E2's simulator never counts those
prints as our fills (checked).

![hazard](figs/A0_penny_hazard.png)
![rival markout](figs/A0_rival_markout.png)

| name | improving orders a day | pennying median (s) | share filled | rival markout 120 s / close (c) |
|---|---|---|---|---|
| DJCO | 551 | 81 | 0.09 | −27.2 / −15.6 |
| QVCGP | 153 | 424 | 0.21 | +11.5 / −10.6 |
| DHIL | 376 | 98 | 0.15 | +7.1 / −9.4 |
| OBT | 251 | 324 | 0.07 | +3.2 / +2.9 |
| BFC | 340 | 116 | 0.16 | +6.3 / +4.4 |
| PLPC | 515 | 43 | 0.23 | −1.9 / −26.3 |
| UTF | 143 | 941 | 0.11 | +0.6 / n/a |
| BHFAL | 50 | 1534 | 0.24 | +1.1 / −11.4 |

**Closing-cross identification rule:** the largest side-'N' (no aggressor) trade print in
[16:00:00, 16:00:30) ET in the Nasdaq MBO. No cross on: all 10 UTF days (UTF is NYSE-listed, so its
official close is not a Nasdaq cross) and QVCGP on 2025-03-20.

## Stage 1: the inventory simulator

**Reproduction check (required):** with inventory, rivals and exits off and a 100-share two-sided quote,
the simulator gives **+7.178 c** at 120 s with 3,526 fills; E2 gave +7.18 c with 3,524. Pass (within 0.1 c).

**Grid:** spread trigger (s4t10bp = at least 4 ticks and 10 bp; s10t25bp = 10 ticks and 25 bp) × cap
(Q1, Q3 = 1 or 3 lots of $2,000) × end of day (X2 = sell everything MOC; X3 = carry overnight, sell lots
older than 5 days MOC) × bid filter (none; cooloff = dark 10 min after a bid fill; count = dark while the
last 30 min of trades are ≥ 40% net selling; hawkes = dark while a 2-type Hawkes model expects net selling
above its 70th percentile). Rivals: `none`, `empirical` (the one that counts), `double`.

![grid](figs/A1_grid.png)

Every one of the 96 runs has a negative mean. Mean over the 32 variants: −$6.7 (rivals none), −$5.5
(empirical), −$5.3 (double) a name-day. Best t: −0.25.

**Gate:** at least one variant under `empirical` with mean > 0, median ≥ 0, and mean > 0 with the rebate
at 0. **Failed: no variant qualifies.** Best by t: s10t25bp_Q3_X3_count, mean −$2.28, median $0.00,
t −0.25, rebate 0: −$2.70.

![components](figs/A1_pnl_components.png)

| P&L component, best variant ($ per name-day) | |
|---|---|
| spread captured (mid at fill minus our price) | +44.59 |
| rebate | +0.42 |
| commission and fees | −1.11 |
| intraday price move on inventory | −54.81 |
| overnight price move | +9.71 |
| end-of-day exit (MOC) | 0.00 |
| end-of-sample exit (sell at last NBBO bid) | −1.08 |
| **net** | **−2.28** |

Activity of that variant: 17.9 fills, 112 shares bought and 100 sold a name-day, average holding 3.8
hours, at the cap 21% of the time, 322 messages (18 orders per fill), peak capital $6,800.

![inventory paths](figs/A1_inventory_paths.png)

**Sensitivities of the best variant** (mean $ per name-day, t):

| case | mean | t |
|---|---|---|
| base | −2.28 | −0.25 |
| rebate 0 | −2.70 | −0.30 |
| 2 s latency | −6.19 | −0.67 |
| commission minimum per fill | −7.59 | −0.86 |
| $1,000 lots | −3.24 | −0.71 |
| rivals none / double | −7.55 / −3.45 | −0.75 / −0.37 |
| X1 (cross the spread at 15:59) | −14.69 | −3.37 |
| quotes live at least 30 s | −2.48 | −0.25 |
| no filter (twin) | −4.60 | −0.47 |
| rival seeds 12 to 15 | −6.91, −7.23, −4.04, −5.69 | −0.73 to −0.44 |

**Reading the answers the design thread asked for.** (1) The markout does not survive to the close.
(2) Real pennyers lost 9.5 c a share by the close. (3) Inventory turns over slowly (median 2.4 h, half
not by the close). (4) Rivals `none` is *worse* than `empirical`: when nobody stands ahead of us we take
more fills, and the extra fills are the toxic ones. Rivals take the adverse flow along with the fills.
(5) Filters: `count` helps slightly (best variant), `hawkes` is not better than `count`, and none turns
the sign.

## Deviations from the spec

* **MOC cutoff.** The MOC quantity is fixed at 15:50, and under X2 quoting stops at 15:50 (Nasdaq takes MOC
  orders until 15:50).
* **UTF** has no Nasdaq cross (NYSE-listed): X2 carries its shares to the next day and finally to the
  end-of-sample bid.
* **Daily bars.** `data/screen/ohlcv1d.csv` covers only 3 to 7 March 2025, so the cross was identified from
  the MBO only, not checked against daily bars.
* **Third rival setting.** I also ran `double`, so the grid has 96 rows, not 64.
* **Bug found and fixed before the final run.** The first Stage 1 run left fees and rebate out of the daily
  P&L (they sat in the components only). The numbers above are from the corrected run; the gate failed in
  both runs.

## The three statements

1. **Stop hit:** the Stage 1 gate. Best variant under rivals `empirical`: mean −$2.28 a name-day
   (t −0.25); 0 of 32 variants have mean > 0.
2. **Most surprising:** rivals help. With no simulated competitors the result is worse (−$7.6 vs −$2.3):
   the fills a competitor takes from us are mostly the ones that would have lost money.
3. **Next, if it were my money:** not more of this. The +7 c at 2 minutes is real, but it is a
   short-horizon effect that needs a short-horizon exit, and E2 showed that crossing the spread to exit
   costs 28 c. The only version left would quote both sides for round trips under a few minutes in names
   with two-sided flow. The 0b flow numbers (52% of fills not offset by the close) say those names are rare
   in this set.

## The five context tests

| Test | Result | Evidence |
|---|---|---|
| Latency: 0.5 s and 2 s | fail | best variant −$2.28 (0.5 s), −$6.19 (2 s) |
| Cost: gross ≥ 3x round-trip cost | fail | the spread alone is 44 c per round-trip share against 1.1 c of costs, but after the price move on inventory the gross edge is negative |
| Exit: explicit exit | pass (as a test) | MOC at the closing-cross price, or the NBBO bid at the end of the sample |
| Robustness: separate months | not reached | gate failed on development data |
| IBKR executable | pass (in form) | limit orders on Nasdaq, about 320 messages and 18 orders per fill a name-day, $6.8k peak capital |

Spend: $0 (cap $2.00).
