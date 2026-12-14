# R3-A: the night shift (buy in the closing auction, sell in the opening auction, on chosen nights)

**Bottom line: STOP at the A2 gate, both families.** None of the 14 rules reached a day-clustered t of 2
on the development half (March 2025 to February 2026). The closest were the leveraged-ETF rule
(*buy names with leveraged single-stock ETFs that fell at least 3% since yesterday's close, where fund
volume is above the day's median*: +23 bp net excess a day, **t = 1.98**) and the tug-of-war rule
(*buy the top 2% of names by their 60-night overnight habit*: +15 bp, **t = 1.90**). Both clear the cost
test (gross 18 to 22 bp against 4 bp of costs) and both retail books made money, but the gate is binding
and the test half was not read. The mechanism the spec asked about **is visible**: the closing push and
the overnight reversal both scale with leveraged-ETF size (coefficients with t of about +3 and −3), it is
just not large or steady enough per trade to pass on eleven months.

**Terms.** *Closing / opening auction (cross)*: Nasdaq's 16:00 and 09:30 single-price auctions. *LOC*:
limit-on-close order (fills in the closing auction if the auction price is no worse than the limit).
*MOO*: market-on-open order. *Excess return*: the stock's overnight return minus the equal-weight average
of the 400-name universe that night; it removes market drift (round 2's trap). *Plain* return: the stock's
own return, no benchmark. *bp*: basis point, 0.01%. *LETF*: a leveraged or inverse single-stock ETF, which
must trade $A(L^2-L)r$ of the stock at the close (assets $A$, leverage $L$, stock return $r$). *t*: the
mean divided by its standard error; here the unit is the day (the mean of that day's trades), so
$t = \bar d/(s_d/\sqrt{n})$ over $n$ trading days. *Research book*: every selected name; *retail book*:
the two names with the strongest signal, $2,500 each.

## What was run

* Panel: Task 0's development half (400 Nasdaq stocks, 237 days, official cross prices).
* LETF list: `letf_list.csv`, **193 funds on 77 universe stocks**, from the Nasdaq Trader symbol
  directory (fund names carry the ticker and leverage, e.g. "Direxion Daily AAPL Bull 2X ETF"); 109 of them
  traded during the development half (the rest launched later). 51 universe stocks had at least one live
  fund. Fund dollar volume from `EQUS.SUMMARY` daily bars ($0.034). Deviation: the spec asked for issuer
  pages; the directory gives the same fields for live funds but **misses funds that closed before December
  2026**.
* $F$ (the LETF pressure proxy) = $\sum |L^2-L| \times$ fund 20-day median dollar volume / stock 20-day
  median dollar volume. Median $F$ on LETF name-days 0.015, 90th percentile 0.17, 99th 0.59.
* Trade: marketable LOC at the 15:50 ask x 1.02, filled at the official close (fill rate 98 to 100%), MOO
  sell at the next official open. Costs per the README: commission $0.35 minimum or 0.35 c a share,
  clearing, 0.16 c closing-cross and 0.15 c opening-cross fees (the 0.15 c MOO/LOO opening fee is in
  Nasdaq filing SR-NASDAQ-2026-007; the 0.16 c closing fee is R2-C's figure, not re-verified), SEC and CAT
  fees. At $2,500 the round trip is about **4 bp**, so the 3x cost test needs 12 bp gross.

## A1: is there forced selling to lean against?

![overnight by x](figs/A1_overnight_by_x.png)

* **Next night's excess return by today's move** (top row): the decile that fell most since the open,
  relative to SPY, gains +6.3 bp the next night; deciles 2 to 10 are within ±2.5 bp of zero. The error
  bars on the extreme deciles are ±7 bp. A reversal of a few bp, concentrated in the extreme decile, and
  not significant on its own.
* **Push into the close** (bottom row, $\log(C/\text{mid}_{15:50})$, the move from 15:50 into the
  closing auction): the names that fell most since the open drift *up* into the auction (+1.7 bp) and
  the names that rose most drift *down* (−2.2 bp). Across all names that is the opposite of a forced
  push in the direction of the day's move; it shows up only through the LETF interaction below.
* **LETF regression** (pooled, 93,388 name-nights, standard errors clustered by day; $y$ in percent, left
  side in bp):

| Left side | $b$ (slope on $y$) | $c$ (slope on $y \times F$) | What the mechanism predicts for $c$ |
|---|---|---|---|
| next night excess $e^N_{t+1}$ | −0.35 (se 0.65) | **−15.1 (se 5.1)** | negative: more reversal where funds are large. **Yes.** |
| push $\log(C/\text{mid}_{15:50})$ | −0.94 (se 0.45) | **+4.4 (se 1.5)** | positive: funds push the close the way the stock moved. **Yes.** |

  Reading it: at the 90th percentile of $F$ (0.17), a −5% day predicts a push of about −4 bp into the close
  and a reversal of about +13 bp the next night beyond the plain effect. That is the Barbon et al.
  mechanism, alive in 2025-26 single-stock LETFs. But it is confined to the 51 LETF names on big-move
  days.

![LETF](figs/A1_letf.png)

* In the top 100 names, LETF names that fell most today gained **+11.8 bp** (se 6.1) the next night against
  +1.8 bp (se 2.9) for other names.

![tug of war](figs/A1_tug.png)

* **Tug of war.** The top decile of the past-20-night overnight habit earns +10.1 bp the next night and
  −0.4 bp the next day; the bottom decile +1.9 / +1.2. Top-minus-bottom: **+8.2 bp a night** (the paper's
  "about 10 bp"), but the day side is flat (−1.6 bp), not the paper's mirror image, and the curve is
  flat from decile 1 to 8: the effect lives in the top decile.
* **Market drift** (universe mean per day, bp): overnight averaged +0.65 bp, intraday +4.6 bp over the
  half, with big months: March 2025 −33 overnight, April 2025 −55 overnight / +52 intraday (the tariff
  crash and rebound), October 2025 +24 overnight / −21 intraday. Long-only overnight numbers would mostly
  measure these.

## A2: the 14 rules

![rules](figs/A2_rules.png)

| Rule | Trades/day | Gross excess bp | Plain gross bp | Market bp | Cost bp | Net excess bp (per trade) | Net, research book per day | t | Positive days | Retail plain net $ |
|---|---|---|---|---|---|---|---|---|---|---|
| P: x ≤ −3% | 26.8 | 2.9 | −0.8 | −3.6 | 4.2 | −1.3 | 3.9 | 0.92 | 52% | +1,768 |
| P: x ≤ −5% | 9.1 | 5.6 | −5.7 | −11.2 | 4.3 | 1.3 | 8.4 | 1.20 | 56% | +1,432 |
| P: z ≤ −2 | 11.6 | 3.0 | −3.7 | −6.8 | 3.9 | −0.9 | 4.4 | 0.81 | 45% | +1,397 |
| P: LETF, y ≤ −3% | 5.5 | 12.1 | 6.1 | −6.1 | 4.2 | 8.0 | 13.0 | 1.30 | 56% | +2,339 |
| P: LETF, y ≤ −5% | 2.5 | 8.5 | −10.0 | −18.5 | 4.2 | 4.3 | 23.3 | 1.88 | 63% | +1,713 |
| **P: LETF, y ≤ −3%, F > median** | 3.1 | 17.5 | 14.5 | −3.1 | 4.1 | 13.4 | **23.1** | **1.98** | 60% | +3,040 |
| T: S20 top 10% raw | 36.6 | 10.2 | 19.0 | 8.8 | 3.9 | 6.3 | 6.3 | 1.30 | 55% | +2,095 |
| T: S20 top 10% t-form | 36.6 | 7.3 | 16.1 | 8.8 | 3.8 | 3.5 | 3.5 | 0.90 | 55% | +721 |
| T: S20 top 2% raw | 7.3 | 14.1 | 22.9 | 8.8 | 3.9 | 10.2 | 10.2 | 1.36 | 56% | +2,095 |
| T: S20 top 2% t-form | 7.3 | 6.5 | 15.4 | 8.9 | 3.8 | 2.8 | 2.8 | 0.45 | 55% | +721 |
| T: S60 top 10% raw | 29.8 | 10.8 | 17.1 | 6.3 | 3.8 | 6.9 | 7.0 | 1.23 | 58% | +4,931 |
| T: S60 top 10% t-form | 29.8 | 9.5 | 15.9 | 6.3 | 3.7 | 5.8 | 5.8 | 1.22 | 59% | +2,325 |
| T: S60 top 2% raw | 6.0 | 21.9 | 28.2 | 6.3 | 3.6 | 18.2 | 18.4 | 1.80 | 59% | +4,931 |
| **T: S60 top 2% t-form** | 6.0 | 18.3 | 24.6 | 6.3 | 3.6 | 14.7 | **14.7** | **1.90** | 60% | +2,325 |

"Per trade" weights every trade equally; "research book per day" first averages each day's trades, then
averages days (the gate's unit). They differ for the P rules because crash days (April 2025) have many
trades. The worst research-book day was −199 to −701 bp for the P rules and −245 to −478 bp for the T rules.
Retail books for rules that differ only in "top 10%" and "top 2%" are identical (the retail book always
takes the top two names).

**Gate (per family): research-book net excess > 0 and t ≥ 2; gross ≥ 2x cost; retail plain net > 0.**
P family: best t = 1.98 → **STOP**. T family: best t = 1.90 → **STOP**. No `PREREG.md`, no test half.

Closest rule in each family, checked anyway so the design thread can judge how close it was:

| Check | P: LETF y ≤ −3%, F > median | T: S60 top 2% t-form |
|---|---|---|
| Fill rate of the marketable LOC | 99% | 100% |
| Net at $1,000 / $5,000 positions (bp per trade) | 9.1 / 14.6 | 9.8 / 16.0 |
| Net with auction fees doubled | 12.8 | 14.3 |
| Without the 1% most extreme nights (|r^N| largest) | 21.3 a day, t 1.96 | 10.5, t 1.56 |
| Top 100 names only (fits 100 data lines) | 26.8 a day, **t 2.08** | 21.1, **t 2.04** |
| SPY-hedged net (in place of universe-excess) | 8.2 | 13.5 |
| By SPY volatility tercile (low / mid / high), net bp | +53 / −7 / +24 | +23 / +7 / +5 |
| Months with positive net | 7 of 12 | 6 of 9 |
| Retail book, $5,000 margin account (2 x $2,500 every night) | +$3,040 (+61%), 72% positive weeks, worst week −$627 | +$2,325 (+46%), 58%, −$395 |
| Retail book, cash account (one $2,500 sleeve a night) | +$1,316 | +$2,778 |

![components](figs/A2_components.png)

![by month](figs/A2_by_month.png)

The month figure shows why the t stays below 2: the LETF rule's monthly means swing between −57 and
+85 bp, and its −53 bp November 2025 had 115 trades.

**Short side (information only).** Shorting the stocks that rose 3% or more since the open (x ≥ 3%)
lost: −12.3 bp a day net, t −2.9. Big up days kept going overnight in this period.

## IBKR feasibility (section 7)

* Orders: LOC at the close and MOO (`tif="OPG"`) at the open, two orders per position, no cancels.
  Nasdaq accepts MOO/LOO until 09:28 ET (IBKR's MOO page and Nasdaq's opening-cross FAQ agree); R2-C found
  15:58 ET for Nasdaq LOC (Nasdaq's own closing-cross rules). I did not find an IBKR page stating its own
  LOC cutoff or whether it accepts a LOC priced 2% through the market: **[UNCONFIRMED; test on paper]**.
* Latency: decision at 15:50, cutoff 15:58: eight minutes of slack.
* Data: family T needs only official opens and closes (IBKR daily bars, or the Task 0 sources); the
  morning's open is known by 15:50. Family P needs a 15:50 quote for each candidate: the LETF rule only
  needs the 51 LETF names (within 100 streaming lines); top 100 names: t 2.08 above. Alternatives for 400
  names: four rotating batches of 100 between 15:44 and 15:50, a Quote Booster pack ($30 a month), or
  snapshots at $0.01 each (400 a day is about $80 a month).
* Account: overnight holds only, no day trades. In a cash account the morning sale settles T+1, so the same
  dollars cannot be reused that evening; with two alternating $2,500 sleeves only one position a night
  is possible (cash-account rows above).

## Six context tests (closest P and T rules)

| Test | Result | Evidence |
|---|---|---|
| Latency: survives a 0.5 to 2 s delay | pass | decision 15:50, cutoff 15:58 |
| Cost: gross edge ≥ 3x round-trip cost | pass on the mean | 17.5 and 18.3 bp gross vs 4.1 and 3.6 bp cost |
| Exit: explicit exit | pass | official opening-cross price, MOO |
| Robustness: holds across months / regimes | **fail** | 7 of 12 and 6 of 9 positive months; t 1.98 and 1.90 |
| Executable through the IBKR API | pass with caveats | LOC + MOO; IBKR LOC cutoff unconfirmed |
| Account: no leverage, few thousand USD | pass | cash account works at one position a night |

## For the design thread

1. **Gate hit:** A2 gate, both families. Deciding numbers: t = 1.98 (P, LETF F > median) and t = 1.90 (T,
   S60 top 2% t-form) against the required 2.0.
2. **Most surprising:** the LETF mechanism is clearly there in the regression ($c$ = −15 with t ≈ −3 for
   the reversal, +4.4 with t ≈ 3 for the push) even though the trading rule built on it falls just short;
   and the tug-of-war's day side has disappeared while its night side (8 bp) survives.
3. **If it were my money:** I would not trade either. I would extend the LETF rule's history (single-stock
   LETFs grew through 2025, so a test half in 2026 is the natural out-of-sample check) and replace the
   volume proxy for fund assets with real daily fund assets (issuers publish shares outstanding), since
   $F$ is the variable that carries the effect.

Spend: **$0.034** (LETF daily bars; cap $0.30). Dividends ignored; prices not split-adjusted (break flag).
Configurations examined: 14.
