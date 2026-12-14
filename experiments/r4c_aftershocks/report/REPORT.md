# R4-C: aftershocks. Price shocks cluster over hours and days, but not in a direction we can trade

**Bottom line.** *Hawkes verdict:* at an hours-to-days clock the model describes *when* shocks come well. It
beats a constant-rate model out of sample in all six test months. About half of all shocks are
"aftershocks" of earlier ones, from the stock itself (a half-life of a quarter of a trading day, about two trading hours, or most of one overnight gap), from the market, and a
little from related stocks (about 14 in 100, with a 1-day half-life). But the peer channel is **mostly
opposite-sign**: a peer's up-shock raises the chance of a down-shock as much as an up-shock, or more.
*Trading verdict:* **STOP at the C2 gate.** None of the 12 closing-auction rules reached t 2. The best was
+10.5 bp a day with t 1.27, and it was the peer-return rule, not the Hawkes rule. The fitted Hawkes signal
was worse than simply counting shocks on every holding period. The forward block's hourly bars were not
bought (no `PREREG.md`).

**Terms.** *Hawkes process*: a model of event times in which each event raises the rate of later events
for a while, like aftershocks. *Excitation*: how many extra events one event causes. *Half-life*: how long
that extra rate takes to halve. *Slot*: one of 8 pieces of a trading day: overnight (previous close to
open), 09:30 to 10:00, five whole hours, and 15:00 to the close. *Shock*: a slot return more than 3
standard deviations from the market's, for that stock and that slot (z ≥ 3 in absolute value), with its
sign. *Peers*: each month, the 10 stocks whose daily returns moved most with this one over the previous 120
days. *Excess return*: stock minus the equal-weight average of the 400 names. *bp*: 0.01%. *t*: mean over
its standard error, clustered by day.

## Data

400 Nasdaq names × 237 development days (2025-03-17 to 2026-02-27), from hourly Nasdaq bars ($0.89) and the
official open and close from the panel. Missing hourly bars: 0.15%. The clock is one unit a trading day:
overnight 0.30, 09:30 to 10:00 0.054, each later slot 0.108, scaled by 1/1.002 to sum to 1. Shocks
are scored from 2025-04-07, once 15 prior days exist. **15,641 shocks** (7,703 up, 7,938 down) in 703,575
scored slots, **2.2%**. That is above the expected 1 to 1.5%, so returns are fat-tailed even after
dividing by their own volatility. Overnight is highest at 3.1%, 15:00 to close lowest at 1.7%. The monthly
rate ranges from 1.1% (December) to 3.1% (January to February 2026). The peer lists make sense: NVDA's
peers in September 2025 were AVGO, CRDO, LRCX, AMD, SMCI, MU, NVMI, MRVL, AMAT and RMBS.

## C0: the picture without a model

![peer path](figs/C0_peer_path.png)

Peers' cumulative excess return after a shock, × the shock's sign, in bp (t):

| Shocks | n | same slot (not tradable) | +1 slot | +8 (one day) | +40 (five days) |
|---|---|---|---|---|---|
| all | 15,566 | **+49.7** | +0.4 (0.43) | **−2.8 (−0.73)** | −6.1 (−0.83) |
| overnight | | +55.5 | +4.2 (0.85) | +1.0 (0.10) | −1.6 (−0.10) |
| intraday | | +48.5 | −0.5 (−0.49) | −3.6 (−0.76) | −7.1 (−0.80) |
| \|z\| ≥ 5 | | +52.4 | +3.0 (1.73) | −3.7 (−0.38) | −19.0 (−1.12) |
| the shocked stock itself (all) | | | −1.1 | −4.9 (−0.72) | −7.2 (−0.67) |

Peers move with the shock **in the same hour** (+50 bp), then nothing. No later step differs from zero at
|t| ≥ 2, so C0's gate condition (a) fails.

![omori](figs/C0_omori.png)

**Omori curve.** Right after a shock, peers' shock rate is about twice normal (×1.9 same sign, ×2.0
opposite sign). It decays to normal in about two trading days. The excess fits an exponential with a
**half-life of 1.1 days** slightly better than a power law (exponent 1.0). **Same-sign and opposite-sign
curves lie on top of each other**: shocks attract shocks in related stocks, not shocks in the same
direction.

## C1: the pooled Hawkes model (frozen engine, `engine-freeze-r2`)

One sequence per stock, six event types (own up/down; peers' up/down with mark 1/10; market up/down with
mark = the share of other names shocked). Fixed half-lives of 0.25, 1 and 5 days, a time-of-day baseline,
parameters shared by all stocks. Same-slot events are ordered own, then peers, then market, so a stock's
shock is never "explained" by a peer's shock in the same hour. The recipe (stacked `R`, summed `tail`,
`mle_fit`) was checked first (`results/validate_recipe.json`). A three-event toy confirms the ordering. The
pooled likelihood of two simulated stocks equals the sum of the engine's own per-stock likelihoods
(−634.858 both). The fit ignores the stacked times. Each pooled fit takes under 1 second.

| Model | sources | log-lik (in sample) | AIC | out-of-sample gain per shock over M0, 6 months |
|---|---|---|---|---|
| M0 | time of day only | −52,343 | 104,690 | 0 |
| M1 | + own shocks | −49,578 | 99,184 | +0.05 to +0.29 |
| M2 | + market | −49,413 | 98,878 | +0.03 to +0.36 |
| M3 | + peers | −49,335 | 98,746 | +0.03 to +0.35; **beats M2 in 4 of 6 months** |
| M3m | M3, marks × min(\|z\|/3, 3) | **−48,887** | **97,850** | best in all 6 months (+0.05 to +0.39) |

![ladder](figs/C1_ladder.png)

**Where shocks come from (M3, whole development block): the main result.**

| Of every 100 … | background | own, same sign | own, opposite | peers, same | peers, opposite | market, same | market, opposite |
|---|---|---|---|---|---|---|---|
| up-shocks | 49 | 13 | 13 | **5** | **8** | 12 | 0 |
| down-shocks | 53 | 14 | 12 | **6** | **9** | 0 | 6 |

![sources](figs/C1_sources.png)

* **Own:** about 26 in 100, almost all at the shortest half-life (0.25 day), *equally* from same- and opposite-sign
  shocks (asymmetry −0.02 up, +0.09 down). A stock's own big move makes another big move likely, in either
  direction.
* **Peers:** about 13 to 15 in 100, all at the **1-day half-life**, with **negative sign asymmetry**
  (−0.18 up, −0.22 down). More shocks come from opposite-sign peer shocks than same-sign ones.
* **Market:** 12 in 100 up-shocks come from market up-shocks; 6 in 100 down-shocks from market down-shocks.
  The market channel is purely same-sign, as expected.
* **Stability (6 refits).** Peer asymmetry, up and down summed: names quarters −0.88, +0.42, −0.61, −0.62;
  date halves −0.92, −0.20. Five of six have the full fit's (negative) sign; one quarter of names is
  positive. Peer share of up-shocks across refits: 8 to 19 in 100. Background: 45 to 57.

![kernels](figs/C1_kernels.png)

**One episode.** INTC jumped on 18 September 2025 (z 26, overnight). Its correlation peers that month were
a loose group (SWKS, GFS, ODFL, CMCSA, NXPI, …). Two peers shocked in the same slot, and over the next five
days the peers had two more shocks, one in each direction. In the lower panel, SWKS's intensity barely moves
at INTC's shock. It jumps on SWKS's *own* shock a day and a half later, which is the model's main channel.

![example](figs/C1_example.png)

**Gate into C2:** (a) failed (C0 at one day: t −0.73 all, −0.38 for |z| ≥ 5). (b) passed *exactly at its
thresholds*: M3 beat M2 in 4 of 6 months, and the peer asymmetry kept its sign in 5 of 6 refits. Note that
the sign it kept is **negative** (opposite-sign spread). So C2 ran.

## C2: does it predict returns? No

Walk-forward: parameters refitted monthly on earlier days. 184 scored days from 2025-06-02. Signals at 15:00
for a 15:50 decision: **G** (Hawkes: expected up minus down shocks in the holding window), **B1** (peers'
return today), **B2** (own return, a control), **B3** (up minus down shocks in the last 8 slots, own + peers
/10). Because C0's one-day path was negative (reversal), **B1 and B3 were sign-flipped once, before any rule
was scored**, as the spec instructs.

Daily cross-sectional slope, bp per 1 standard deviation of the signal (t), all four signals jointly:

| Target | G | B1 (flipped) | B2 own (control) | B3 (flipped) |
|---|---|---|---|---|
| next night | −0.1 (−0.07) | +0.6 (0.28) | **−3.0 (−2.52)** | +0.5 (0.53) |
| next close-to-close | −1.5 (−0.72) | +6.1 (1.72) | −1.3 (−0.55) | −1.4 (−0.71) |
| next close-to-close, top 100 names only | −1.2 (−0.39) | **+9.8 (2.03)** | +0.5 (0.14) | −4.1 (−1.39) |

The only significant slope is the stock's *own* reversal overnight. That is round 3's finding again, and it
is not tradable at this size: R3-A covered it. The peer-reversal slope in the top 100 (t 2.03) is one of 16
cells and did not carry into any rule.

| Rule (signal, hold, selection) | trades a day | gross excess | cost | **net a day** | **t** | retail plain $ |
|---|---|---|---|---|---|---|
| G night top 10% | 40 | 2.6 | 3.9 | −1.3 | −0.51 | +575 |
| G night top 2% | 8 | 0.4 | 3.9 | −3.4 | −0.88 | +575 |
| G day top 10% | 40 | 1.2 | 3.9 | −2.7 | −0.59 | +259 |
| G day top 2% | 8 | −5.9 | 4.0 | −9.7 | −1.08 | +259 |
| B1 night top 10% | 40 | 7.1 | 4.0 | 3.2 | 0.64 | +823 |
| B1 night top 2% | 8 | 4.7 | 4.0 | 0.6 | 0.09 | +823 |
| **B1 day top 10%** | 40 | **14.5** | 4.0 | **10.5** | **1.27** | +1,438 |
| B1 day top 2% | 8 | 12.9 | 4.1 | 8.7 | 0.62 | +1,438 |
| B3 night top 10% | 68* | 4.1 | 3.9 | 1.4 | 0.51 | +2,822 |
| B3 night top 2% | 15* | 4.8 | 3.9 | 2.9 | 0.60 | +2,822 |
| B3 day top 10% | 68* | 2.3 | 3.9 | −1.2 | −0.29 | +89 |
| B3 day top 2% | 15* | 1.3 | 3.9 | −7.2 | −0.94 | +89 |

\* B3 takes a few whole-number values, so ties at the cut-off let in more names. Retail = the top two names,
$2,500 each. Its *plain* dollars include market drift over a rising period.

![rules](figs/C2_rules.png)
![signals](figs/C2_signals.png)

**Hawkes against counting** (G rule minus B3 rule, daily net, bp): night top 10% −2.7 (t −1.09); night top
2% −6.3 (−1.22); day top 10% −1.5 (−0.34); day top 2% −2.5 (−0.23). **The fitted kernel never beats the
count.** This is the fifth time Hawkes has failed to beat a simple baseline, and the first at a clock where
speed does not matter.

**Gate (net > 0, t ≥ 2, gross ≥ 2x cost, retail > 0): no rule passes. STOP.** No `PREREG.md`; the forward
hourly bars ($0.70 cap) were not bought.

## How this would run through IBKR (recorded)

LOC at the close, MOO or a LOC a day later, with a decision at 15:50 from 15:00 prices. The real constraint
is data: the signal needs the 15:00 price of every name and its peers, and 400 names exceed the 100
streaming lines. The top-100 restriction is reported above (peer lists and Hawkes states were *not* redrawn
inside the top 100; it only restricts which names are scored). Alternatives would be a Quote Booster
($30 a month for 100 more lines), $0.01 snapshots (400 a day, about $80 a month), or hourly historical bars
(pacing unconfirmed). All moot.

## The six context tests

| Test | Result |
|---|---|
| Latency | pass (50 minutes of slack) |
| Cost | **fail**: the best gross is 14.5 bp against 4 bp, and not significant |
| Exit | pass (auction exits) |
| Robustness | not reached |
| Executable | doubtful: data lines for 400 names |
| Account | pass (cash account, one position a night or one-day holds) |

**Spend:** $0.89 of $1.00 (development hourly bars). Forward bars: $0 (not bought).

## Closing items

* **Gate that decided it:** the C2 trading gate. Best rule t 1.27 (B1, one-day hold, top 10%) against
  t ≥ 2. C0's continuation test also failed (t −0.73 at one day).
* **Most surprising:** how *symmetric* the clustering is. A stock's big move, and its peers', make another
  big move about twice as likely over the next day. But an up-shock is as likely to be followed by a
  down-shock as by another up-shock. Peers even lean slightly toward the opposite sign. At this clock the
  Hawkes picture is "volatility spreads", not "news spreads".
* **If it were my money:** close the Hawkes line. The sentence for the final report: *at a clock of hours to
  days, a Hawkes model with peer and market excitation describes when large moves come (half of all shocks
  are aftershocks, with a half-life of about a quarter of a trading day for a stock's own and one day for its peers'), but it
  predicts no direction, and a plain shock count does as well; without options, that cannot be traded.*
