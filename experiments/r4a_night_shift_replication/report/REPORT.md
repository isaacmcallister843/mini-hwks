# R4-A: the night shift, read once more. Both near misses FAIL on fresh nights

**Bottom line: FAIL for both rules.** The pre-registration was committed (`e76e993`) before any fresh row
was read. The two round 3 rules then ran, unchanged, on 361 nights nobody had looked at: July 2024 to
March 2025 and March to November 2026. The **leveraged-ETF rule** earned **−14.7 bp a day, t −0.92**, and
lost in both blocks. The **tug-of-war rule** earned **−3.4 bp a day, t −0.41**: it was positive on the
backward block and negative on the forward one. The mechanism behind the first rule (more overnight
reversal where leveraged funds are large) **did not replicate**: its coefficient is −8.1 with t −1.24 on
fresh nights, and has the wrong sign on the backward block. Round 3's t of 1.98 was the top of a noisy heap.
Per the pre-registration, **close-to-open trading in single stocks is closed for this project**. No further
backtest of either rule or of any variant will be run.

**Terms** (as in round 3). *Closing / opening auction*: Nasdaq's single-price auctions at 16:00 and 09:30.
*LOC*: limit-on-close order; *MOO*: market-on-open order. *LETF*: a leveraged or inverse single-stock ETF;
it must trade the stock in the direction of the day's move at the close. *F*: the funds' rebalancing
volume divided by the stock's volume. *y*: the stock's return from yesterday's close to 15:50 today.
*Excess return*: the stock minus the equal-weight average of the 400 names that night. *bp*: 0.01%.
*Net per day*: the mean over trade days of each day's average net excess, which is the pre-registered
measure. *t*: that mean over its standard error, with the day as the unit. *Research book*: every selected
name. *Retail book*: the two strongest names, $2,500 each.

## The table (rule × block)

| Rule | Block | Nights | Trades a day | Fill | Gross excess | Plain gross | Market drift | Commission | Auction fees | Other costs | Net / trade | **Net / day** | **t** | Days > 0 | Worst day |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LETF | backward | 173 | 1.3 | 99% | −3.8 | −5.0 | −1.2 | 2.9 | 0.3 | 0.25 | −7.3 | **−17.7** | **−0.62** | 54% | −1,237 |
| LETF | forward | 188 | 7.7 | 99% | 25.8 | 34.5 | 8.7 | 3.6 | 0.7 | 0.30 | 21.1 | **−13.0** | **−0.68** | 54% | −836 |
| LETF | **fresh** | 361 | 4.6 | 99% | 21.8 | 29.2 | 7.4 | 3.5 | 0.7 | 0.30 | 17.3 | **−14.7** | **−0.92** | 54% | −1,237 |
| LETF | development (stand-alone, reference) | 237 | 3.1 | | 17.5 | | | | | | | 23.1 | 1.98 | | |
| LETF | development (stacked run) | 237 | 3.2 | 99% | 15.1 | 9.7 | −5.4 | 3.2 | 0.6 | 0.29 | 11.0 | 22.1 | 1.89 | 60% | −436 |
| LETF | all three | 598 | 4.0 | 99% | 19.7 | 23.2 | 3.5 | 3.4 | 0.7 | 0.30 | 15.4 | −0.7 | −0.06 | 56% | −1,237 |
| Tug of war | backward | 173 | 5.2 | 99% | 12.5 | 19.5 | 7.0 | 3.7 | 1.1 | 0.35 | 7.4 | **8.1** | **0.52** | 57% | −706 |
| Tug of war | forward | 188 | 7.9 | 100% | −7.0 | −3.3 | 3.7 | 3.1 | 0.4 | 0.26 | −10.8 | **−10.4** | **−1.14** | 51% | −612 |
| Tug of war | **fresh** | 361 | 6.6 | 99% | 0.3 | 5.3 | 5.0 | 3.3 | 0.7 | 0.30 | −4.0 | **−3.4** | **−0.41** | 53% | −706 |
| Tug of war | development (stand-alone, reference) | 237 | 6.0 | | 18.3 | | | | | | | 14.7 | 1.90 | | |
| Tug of war | development (stacked run) | 237 | 8.0 | 100% | 14.8 | 14.8 | 0.0 | 3.0 | 0.5 | 0.27 | 11.1 | 11.1 | 1.79 | 58% | −287 |
| Tug of war | all three | 598 | 7.2 | 100% | 6.7 | 9.5 | 2.8 | 3.2 | 0.6 | 0.28 | 2.7 | 3.0 | 0.56 | 55% | −706 |

All figures are in bp. "Other costs" are clearing plus regulatory fees. The development block's own numbers
move a little in the stacked run because its first weeks now have history, as the spec expected. The
stand-alone run reproduces round 3 exactly (Task 0, S4).

![equity](figs/A_equity.png)

## Pass rule (fresh nights only)

| Item | Required | LETF rule | Tug of war |
|---|---|---|---|
| 1 | net per day > 0, t ≥ 2.5 | −14.7 bp, t −0.92 ✗ | −3.4 bp, t −0.41 ✗ |
| 2 | mean > 0 in each block; forward t ≥ 1.5 | −17.7 / −13.0, t −0.68 ✗ | +8.1 / −10.4, t −1.14 ✗ |
| 3 | gross ≥ 3x cost | 21.8 vs 4.5 ✓ | 0.3 vs 4.3 ✗ |
| 4 | net > 0 with auction fees doubled, and without the top 1% of overnight moves | −15.3 / −9.0 ✗ | −4.1 / +3.6 ✗ |
| 5 | retail book: net excess > 0 and plain net > 0 | +$1,796 / +$2,905 ✓ | −$19 / +$1,348 ✗ |
| 6 | real t above the 97.5th percentile of 200 placebo t's | −0.92 vs 1.13 ✗ | −0.41 vs 0.53 ✗ |
| 7 | coefficient on y×F < 0 with t ≤ −2 | −8.1, t −1.24 ✗ | n/a |
| | **Verdict** | **FAIL** | **FAIL** |

![placebo](figs/A_placebo.png)

## Mechanism (reported whatever the verdict)

Coefficient on $y \times F$ (y in %, F a ratio; left side in bp; standard errors clustered by day):

| | next-night excess: c (t) | push into the close: c (t) |
|---|---|---|
| development (stacked) | −15.6 (−3.08) | +4.2 (+2.85) |
| backward | +4.7 (+0.59) | −3.3 (−1.05) |
| forward | −11.1 (−1.44) | +2.1 (+1.55) |
| fresh (both) | −8.1 (−1.24) | +0.1 (+0.05) |

![mechanism](figs/A_mechanism.png)

On the forward block both coefficients have the predicted sign at about half their development size, but
not significantly. On the backward block both have the wrong sign. The quintile plot (exploratory) has no
pattern. The funds grew a lot: from 25 funds on 8 universe stocks in July 2024 to 192 funds on 77 stocks in
October 2026. F did not grow with them (median 0.5% to 2%, 90th percentile 11% to 24%, no trend), so the
pressure per stock did not rise. The effect does not grow with the number of funds.

![growth](figs/A_letf_growth.png)
![by month](figs/A_by_month.png)

## Research book against retail book

The two books disagree, and the disagreement is the most instructive part. On forward nights the LETF rule
made **+21 bp per trade** over 1,446 trades, but **−13 bp per day**. Split by how many names qualified that
night (forward block): nights with 1, 2, 3 to 4 and 5 to 9 names lost −24, −49, −40 and −32 bp per trade
(104 nights). The 65 nights with 10 or more names gained +39 bp per trade over 1,095 trades. Those are broad
sell-off nights that bounced. The pre-registered measure weights nights equally, so the rule fails. Buying
every name would have done better, but that gain is one kind of night (market-wide sell-offs in 2026), not
the fund mechanism, and plain market drift helps: plain gross is 29 bp against 22 bp of excess. The retail
book made +$2,905 on fresh nights ($1,796 over the market). That clears item 5, but it is the same
sell-off bounce.

## The six context tests

| Test | LETF rule | Tug of war |
|---|---|---|
| Latency (decision at 15:50, auction fills) | pass | pass |
| Cost (gross ≥ 3x cost) | pass per trade; irrelevant, the per-day mean is negative | fail |
| Exit (explicit auction exit) | pass | pass |
| Robustness (both blocks, both directions of time) | **fail** | **fail** |
| Executable (LOC/MOO on Nasdaq names) | pass | pass |
| Account (cash account, one position a night) | pass | pass |

## How this would run through IBKR (for the record; nothing goes to paper)

As round 3: LOC at the close, MOO with `tif="OPG"`, decision at 15:50. The LETF rule needs 15:50 quotes for
at most 77 names, which fits in 100 data lines. IBKR's own LOC cutoff for Nasdaq names and whether it accepts
a LOC priced 2% through the market are still not settled by any page found tonight. IBKR's MOC page gives a
general 15-minute rule ([IBKR MOC](https://www.interactivebrokers.com/en/trading/orders/moc.php)). Answer:
**test on paper**, which is now moot.

## Spend and record

Fund bars for both fresh blocks: **$0.06** (cap $0.20). Pre-registration commit: **`e76e993`**. The round
3 code, LETF list and universe were checked byte-identical to `1968dff` at run time
(`summary.json → frozen_files`).

**Appendix (record only; these rules have now been seen on all the data and can never be promoted).**
Fresh nights, net bp a day (t): `P:x<=-3` −1.3 (−0.25); `P:x<=-5` −0.6 (−0.07); `P:z<=-2` +9.7 (+1.59);
`P:letf y<=-3` −6.8 (−0.52); `P:letf y<=-5` +15.7 (+0.98); `T:S20 top10 raw` −4.5 (−0.87);
`T:S20 top10 tstat` −4.5 (−1.14); `T:S20 top2 raw` −0.5 (−0.06); `T:S20 top2 tstat` +2.2 (+0.37);
`T:S60 top10 raw` −2.4 (−0.33); `T:S60 top10 tstat` −4.6 (−0.86); `T:S60 top2 raw` +6.8 (+0.52).
None is above t 1.6.

## Closing items

* **Gate that decided it:** item 1, fresh t ≥ 2.5. The results were −0.92 (LETF) and −0.41 (tug of war),
  and item 2 failed in the forward block alone.
* **Most surprising:** the per-trade mean and the per-day mean have opposite signs in the forward block
  (+21 bp per trade, −13 bp per day): every group of nights with fewer than ten qualifying names lost, and
  only broad sell-off nights gained. Whatever is there is a market-wide bounce, not the fund mechanism.
* **If it were my money:** nothing more on close-to-open in single stocks. What I would keep from this line:
  the official-price panel (cheap, exact) and the discipline that a t near 2 on the best of 14 rules means
  nothing. The one idea worth a fresh look is the "sell-off day" effect (many names falling together bounce
  overnight). But it is a market-wide bet, closer to buying the index after a bad day, which the design log
  already judged underpowered over eight years.
