# R5-A: the rubber band. Hold the index for a day after a week-weighted fall

Slot: best-supported next idea (nothing survived round 4). Folder:
`experiments/r5a_index_reversal/`. Data cap **$0.10** (Task 0 buys the
data). My odds: about 45% that it clears the development gate, about 15%
that it passes the test.

## 1. The idea

Until the 1990s a stock index that rose today tended to rise a little
tomorrow. Since about 1999 it does the opposite: falls are partly given
back within a week. The claim comes with a mechanism (index futures and
ETFs let large traders move the whole index at once, and others are paid to
absorb it), a long sample, and twenty markets.

**Terms.** *Autocorrelation*: the correlation of today's return with an
earlier day's. *Reversal*: negative autocorrelation. *MAC(5)*: the paper's
"multi-period autocorrelation", one number for the reversal over a week
(defined below). *ETF*: a fund that trades like a stock; SPY tracks the S&P
500, QQQ the Nasdaq-100. *MOC*: a market-on-close order, filled at the
closing auction price. *Alpha*, *Sharpe ratio*, *drawdown*: as in round 4
(the return left after subtracting the market's; mean over standard
deviation, annualised; the fall from the highest value so far). *VIX*: the
market's expected volatility from option prices.

**Evidence.**
* Baltussen, van Bekkum and Da, "Indexing and stock market serial
  dependence around the world" (*Journal of Financial Economics* 132, 2019;
  [accepted manuscript](https://personal.eur.nl/vanbekkum/2018%20JFE%20BaltussenVanBekkumDa.pdf),
  read): 20 indexes in 15 countries to December 2016. Before 1999 the
  first-order daily autocorrelation is positive for all 20; after, it is
  negative for 16. A strategy that trades against MAC(5) earns a Sharpe
  ratio of 0.67 on the S&P 500 alone after 2 March 1999 (0.63 across all
  indexes). The reversal is present in futures and ETFs from their first
  day; their Table 3 gives MAC(5) of −0.087 for the S&P 500 ETF since
  January 1993.
* Nagel, "Evaporating liquidity" (*Review of Financial Studies* 25, 2012;
  abstract read): the return to reversal strategies is what liquidity
  providers earn, and it is much higher when the VIX is high.
* Our own rounds, three hints, none of them a test: R2-C found a reversal
  coefficient near −1 on closing deviations; in R4-A's forward block the 65
  broad sell-off nights gained while thin nights lost; in R4-C the shocks of
  peers were followed by moves of the opposite sign.

**Size.** With MAC(5) = −0.087, the regression slope of tomorrow's return
on the signal $S$ below is about 0.145 (derivation: slope $= -\text{MAC}(5)
\times 10/6$). So a week-weighted fall of 1% predicts about +15 bp for the
next day, against a 5 bp round trip. That is the cost test at exactly 3x,
which is why the middle threshold below is 1%.

**Who is on the other side.** Whoever must sell the index in a hurry:
leveraged funds that rebalance in the direction of the day, volatility
targeting funds, investors meeting margin calls. They pay for immediacy;
the buyer is paid for waiting a day.

**Why it may not work.**
* It may have been competed away since the paper's sample ended in 2016.
* The profit is proportional to variance, so most of it comes from a few
  violent months (2008, 2020). A rule that needs a crisis to pay is not
  "consistent"; the gates below ask what is left without them.
* Buying after falls means being long on the worst days too. On Friday 16
  October 1987 this rule would have been fully invested for Monday's −20%.
  That was the earlier regime, but the replay is in the report, in dollars.
* A long-only account earns only the buy half of the paper's strategy.
* Eight test years give this rule an expected t of 1.3 to 1.9 *if the
  effect is still at full size*. A fail is therefore weaker evidence than a
  pass; the report must say so in those words.

## 2. Definitions

Daily total return $r_t$ (close to close). The **weighted fall** at the
close of day $t$:

$$S_t = -\tfrac{1}{10}\,(4r_t + 3r_{t-1} + 2r_{t-2} + r_{t-3}).$$

The paper's measure and its strategy, for replication:

$$\text{MAC}(5) = \frac{\overline{\,r_{t+1}\,(4r_t + 3r_{t-1} + 2r_{t-2} + r_{t-3})\,}}{5\,\hat\sigma^2},
\qquad \text{research strategy return}_{t+1} = S_t\, r_{t+1},$$

with $\hat\sigma^2$ the variance of $r$ over the period, and a Newey-West t
(10 lags) on the mean in the numerator. The research strategy is long after
falls and short after rises, in proportion to $S$.

**The retail rule (long only), three thresholds and no others:**

$$\text{pos}_t = \mathbf 1\{S_t \ge \theta\}, \qquad \theta \in \{0.5\%,\ 1.0\%,\ 1.5\%\}.$$

Buy at the close of the first day the condition holds; stay in while it
holds; sell at the first close it does not. The thresholds are absolute, not
scaled by volatility, on purpose: the expected gain is proportional to $S$
itself, and a small $S$ cannot pay the costs however unusual it is.

**Timing versions** (README): L0 uses $r_t$ to the close and trades at that
close; **L15** replaces $r_t$ by the return from yesterday's close to
today's 15:50 price and trades at today's close (older terms unchanged);
L1 uses the close and trades at the next close.

## 3. Data (all from Task 0)

| Period | Series |
|---|---|
| Development, 1999-03-03 to 2018-12-31 | `mkt` (primary), `ndx`; Stooq SPY and QQQ closes if Task 0's check T7 passed. L0 and L1 only (no intraday prices before 2019). `mkt` includes small stocks whose prices are stale, which pushes its autocorrelation up, against this rule. |
| Test, 2019-01-02 to 2026-11-25 | `spy_tr` with `spy_1550`; `qqq_tr` with `qqq_1550`. L15 scored; L0 and L1 beside it. |
| Risk replay only | `mkt` from 1926 |

Days flagged `*_exflag` (no distribution table): exclude the flagged return
from the signal and the P&L and say how many.

## 4. Stages and gates

**A0: can the paper be reproduced?** On `mkt`, `ndx` (and Stooq SPY if
present), 1999-03-03 to 2016-12-30: MAC(5) with its t, the first-order
autocorrelation, and the Sharpe ratio of the research strategy. Also the
same numbers for 1962 to 1999-03-02 on `mkt` (expected positive MAC).
**Gate:** on at least one series MAC(5) < 0 with t ≤ −2.0 and research
Sharpe ≥ 0.3. Else **STOP**: we cannot reproduce the published fact with
free data, and nothing is built on it.

**A1: the long-only rule on development data** (`mkt`, L0, research costs,
1999-03-03 to 2018-12-31). For each of the three thresholds, the README
statistics. **Gate:** at least one threshold with all of:

| | Required |
|---|---|
| a | net mean return per invested day > 0, and mean gross return per round trip ≥ 15 bp |
| b | on minus off > 0 with Newey-West t ≥ 2.0 |
| c | alpha > 0 with Newey-West t ≥ 2.0 |
| d | at least 60 round trips |
| e | alpha > 0 in at least 3 of the 4 five-year blocks (1999–2003, 2004–08, 2009–13, 2014–18) |
| f | with September 2008 to March 2009 removed, on minus off still has t ≥ 1.5 |
| g | on `ndx`, the same threshold has on minus off > 0 |

None: **STOP**, write the report.

**Freeze** one threshold (highest alpha t; tie: the larger threshold).
Commit `PREREG.md` (text below) before any 2019+ row is read by this
experiment's code.

**A2: the test.** SPY and QQQ, each with its own signal at L15; the book is
half the sleeve in each. Research costs unless stated.

## 5. PREREG text

Fill the bracket and commit as
`experiments/r5a_index_reversal/PREREG.md`.

> **R5-A pre-registration.** Signal
> $S_t = -(4r_t + 3r_{t-1} + 2r_{t-2} + r_{t-3})/10$ on total returns, with
> $r_t$ measured to 15:50 on the decision day (L15). Rule: hold from the
> close of day $t$ to the close of day $t+1$ if and only if
> $S_t \ge$ **[θ]**. Instruments: SPY and QQQ, half the sleeve each, each on
> its own signal. Test period: 2019-01-02 to 2026-11-25. Costs: 2 bp a side
> (research), README retail model for item 6. Three thresholds were
> examined on development data (1999-03-03 to 2018-12-31).
>
> **Pass rule, all required, on the test period:**
> 1. The research strategy ($S_t\,r_{t+1}$, long and short, L15, SPY and QQQ
>    averaged) has mean > 0 with Newey-West t ≥ 1.65, and MAC(5) is negative
>    for both ETFs.
> 2. The frozen long-only rule: net mean per invested day > 0; on minus off
>    > 0 with Newey-West t ≥ 1.65; alpha > 0.
> 3. Mean gross return per round trip ≥ 15 bp (3x the retail round trip).
> 4. Alpha > 0 with costs doubled; on minus off > 0 with 2020-02-20 to
>    2020-04-30 removed; net return > 0 in at least 60% of the calendar
>    years that have 3 or more round trips.
> 5. The rule's total net return is above the 95th percentile of 200
>    shifted placebos.
> 6. Retail account: $5,000, one $2,500 sleeve in SPY, real commissions:
>    net profit > 0.
> 7. Maximum drawdown of the sleeve at most 25%.
>
> If QQQ minute bars were not bought, QQQ is scored at L1 and this is
> stated. No other rule, threshold, instrument or period will be tested.

**Stop conditions.** Fail 1: the index reversal is too weak after 2018 to
see in eight years; closed. Pass 1, fail 2 or 3: real, but too small for a
long-only account; closed. Pass 1 to 5, fail 6 or 7: real, not at this size
or risk; report and stop.

## 6. How this would run through IBKR

* One look a day at 15:50 New York time: the last price of SPY (one
  snapshot quote at $0.01, or the free Cboe One / IEX stream). No market
  data lines to speak of, no tick data.
* At most one order a day: MOC, or a limit-on-close with a wide limit. SPY
  is listed on NYSE Arca, QQQ on Nasdaq. Find the exchange cutoffs and
  IBKR's own cutoff for MOC and LOC on each (the design log has Nasdaq LOC
  at 15:58) and cite the pages. If IBKR's cutoff is earlier than 15:55, say
  what signal time it forces.
* Account: a cash account is enough. Entry with settled cash at one close,
  exit at a later close; no same-day round trips, so no pattern-day-trader
  question. Count how many entries fall on the trading day right after an
  exit (the proceeds are then one day from settled; `PROJECT_CONTEXT.md`
  section 5 marks this unconfirmed).
* Orders a year, and the longest gap between trades (the report should say
  it plainly if the rule is idle for a year at a time).

## 7. What I want back

`report/REPORT.md` (about 150 lines at most) and `report/summary.json`:

* Bottom line and which gate decided it.
* A0: the replication table (MAC(5), t, AR(1), research Sharpe; before and
  after March 1999; each series) beside the paper's numbers.
* A1 and A2: the README statistics per threshold (development) and for the
  frozen rule (test), L15 with L0 and L1 beside it; by five-year block and
  by calendar year; the configuration count.
* `figs/A_profile.png`: mean next-day return against $S$ in ten bins, with
  the line of slope 0.145 for comparison; development and (after the
  PREREG) test side by side. This is the picture of the effect.
* `figs/A_equity.png`: growth of $1 for the rule and for buy-and-hold, log
  scale, invested days marked, test period shaded.
* `figs/A_episodes.png`: one small panel each for October 1987 (`mkt`),
  October 2008, August 2011, February 2018, and after the PREREG March
  2020, 2022, August 2024, April 2025: the index path with invested days
  shaded.
* `figs/A_timing.png`: L0, L15, L1 on the test period.
* `figs/A_overnight.png` (SPY, test period, invested days): the next day's
  return split into close → open and open → close, to see where the
  give-back arrives.
* `figs/A_components.png` and `figs/A_placebo.png`.
* On minus off split by VIX above and below its trailing 252-day median
  (information only; Nagel's claim).
* The 1987 replay: was the rule invested on 1987-10-16, and the loss on
  1987-10-19 for a $2,500 sleeve.
* Dollars: profit a year on a $2,500 sleeve, invested days a year, round
  trips a year, worst day, and the same with idle cash in a bill ETF.
* The IBKR items, the six context tests, spend, the PREREG commit hash.

What I am looking for, in order: (1) is MAC(5) still negative in ETF prices
after 2018, and how much of it is March 2020; (2) the shape of the profile
plot: a line through the origin means a general reversal, a kink at large
$S$ means payment for panic only; (3) what L15 loses against L0, because
that is the price of not being able to trade on the print that defines the
signal; (4) whether the give-back comes overnight (then a morning exit
would do, and the trade is R4-A's cousin at the index level) or during the
next day; (5) honest dollars and idle time.
