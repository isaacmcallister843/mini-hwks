# R5-C: ahead of the rebalancers. Hold the index on days when 60/40 funds must buy stocks

Slot: dark horse, from a 2025 paper. Folder:
`experiments/r5c_rebalancing_pressure/`. Data cap **$0.10** (Task 0 buys the
data). My odds: about 60% that the paper reproduces on free data, about 40%
that the long-only version clears the development gate, about 12% that it
passes the test.

## 1. The idea

Pension funds, target-date funds and balanced funds hold stocks and bonds
in fixed proportions, often 60/40. When stocks rise faster than bonds the
stock share drifts above 60% and the fund must sell stocks and buy bonds to
get back; when stocks fall it must buy them. Trillions of dollars follow
rules like this, the rules are public, and the drift can be computed by
anyone from two daily returns. The paper claims the resulting trades move
the index by a predictable amount the next day.

**Terms.** *Rebalancing*: trading back to target weights. *Threshold
rebalancing*: trade when a weight is more than some distance from its
target. *Calendar rebalancing*: trade on a schedule, here month-end.
*Target-date fund (TDF)*: a retirement fund with a fixed stock/bond mix for
each retirement year; the default in most US workplace plans since 2006.
*Front-running* (the paper's word): trading before a predictable order, in
the same direction. Nothing private is used; the signal is two public
returns.

**Evidence.** Harvey, Mazzoleni and Melone, "The unintended consequences of
rebalancing" (NBER working paper 33554, 2025;
[NBER page](https://www.nber.org/papers/w33554); a
[public copy](https://afajof.org/management/viewp.php?n=144452) was read in
full). Daily data, 10 September 1997 to 17 March 2023.
* Two signals built from a simulated 60/40 portfolio (section 2 below). A
  one-standard-deviation rise in the Threshold signal lowers next-day stock
  returns by about 16 bp and raises bond returns by 4 bp; the Calendar
  signal does the same (17 bp and 2 bp) in the last week of the month only.
  t-statistics about 4. The effect is gone within two weeks.
* It holds with controls for momentum, the VIX and sentiment, and it
  absorbs a plain 5-day reversal signal.
* Nothing before 1997 (their Table 4: coefficient −0.016 for 1961–1997
  against −0.37 after), which fits the growth of these funds.
* A strategy in S&P 500 and 10-year Treasury futures, long one and short
  the other by the signals, earned 10.2% a year at 9.2% volatility, a
  Sharpe ratio of 1.11 (0.90 without September 2008 to March 2009 and March
  2020; about 1 after costs). It earned 16.5% a year when the VIX was above
  its median and 3.9% when below.
* Weekly futures positions, daily institutional trades and fund flows all
  show the named investors trading in the predicted direction. Pension
  managers told the authors they know they are front-run.

**Who is on the other side.** The beneficiaries of those funds. The authors
put the cost at $16 billion a year. The predictable order is the fund's
mandate, not a mistake it can easily stop making.

**Why it may not work.**
* It is one paper, two years old, whose two key choices (which thresholds
  to average, which days of the month count) were made on the same sample
  that produced the result. The authors report that a first-half
  calibration gives similar results; we cannot check more than that.
* Hedge funds already do this ("a widely used strategy", in the paper's own
  interviews), and publication invites more.
* We keep one leg of four: long stocks only. No short stocks, and the bond
  leg is worth 2 to 4 bp.
* The honest out-of-sample period is 3.7 years. If the effect is still at
  full size the paper's own strategy has an expected t of about 2.1 over
  that span, so the test has roughly a two-in-three chance of seeing a true
  effect and a fail will not prove it gone. The report must say so.
* It overlaps with R5-A: stocks are underweight after they fall. Gate (f)
  below asks whether this is more than the rubber band.

## 2. The signals, exactly

Inputs: daily stock return $R^S_t$ and bond return $R^B_t$. The drift of a
weight $w$ over one day:

$$D(w; R^S, R^B) = \frac{w\,(1+R^S)}{w\,(1+R^S) + (1-w)\,(1+R^B)}.$$

**Threshold signal.** For each distance
$\delta \in \{0, 0.1\%, 0.2\%, \dots, 2.5\%\}$ (26 values) keep a weight
$w^\delta$, started at 0.60:

$$\text{sig}^\delta_t = D(w^\delta_{t-1}; R^S_t, R^B_t) - 0.60, \qquad
w^\delta_t = \begin{cases} 0.60 & \text{if } |w^\delta_{t-1} - 0.60| \ge \delta \\ D(w^\delta_{t-1}; R^S_t, R^B_t) & \text{otherwise,} \end{cases}$$

$$\text{Thr}_t = \tfrac{1}{26}\textstyle\sum_\delta \text{sig}^\delta_t .$$

This is the paper's appendix B as written: the reset happens the day after
the breach. Checks from the paper's text: the $\delta = 1.1\%$ portfolio
rebalances about 12 times a year and the $\delta = 2.5\%$ one about 4; a
day on which stocks beat bonds by 10% moves the signal by about +2.3
percentage points. If the counts are far off, use the other reading (reset
on the breach day itself: $w^\delta_t = 0.60$ if
$|D(\cdot) - 0.60| \ge \delta$), and say so. Choose between the two
readings on these counts only, never on returns.

**Calendar signal.** One weight $w^C$, started at 0.60, drifting every day
and reset to 0.60 on the first trading day of each month (that is, the
weight at the last close of the month is still the drifted one):

$$\text{Cal}_t = D(w^C_{t-1}; R^S_t, R^B_t) - 0.60, \qquad
w^C_t = \begin{cases} 0.60 & \text{if } t \text{ is the first trading day of a month} \\ D(w^C_{t-1}; R^S_t, R^B_t) & \text{otherwise.} \end{cases}$$

**Month-end flag.** $\text{wk4}_t = 1$ when day $t$ is one of the last five
trading days of its month (`eom_k[t]` ≤ 4).

**The paper's regression** (their equation 4, without the macro controls):

$$R^S_{t+1} - R^B_{t+1} = a + b_1 \text{Thr}_t + b_2 \text{Cal}_t + b_3 \text{wk4}_t + b_4\, \text{Cal}_t \text{wk4}_t + b_5 \text{Mom}_t + b_6 (R^S_t - R^B_t) + \varepsilon,$$

with $\text{Mom}_t$ the average of the signs of the trailing stock-minus-bond
return over six horizons (days $t-19$ to $t-10$; and the last 21, 42, 63,
126 and 252 days), as I read their table note. Heteroskedasticity-robust
standard errors, as in the paper.

**The paper's strategy weight** (their section 4):

$$\text{CalMod}_t = \begin{cases} \operatorname{sign}(-\text{Cal}_t) & \text{wk4}_t = 1 \\ \operatorname{sign}(\text{Cal}_{t-4}) & t \text{ is the first trading day of a month} \\ 0 & \text{otherwise,} \end{cases}
\qquad w_t = \tfrac12\left(-\frac{\text{Thr}_t}{1.5\%} + \text{CalMod}_t\right),$$

$$\text{paper strategy return}_{t+1} = w_t\,(R^S_{t+1} - R^B_{t+1}).$$

The alignment of the month-end days is my reading of two sentences. In C0
only, also run the alignment shifted one day earlier ($\text{wk4}_t = 1$
when $1 \le$ `eom_k[t]` ≤ 5, the first-day term moved with it), and keep
the one whose $b_4$ t-statistic is closer to the paper's −3.8. Count it as a
configuration.

**The retail rule (long stocks only), three thresholds and no others:**

$$\text{pos}_t = \mathbf 1\{w_t \ge \theta\}, \qquad \theta \in \{0.10,\ 0.25,\ 0.50\}.$$

Roughly: 0.50 needs the month-end signal and the threshold signal to agree
that funds must buy, or a very large fall alone; 0.25 needs one clear
signal; 0.10 any moderate one. Timing versions L0, L15, L1 as in the
README; at L15 both $R^S_t$ and $R^B_t$ are measured to 15:50.

## 3. Data (all from Task 0)

| Period | Stocks | Bonds |
|---|---|---|
| Development, 1997-09-10 to 2023-03-17 (signals started in 1990 to warm up) | `mkt` | `tsy10` |
| Earlier, for the regime check only | `mkt` from 1972 | `tsy10` |
| Test, 2023-03-20 to 2026-11-25 | `spy_tr`, `spy_1550` | `ief_tr`, `ief_1550` |

For the test, run the recursions on `mkt` and `tsy10` to April 2018 and on
`spy_tr` and `ief_tr` from May 2018, so the weights are warm by 2023. IEF
moves about 0.7 as much as `tsy10`; that changes the signals slightly and
is left as it is (a live trader has ETF prices, not fitted yields). If IEF
minute bars were not bought, $R^B_t$ on the decision day is set to zero at
L15.

**This experiment may read 2019 to March 2023 only after the R5-A and R5-B
PREREG files are committed** (or those experiments have stopped).

## 4. Stages and gates

**C0: can the paper be reproduced?** The regression above on 1997-09-10 to
2023-03-17 and on 1972 to 1997-09-09; the paper strategy's annual return,
volatility and Sharpe ratio; the same Sharpe ratio without September 2008
to March 2009 and March 2020. Beside each number, the paper's (Table 4
column 3: $b_1 = -0.37$, s.e. 0.11; $b_4 = -0.26$, s.e. 0.07; Table 6:
Sharpe 1.11). Also the stock leg alone: $R^S_{t+1}$ minus the bill return
on the same right-hand side, in bp per standard deviation of each signal
(paper: about 16 and 17). **Gate:** $b_1 < 0$ with t ≤ −2.5, $b_4 < 0$ with
t ≤ −2.5, and the paper strategy's Sharpe ratio ≥ 0.6. Else **STOP**.

**C1: the long-only rule on development data** (`mkt`, L0, research costs,
1997-09-10 to 2023-03-17). The bar is higher than in R5-A because this is
the paper's own sample. **Gate:** at least one threshold with all of:

| | Required |
|---|---|
| a | net mean return per invested day > 0, and mean gross return per round trip ≥ 15 bp |
| b | on minus off > 0 with Newey-West t ≥ 2.5 |
| c | alpha > 0 with Newey-West t ≥ 2.5 |
| d | alpha > 0 in at least 4 of the 5 blocks (1997-09 to 2002, 2003–07, 2008–12, 2013–17, 2018 to 2023-03) |
| e | with September 2008 to March 2009 and March 2020 removed, on minus off still has t ≥ 1.5 |
| f | more than the rubber band: in a regression of $R^S_{t+1}$ on $w_t$ and R5-A's $S_t$ together, the coefficient on $w_t$ has t ≥ 2.0 |

None: **STOP**. If only (f) fails, the report's first sentence is that the
rebalancing signal is the weekly reversal under another name.

**Freeze** one threshold (highest alpha t; tie: the larger). Commit
`PREREG.md`.

**C2: the test.** SPY with IEF as the bond input, L15, 2023-03-20 to
2026-11-25.

## 5. PREREG text

> **R5-C pre-registration.** Signals Thr and Cal and weight $w_t$ as in
> `experiments/round5/specs/03_r5c_rebalancing_pressure.md` section 2, with
> reading **[as written / reset on breach day]** and month-end alignment
> **[as written / one day earlier]**. Inputs from May 2018: SPY and IEF
> total returns, measured to 15:50 on the decision day. Rule: hold SPY from
> the close of day $t$ to the close of day $t+1$ if and only if
> $w_t \ge$ **[θ]**. Test period: 2023-03-20 to 2026-11-25. Costs: 2 bp a
> side (research), README retail model for item 6. **[n]** configurations
> were examined on development data (1997-09-10 to 2023-03-17).
>
> **Pass rule, all required, on the test period:**
> 1. The paper's strategy, $w_t\,(R^{SPY}_{t+1} - R^{IEF}_{t+1})$ at L15,
>    has mean > 0 with Newey-West t ≥ 1.65.
> 2. The frozen long-only rule: net mean per invested day > 0; on minus off
>    > 0 with Newey-West t ≥ 1.65; alpha > 0.
> 3. Mean gross return per round trip ≥ 15 bp.
> 4. Alpha > 0 with costs doubled; on minus off > 0 with April 2025
>    removed; net return > 0 in at least 3 of the 4 calendar years.
> 5. The rule's total net return is above the 95th percentile of 200
>    shifted placebos.
> 6. Retail account: $5,000, one $2,500 sleeve in SPY, real commissions:
>    net profit > 0.
> 7. Maximum drawdown of the sleeve at most 25%.
>
> No other rule, threshold, instrument or period will be tested.

**Stop conditions.** Fail 1: not visible in 3.7 years after the authors'
sample; closed, with the power caveat stated. Pass 1, fail 2 or 3: real in
the long-short form, too small long-only; closed. Pass 1 to 5, fail 6 or 7:
real, not at this size or risk; report and stop.

## 6. How this would run through IBKR

* One look a day at 15:50: last prices of SPY and IEF (two snapshot
  quotes). The two weights are state that must survive a restart: the
  script recomputes them from a stored file of daily returns, so a missed
  day or a weekly re-login does no harm. Describe that file.
* At most one MOC order a day in SPY. Cutoffs as in R5-A.
* Cash account, no day trades. Count entries that fall on the trading day
  right after an exit, as in R5-A.
* Orders a year; share of days invested.

## 7. What I want back

`report/REPORT.md` (about 150 lines at most) and `report/summary.json`:

* Bottom line and which gate decided it.
* C0: our coefficients beside the paper's; which reading and alignment
  were used and why; the rebalancing counts at $\delta$ = 1.1% and 2.5%.
* `figs/C_coef.png`: $b_1$ and $b_4$ with 95% intervals for 1972–1997,
  1997–2023 and (after the PREREG) the test period.
* `figs/C_signals.png`: Thr and Cal over time.
* `figs/C_profile.png`: mean next-day stock return in ten bins of $w_t$,
  development and test.
* `figs/C_calendar.png`: mean stock-minus-bond return by trading day
  relative to month-end (−8 to +5), split by the sign of Cal five days
  before month-end. This is the picture of the calendar effect.
* `figs/C_equity.png`, `figs/C_components.png`, `figs/C_placebo.png`,
  `figs/C_timing.png` (L0, L15, L1 on the test period).
* `figs/C_overlap.png`: $w_t$ against R5-A's $S_t$; the joint regression;
  the correlation of the two rules' positions and daily P&L; and, for
  information only, the book that holds SPY when either rule says so.
* The bond leg for information: hold IEF when $w_t \le -\theta$.
* Dollars a year on a $2,500 sleeve, invested days, round trips, worst
  day, and the same with idle cash in a bill ETF.
* The IBKR items, the six context tests, spend, the PREREG commit hash.

What I am looking for, in order: (1) does the paper reproduce from free
data, and is there truly nothing before 1997; (2) the test-period
coefficients against the development ones: same sign and what fraction of
the size; (3) gate (f): is this a second effect or R5-A again; (4) how much
of the long-only profit is the month-end piece, which trades about five
times a year, and how much the threshold piece; (5) honest dollars.
