# R4-B: volatility carry with an off switch. Hold a short-volatility ETF only while the VIX curve slopes upward

Slot: my choice. Folder: `experiments/r4b_volatility_carry/`. Data cap
**$0.25**. My odds: about 35% that it clears the development gate, about 12%
that it passes the test.

## 1. The idea

Every experiment so far looked for a pricing mistake, and every one found an
effect of a few basis points with noise fifty times larger. This one looks
for something different: a payment for carrying a risk that other people pay
to be rid of, with a public signal that says when the payment is too small.

**Terms.** *VIX*: an index computed from S&P 500 option prices; it is the
market's expected volatility of the S&P 500 over the next 30 days, in percent
a year. *VIX3M*: the same over the next 3 months. *VIX futures*: contracts
that settle to the VIX on a future date. *Contango*: longer-dated volatility
is priced above nearer-dated (VIX3M above VIX, futures above the index); the
usual state. *Backwardation*: the reverse; it happens in sell-offs.
*Volatility risk premium*: on average VIX futures are priced above where the
VIX ends up, because holders of stocks pay for protection against crashes;
whoever is short the futures collects the difference in quiet times and pays
heavily in a crash. *SVXY*: a US-listed ETF (ProShares Short VIX Short-Term
Futures) that is short the two nearest VIX futures at −0.5x a day (it was −1x
until 27 February 2018). Buying it is the retail way to be short volatility:
an ordinary ETF purchase, and the most that can be lost is the amount put in.
*Alpha*: the average return left after subtracting what the same exposure to
the stock market (beta x SPY) would have earned. *Sharpe ratio*: mean excess
return over its standard deviation, annualised. *Drawdown*: the fall from the
highest value so far.

**Evidence.** Cheng ("The VIX premium", *Review of Financial Studies* 32,
2019) estimates the premium in VIX futures day by day and finds that it
predicts their returns with a coefficient near one, that it falls or stays
flat when risk rises, and that a short seller who cuts exposure when the
estimated premium turns negative gets a higher Sharpe ratio and alpha than
one who is always short. Johnson ("Risk premia and the VIX term structure",
*JFQA* 52, 2017) finds that the slope of the VIX term structure predicts the
returns of variance swaps, VIX futures and straddles. Simon and Campasano
("The VIX futures basis: evidence and trading strategies", *Journal of
Derivatives* 21, 2014) find the same for the gap between futures and the
index. (Abstracts and summaries read, not the full texts.) The rule below is
the simplest free proxy for all three: be short volatility only when VIX is
below VIX3M.

**Size.** Published calendar-year returns of SVXY since it became −0.5x:
2019 +54%, 2020 −36%, 2021 +49%, 2022 −5%, 2023 +76% (a third-party
snapshot of ProShares' figures; verify). Its daily standard deviation is
about 2%. This is 100 times the size of anything in rounds 1 to 3, so costs
are irrelevant and the question is entirely about risk.

**Who is on the other side, and why would they pay us?** Funds and investors
who buy volatility to protect stock portfolios. They are not wrong; they pay
a premium knowingly. We would be paid for holding crash risk, not for being
clever or fast.

**Why it may not work, or may not be wanted.**
* It is mostly stock-market risk in another wrapper. SVXY moves about 1.5 to
  2 times SPY; SPY rose a lot from 2018 to 2026. Only what is left after
  beta counts, and it may be nothing.
* The loss comes in one day. On 5 February 2018 the index SVXY tracks rose
  about 96% in a day (verify and cite); a −0.5x fund loses about 48% on such
  a day. A switch that reads closing values is always one day late, and
  was probably still on that morning (pass-rule item 7 computes it).
* Since 2018 selling volatility has become crowded (option-income ETFs,
  same-day options), which may have thinned the premium.
* Eight and a half years contain about five independent spikes (December
  2018, March 2020, 2022, August 2024, April 2025). A drawdown estimated
  from five events is a weak estimate, and a pass could be luck.
* **For Isaac to decide, not the implementer:** the account uses no leverage
  and no options, but the fund itself holds futures. If that is outside "no
  leverage, no options", this experiment stops at its report.

## 2. Data

| What | Source | Cost |
|---|---|---|
| SVXY and SPY hourly bars, from the first day `XNAS.ITCH` has (expected May 2018; check `metadata.get_dataset_range`) to 2026-11-27 | `XNAS.ITCH` `ohlcv-1h`, one request per symbol | about $0.10; cap $0.20 |
| SVXY and SPY official closes from 2024-07-01, to check the hourly proxy | `EQUS.SUMMARY` `ohlcv-1d` | under $0.01 |
| VIX and VIX3M daily closes | FRED series `VIXCLS` and `VXVCLS` (CSV, no key), or Cboe's [historical data page](https://www.cboe.com/tradable_products/vix/vix_historical_data) | free |
| 3-month Treasury bill rate | FRED `DTB3` | free |
| SVXY splits and distributions; SPY dividends | the issuers' own pages (ProShares, State Street), entered by hand with the page cited | free |

Send no personal details with the free downloads (a generic client name).
Record the URL and the date fetched.

**Daily close.** $P_t$ = the close of the last hourly bar that ends at or
before the session close (16:00 ET; 13:00 on the exchange's early-close
days, which you list). Daily return $r_t = P_t/P_{t-1} - 1$, adjusted for
splits. SPY: add dividends on their ex-dates (if the history cannot be
found, add a flat 1.4% a year and say so).

**Stage B0: is the series right?** (a) Splits: find ProShares' split history
for SVXY and apply it; confirm each by a close-to-close price ratio near 2,
4, 1/2 or 1/4 on a day the VIX barely moved. (b) Calendar-year returns of
the adjusted SVXY series for 2019 to 2023 within 2 percentage points of the
published figures above (find ProShares' own numbers and cite them). (c) On
the overlap from July 2024, the median absolute gap between the hourly-bar
close and the official close, in bp (expected under 5). If (b) fails and you
cannot find why, **stop** and report.

## 3. The rule

$\rho_t = \text{VIX}_t / \text{VIX3M}_t$ at the close of day $t$ (published
after 16:15 ET). Three variants, fixed now, no others:

| Variant | Switch is on after day $t$ when |
|---|---|
| V1 | $\rho_t < 1.00$ |
| V2 | $\rho_t < 0.95$ |
| V3 | it turns on when $\rho_t < 0.95$, turns off when $\rho_t \ge 1.00$, and otherwise stays as it was |

**Timing (the scored version, L1).** In the evening of day $t$ read the two
closes; if the switch changed, send one order for the **close of day
$t+1$**. So the position during day $u$ (from the close of $u-1$ to the
close of $u$) is $w_u = \text{on}_{u-2}$, and the strategy's return is

$$R_u = w_u\, r^{S}_u - k\,|w_u - w_{u-1}|,$$

with $r^S$ the SVXY return and $k$ the one-way cost. Cash earns nothing
(IBKR pays no interest on small balances).

**Upper bound (L0, reported, never scored).** $w_u = \text{on}_{u-1}$: trade
at the close of the same day the signal is read. It uses closing values to
trade at that close, which is not possible exactly; it shows how much the
one-day delay costs.

**Costs.** One order per switch: commission
$\min(\max(\$0.35,\ 0.0035\,n),\ 0.01\,V)$, clearing $0.0002\,n$, SEC fee on
sales, plus **5 bp** of slippage per order (the gap between the last trade
and the closing-auction price, and half a spread if the auction is not
used). Research sleeve $V = \$10{,}000$; retail sleeve $V = \$1{,}250$
(25% of a $5,000 account), where the $0.35 minimum is 2.8 bp.

## 4. Statistics (same for development and test)

For each variant, for buy-and-hold SVXY, for buy-and-hold SPY, and for a
comparison switch that ignores the curve (on when VIX is below its own
trailing 252-day median):

* annual return, annualised standard deviation, Sharpe ratio (excess over
  `DTB3`), maximum drawdown, worst day, worst 5 days, worst month, share of
  days invested, switches a year, median length of an invested spell;
* **alpha**: OLS of the strategy's daily excess return on SPY's daily excess
  return; intercept x 252, with a Newey-West t (10 lags); beta beside it;
* **the direct test of the signal**: mean SVXY daily return on days the
  switch is on minus the mean on days it is off, with a Newey-West t;
* P&L split into three parts: the premium earned on invested days, the
  losses avoided on days out (what buy-and-hold lost on them), and costs.

**Placebo.** Shift the on/off series by $k$ trading days
($k = 21, 26, \dots$, wrapping around) and recompute the Sharpe ratio; this
keeps the number of invested days and switches and breaks their timing.

**Split.** Development: first day to 2022-12-30. Test: 2023-01-03 to
2026-11-27. The whole series sits in one file, so discipline is yours: no
statistic, figure or glance at test-period rows before `PREREG.md` is
committed.

## 5. Stages and gates

**B1 (development).** Run the three variants on L1 with research costs.
**Gate:** at least one variant with alpha > 0 and Newey-West t ≥ 2.0; Sharpe
ratio at least that of buy-and-hold SVXY and of SPY; maximum drawdown at
most 35%; on-minus-off mean > 0. None: **STOP**, write the report.

**Freeze** one variant (highest alpha t; tie: fewer switches). Commit
`PREREG.md` with the variant, the dates, the pass rule below and "3
configurations examined".

**B2 (test). Pass rule, all required:**
1. Alpha > 0 on the test period with t ≥ 1.65, and t ≥ 3.0 over development
   and test together.
2. Sharpe ratio on the test period at least that of buy-and-hold SVXY and of
   SPY.
3. Maximum drawdown on the test period at most 35% of the sleeve.
4. With costs doubled, the whole-period alpha still has t ≥ 2.5.
5. The whole-period Sharpe ratio is above the 95th percentile of the placebo.
6. Retail account ($5,000, a $1,250 sleeve, real minimum commissions): net
   profit > 0 in the development period and in the test period.
7. **The 2018 replay.** Using the VIX and VIX3M closes of 1 and 2 February
   2018, say whether the frozen switch was on for 5 February 2018. If it
   was, the replay loss is 48% of the sleeve (or the figure you verify);
   it must be at most 15% of the account. At a 25% sleeve that is 12%, so
   the sleeve size is what meets this condition; it is in the pass rule so
   that the number is in front of Isaac, in dollars, before anything else.

**Stop conditions.** Fail 1: closed (no alpha: it is stock-market risk in a
wrapper; say so). Pass 1, fail 2 or 3: "a premium, not worth its risk";
closed. Pass 1 to 5, fail 6 or 7: "real but not at this account size or
sleeve"; report and stop.

## 6. How this would run through IBKR

* One look a day, in the evening: VIX and VIX3M closes are on Cboe's site for
  free, so the L1 rule needs **no market-data subscription and no data
  lines**. At most one order a day; expect 20 to 40 a year (report the
  count).
* Order: market-on-close or limit-on-close for the next close. SVXY is
  listed on Cboe BZX: check IBKR's order-type pages for MOC/LOC on
  BZX-listed ETFs and the cutoff, and cite. If unavailable, a limit order in
  the last ten minutes; the 5 bp slippage covers it.
* Permission: IBKR classes leveraged, inverse and volatility funds as
  "Complex or Leveraged Exchange-Traded Products", which need a separate
  trading permission with experience and financial conditions
  ([FAQ](https://www.interactivebrokers.com/support/faq/content/complex-leveraged-exchange-traded-products-691852804)).
  Find whether IB Canada offers it to Canadian residents and whether SVXY is
  on the list; cite or mark unconfirmed.
* Tax form: VIX-futures ETFs are usually commodity pools that send US
  taxpayers a Schedule K-1 instead of a 1099. Isaac is a US citizen. Check
  ProShares' tax page for SVXY and say what it issues.
* Account: a cash account is enough. A sale settles the next day, and the
  earliest re-entry is the following close, so no unsettled cash is reused.
  No day trades.

## 7. What I want back

`report/REPORT.md` (about 150 lines at most) and `report/summary.json`:

* Bottom line and which gate decided it.
* B0: splits applied, the five calendar-year checks, the close-proxy gap.
* The statistics table of section 4 for development (and test, if reached),
  L1 scored and L0 beside it.
* `figs/B_equity.png`: growth of $1, log scale, for the frozen variant (or
  all three at B1), buy-and-hold SVXY, SPY; invested days shaded; the test
  period marked.
* `figs/B_ratio.png`: $\rho_t$ over time with the thresholds, and VIX below
  it.
* `figs/B_drawdown.png`: drawdown curves, strategy against buy-and-hold.
* `figs/B_spikes.png`: one small panel per spike (December 2018, February
  to March 2020, 2022, August 2024, April 2025): SVXY's path over 30 days,
  with the days the switch was on shaded, so the one-day delay is visible.
* `figs/B_components.png`: premium earned, losses avoided, costs.
* `figs/B_placebo.png`.
* The 2018 replay, the IBKR items (order type, permission, K-1), the six
  context tests, spend.

What I am looking for, in order: (1) alpha after beta, with its t: is there
anything here besides the stock market; (2) what the switch is worth: the
on-minus-off difference and the losses avoided, and how much the one-day
delay (L1 against L0) gives back; (3) the worst day and the drawdown with
the switch on; (4) whether the curve adds anything over "VIX is low";
(5) whether this is something a person could hold through August 2024
without abandoning it: show that month in dollars for the retail account.
