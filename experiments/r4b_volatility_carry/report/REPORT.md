# R4-B: volatility carry with an off switch. STOP at the development gate: no alpha after market beta

**Bottom line: STOP at B1. It is stock-market risk in another wrapper.** From May 2018 to December 2022,
none of the three switch variants earned alpha over a matched SPY position. Alpha means return left after
subtracting what the same stock-market exposure would have earned. The best variant (V1: hold SVXY when
VIX < VIX3M) made **+3.0% a year of alpha, t 0.25**. All three had a Sharpe ratio below SPY's and a
maximum drawdown above the 35% limit (V1 **−38%**). The switch itself barely works. SVXY's average day
while the switch is on minus its average day while off is +0.17% for V1 (t 0.38), and *negative* for V2
and V3. No variant was frozen, no `PREREG.md` was written, and the test period decided nothing. Shown
afterwards for information only, the 2023 to 2026 period is worse: V1 alpha −16% a year (t −1.3), and a
**−21% day on 5 August 2024** with the switch on.

**For Isaac, plainly.** SVXY is not a stock. It is a commodity pool that holds short VIX futures at −0.5x a
day. You cannot lose more than you put in, but a single bad day can take about half of it: on 5 February
2018 the index it tracks rose 96%. It sends a **Schedule K-1**, not a 1099, which matters for a US citizen's
taxes. At IBKR it needs the separate **"Complex or Leveraged Exchange-Traded Products"** permission. Whether
it fits "no leverage, no options" is your call. The data now say it is not worth asking.

**Terms.** *VIX*: the market's expected S&P 500 volatility over the next 30 days, from option prices, in %
a year. *VIX3M*: the same over 3 months. *ρ = VIX/VIX3M*; below 1 means the curve slopes upward (calm,
"contango"), above 1 means it is inverted (stress). *SVXY*: ProShares Short VIX Short-Term Futures ETF,
−0.5x the daily move of short-dated VIX futures since 27 Feb 2018. *Alpha*: intercept × 252 of a
regression of daily excess return on SPY's daily excess return. Its t uses Newey-West standard errors
with 10 lags, which allow for autocorrelation. *Beta*: the slope of that regression. *Sharpe ratio*: mean
return above the T-bill rate over its standard deviation, annualised. *Drawdown*: fall from the highest
value so far. *L1*: the scored timing (read the closes in the evening of day t, trade at the close of
t+1). *L0*: trade at the close of day t itself, an impossible upper bound.

## B0: is the series right? Yes

| Check | Result |
|---|---|
| Splits (ProShares): 1-for-4 reverse, effective 2018-09-18 | raw close ratio 4.003, VIX −6.5% that day ✓ |
| 2-for-1 forward, effective 2024-04-11 | raw close ratio 0.505, VIX −5.6% ✓ |
| Calendar years, ours vs published NAV return (AAII table of ProShares data) | 2019 54.4 vs 54.9; 2020 −36.5 vs −36.9; 2021 48.3 vs 48.7; 2022 −4.6 vs −4.6; 2023 76.2 vs 76.1 (all within 0.5 points) ✓ |
| Hourly-bar close vs official close, July 2024 onward (605 days) | SVXY median gap 4.3 bp (90th pct 13.8); SPY 0.7 bp ✓ |

Daily close = last Nasdaq trade before 16:00 (13:00 on the 19 early-close days, listed in `analysis.py`).
SPY dividends are a flat 1.4% a year (the spec's fallback; the ex-date history was not entered by hand).
SVXY pays no distributions. VIX, VIX3M and the 3-month T-bill rate are from FRED (`VIXCLS`, `VXVCLS`,
`DTB3`), fetched 2026-12-14 with a generic client name.

## B1: development, 2018-05-02 to 2022-12-30 (1,176 days), L1, research costs ($10,000 sleeve)

| | V1 (ρ<1.00) | V2 (ρ<0.95) | V3 (on <0.95, off ≥1.00) | VIX below 1-yr median | Buy-and-hold SVXY | SPY |
|---|---|---|---|---|---|---|
| Annual growth (CAGR) | 7.8% | −4.0% | 3.4% | 0.3% | 3.6% | 9.7% |
| Annualised sd | 32.5% | 28.9% | 31.2% | 18.9% | 38.1% | 22.0% |
| **Sharpe** | 0.36 | −0.04 | 0.23 | 0.04 | 0.26 | **0.47** |
| **Alpha a year (t)** | **+3.0% (0.25)** | −7.4% (−0.68) | −0.7% (−0.06) | −1.6% (−0.21) | −4.0% (−0.37) | 0 by construction |
| Beta to SPY | 0.83 | 0.61 | 0.74 | 0.24 | 1.32 | 1 |
| **Max drawdown** | **−38.3%** | −44.6% | −42.5% | −20.4% | −61.8% | −34.2% |
| Worst day | −16.8% (2020-06-11) | −16.8% | −16.8% | −10.4% | −19.3% (2020-03-16) | −11.6% |
| Worst 5 days / worst month | −18.2% / −22.8% (Oct 2018) | −18.2% / −15.4% | −18.2% / −16.4% | −12.7% / −12.8% | −29.9% / −38.9% (Mar 2020) | −18.0% / −12.9% |
| Days invested / switches a year / median spell | 90% / 13.9 / 9 days | 75% / 26.4 / 3.5 | 84% / 9.6 / 29 | 40% / 17.4 / 4 | 100% | 100% |
| **On minus off, SVXY daily mean (t)** | +0.17% (0.38) | −0.14% (−0.61) | −0.01% (−0.04) | −0.02% (−0.16) | | |
| L0 upper bound: alpha t / Sharpe / max DD | 0.24 / 0.35 / −35.6% | −0.53 / 0.02 / −38.4% | −0.16 / 0.19 / −44.1% | | | |
| Placebo (switch shifted in time): real Sharpe vs 95th pct | 0.36 vs 0.49 | −0.04 vs 0.61 | 0.23 vs 0.53 | | | |
| Retail sleeve $1,250, net $ | +$497 | −$239 | +$197 | | | |

**Gate** (any variant: alpha t ≥ 2, Sharpe ≥ both benchmarks, drawdown ≤ 35%, on-minus-off > 0): **none
passes.** V1 fails three of the four conditions; V2 and V3 fail all four.

![equity](figs/B_equity.png)
![ratio](figs/B_ratio.png)
![drawdown](figs/B_drawdown.png)

**P&L in three parts** (sums of daily returns, % of the sleeve). V1: premium earned while in +64.0%,
losses avoided while out +12.4%, costs −3.8%. V2: +8.6%, **−43.0%**, −7.4%. V3: +41.5%, −10.0%, −2.7%. A
negative "losses avoided" means SVXY *rose* on the days V2 and V3 sat out. The tighter switches step out
after a spike, exactly when SVXY recovers.

![components](figs/B_components.png)
![spikes](figs/B_spikes.png)
![placebo](figs/B_placebo.png)

## The 2018 replay (pass-rule item 7, reported anyway)

FRED closes: 1 Feb 2018, VIX 13.47 and VIX3M 14.72 (ρ 0.915); 2 Feb 2018, 17.31 and 17.03 (ρ **1.016**).
After 1 February all three variants were on. The 2 February close turned V1 and V3 off, but under L1 the
sell order goes to the close of 5 February, so **the position was held through 5 February**. The index SVXY
tracks rose 96.1% that day (a [volatility adviser's release](https://www.prweb.com/releases/vix_spike_and_xiv_termination_invest_in_vol_the_volatility_advisor_explains/prweb15187114.htm);
the then −1x SVXY's NAV fell about 96%). A −0.5x fund loses about **48%**. On a $1,250 sleeve that is
**−$600, 12% of a $5,000 account**. That is inside the spec's 15% limit only because of the sleeve size.
Only L0 (trading at the same close the signal is read, which is impossible) would have been out.

## After the stop, for information only (2023-01-03 to 2026-11-27; decides nothing)

| | V1 | V2 | V3 | Buy-and-hold SVXY | SPY |
|---|---|---|---|---|---|
| Alpha a year (t) | −16.2% (−1.29) | −7.8% (−0.79) | −17.5% (−1.24) | −10.6% (−1.11) | 0 |
| Sharpe | 0.12 | 0.22 | 0.01 | 0.47 | 0.97 |
| Max drawdown | −57.8% | −40.2% | −61.0% | −46.5% | −18.8% |
| Worst day | −20.9% (2024-08-05, switch on) | −10.1% | −20.9% | −20.9% | −6.0% |

Over the whole period (2018 to 2026) V1's alpha t is −0.45, and with costs doubled −0.53.
**August 2024 in dollars** (retail V1, a $1,250 sleeve started in January 2023): $2,522 on 31 July, low
$1,682, $1,855 at month end. That is a third of the sleeve gone in a week, with the switch on at the worst
day. A person could hold through it only if they had already decided not to look.

![equity all](figs/B_equity_all.png)

## How this would run through IBKR (recorded so nobody re-researches it)

* One look a day in the evening, from free Cboe/FRED closes; about 14 orders a year (V1). No data lines.
* **Order type:** a MOC or LOC on a Cboe BZX-listed ETF. BZX took on-close orders until 15:55 ET in 2021
  ([Federal Register notice](https://www.federalregister.gov/documents/2021/04/09/2021-07274/self-regulatory-organizations-cboe-bzx-exchange-inc-notice-of-filing-of-a-proposed-rule-change-to)).
  IBKR's own cutoff is unconfirmed: test on paper.
* **Permission:** IBKR classes volatility ETPs as "Complex or Leveraged Exchange Traded Products" with a
  separate permission and disclosures
  ([IBKR FAQ](https://www.interactivebrokers.com/support/faq/content/complex-leveraged-exchange-traded-products-691852804)).
  No Canada-specific exclusion was found; **unconfirmed** for IB Canada.
* **Tax:** SVXY is in ProShares Trust II, a commodity pool; it issues a **Schedule K-1**, not a 1099
  ([ProShares tax FAQ](https://www.proshares.com/faqs/volatility-commodity-currency-proshares-taxation-faqs)).
* **Account:** a cash account is enough (one order a day at most, no reuse of unsettled cash).

## The six context tests

| Test | Result |
|---|---|
| Latency | pass (one decision a day) |
| Cost | pass (costs 0.8% a year for V1, against a 32% annual sd; irrelevant) |
| Exit | pass (close-to-close at auction or last-trade prices plus 5 bp) |
| Robustness | **fail**: no alpha in development, negative alpha after |
| Executable | pass, with the complex-products permission |
| Account | pass for size (cash account), but it is a futures fund. Its tail risk is about 50% of the sleeve in a day, so the sleeve must stay small |

**Spend:** $0.097 (cap $0.25): SVXY and SPY hourly bars 2018 to 2026, and official closes from 2024-07.

## Closing items

* **Gate that decided it:** B1 alpha. Best +3.0% a year, t 0.25, against t ≥ 2. Drawdown (−38%) and Sharpe
  (0.36 vs SPY 0.47) failed too.
* **Most surprising:** the curve switch is worth almost nothing, and the tighter versions are worse than
  holding. Inversions are short and SVXY rebounds fast once they end, so a switch that reads yesterday's
  close sits out the rebound and is still in on the first day of the next spike (5 Feb 2018, 11 Jun 2020,
  5 Aug 2024).
* **If it were my money:** I would not hold SVXY at all. What it pays is equity beta of about 0.8 with a
  fat left tail; SPY gives the beta without the tail. If a design round wants to keep this line, the only
  version worth testing is Cheng's own premium measure from VIX futures prices (not the index ratio). The
  replay shows that any close-based switch is one day late by construction.
