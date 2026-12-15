# R6-A: the month-end bid abroad, why it exists, and how to run it

**Bottom line. A1 fails: the month-end bid is seen in US data only.** Pooled over the UK, Germany and Japan,
10-year government bonds earn 1.36 bp a day more in the last five days of the month than on the month's other
days (Newey-West t **1.78**, needed 2.0). Once each market's echo of the same day's US move is removed, the
pooled effect is **−0.22 bp (t −0.40)**, so what little there is abroad is the US move travelling. The frozen
R5-B rule stands as passed; the final report should describe it as a US Treasury effect with no foreign twin.
What A2 to A4 add: the US bump is **carried by the Treasury's refunding months** in all three periods, it
**scales with duration** in every view, a stocks-beat-bonds signal adds little, and in a whole $5,000 account the
sleeve adds about **$41 a year over bills** (2019 to October 2026), not the $71 of the sleeve alone. The run kit
is built and tested against a mock; the first live window is **buy at the close of Wednesday 2026-12-23, sell
at the close of Thursday 2026-12-31**. Spend $0 (Task 0 bought the data). PREREG commit `d58485e`.

**Terms.** *Basis point (bp)*: 0.01%. *Window*: the last 5 trading days of a month. *Inside minus outside*:
the mean daily return on window days minus the mean on the month's other days; it cancels a bond market that
just rose all month. *Refunding month*: February, May, August, November, when the US Treasury sells new 10- and
30-year bonds mid-month, so bond indexes lengthen most at those month-ends. *Index extension*: at each
month-end bond indexes add newly issued bonds, so funds tracking them buy longer bonds at that close.
*Duration*: how much a bond's price moves when yields move; longer bonds move more. *Excess return*: return
minus the Treasury-bill rate. *t*: estimate over its standard error; about 2 is "unlikely to be luck".

## A1. Four other countries (pre-registered, one configuration; Canada could not be fetched)

| Item (PREREG) | Required | Achieved | |
|---|---|---|---|
| 1. Pooled $P_m$, NW(3) t | > 0, t ≥ 2.0 | **+1.36 bp a day, t 1.78**, 443 months | fail |
| 2. Mean $D_c$ > 0 in all markets but one | ≤ 1 negative | UK +3.21 (t 2.63), Germany +0.75 (0.68), Japan +0.37 (0.59) | pass |
| 3. Pooled mean, 2019 to 2026-11 | > 0 | +1.51 bp (t 0.92) | pass |
| 4. US-adjusted pooled $P^{res}_m$ | > 0, t ≥ 1.65 | **−0.22 bp, t −0.40** | fail |

For scale: the US 10-year zero on the same statistic is +5.63 bp a day (t 4.45). After removing the US move:
UK +0.72 (t 0.74), Germany −1.20 (−1.52), Japan −0.05 (−0.09). Ungated: a 3-day window pools to +1.54 bp
(t 1.74); by decade the pooled raw effect is −0.15, +1.13, **+3.11 (t 2.20)**, +1.34 bp in the 1990s, 2000s,
2010s and 2020s, and the US-adjusted one is never above t 1.

![A1 markets](figs/A1_markets.png)
![A1 profile](figs/A1_profile.png)
![A1 decades](figs/A1_decades.png)

**Reading.** The UK shows a raw bump that is mostly the US move on the same and next day (gilts and
Treasuries correlate 0.66 week to week). An index-extension story predicts each market has its own
month-end demand, since every country's index rebalances on its own last day; there is no sign of it.

## A2. Why it exists (US data, descriptive; 2019 to 2026 are the test years already read in R5-B)

**a. Profile** (`A2_profile.png`). In 1990-2004 the bump sits on the last day (+15.5 bp) and the second day of
the next month (+9.8). In 2005-18 it builds over the last three days (+5.3, +9.5, +13.1). In 2019-26 it is
spread thin over the window (+1.8 to +7.6 a day) and continues into days +1 and +2 (+5.8, +2.5). So it **has
spread out and spilled a little into the next month**, as round 5 saw, rather than moved earlier.

**b. Kind of month**, 5-day window excess, bp (t):

| Period | Refunding | Quarter-end | Other |
|---|---|---|---|
| 1990-2004 | **+38.1 (2.46)** | +13.6 (0.81) | +37.1 (2.41) |
| 2005-2018 | **+42.8 (3.00)** | +32.7 (2.38) | +16.1 (1.07) |
| 2019-2026 (read) | **+52.3 (2.76)** | −12.0 (−0.67) | +32.6 (1.91) |
| IEF, 2019-2026 (read) | +46.3 (3.31) | −6.7 (−0.54) | +29.1 (2.17) |

Refunding months carry it in every period, as the index-extension story predicts. Quarter-ends are weak in
1990-2004, strong in 2005-18, negative in the test years: no stable pattern, so the round 5 worry about
quarter-ends is noise or a recent change, not a feature of the effect.

![A2 months](figs/A2_months.png)

**c. Maturity**: window excess 5 / 10 / 20-year zero: 18 / 30 / 63 bp (1990-2004), 19 / 31 / 58 (2005-18),
17 / 24 / 43 (2019-26), every t ≥ 2. Yields fall about 2 to 3 bp over the window at every maturity, so the
return scales with duration: **a yield effect**, not a price quirk of one maturity.

**d. Rebalancers** (window excess on month-to-date stocks-minus-bonds, month-to-date bonds, VIX; White
errors). The coefficient on stocks-minus-bonds is positive in all three periods but small and not reliable:
+2.4 bp per 1% (t 1.01), +4.6 (t 1.84), +0.5 (t 0.19). Month-to-date bond return and VIX add nothing stable.
**Pension-fund rebalancing is at most a minor part of the story.**

**e. Shift test, repaired** (`A2_shift.png`): among the real window and ten 5-day windows ending 5 to 14 days
earlier, the real one ranks **1st, 2nd and 1st** in the three periods. The first three days of the next month
average −2.5/+9.8/+1.6, −3.8/+0.9/−11.1 (t −2.8) and +5.8/+2.5/−6.4 bp: no reliable spill-over trade.

![A2 profile](figs/A2_profile.png)
![A2 shift](figs/A2_shift.png)

## A3. Breadth across US bond ETFs, 2019 to October 2026 (a picture, not new evidence)

| Fund | Window excess, bp (t) | Inside − outside, bp/day (t) | Slope on 10-year zero |
|---|---|---|---|
| SHY 1-3y | 4.9 (2.67) | 1.74 (3.80) | 0.14 |
| IEI 3-7y | 15.9 (3.42) | 4.84 (4.40) | 0.41 |
| IEF 7-10y | 23.0 (2.90) | 6.96 (3.67) | 0.73 |
| TLT 20y+ | 32.2 (1.82) | 10.50 (2.35) | 1.53 |
| MBB mortgages | 18.4 (2.91) | 5.53 (3.36) | 0.51 |
| EMB emerging-market USD | 13.3 (1.17) | 2.99 (1.03) | 0.49 |
| VGIT*, VGLT*, BND*, VCIT*, VCLT*, BNDX* | 23.0, 73.6, 27.3, 34.4, 67.3, 20.3 | 7.3, 19.5, 8.6, 9.5, 17.9, 5.9 | 0.48, 1.43, 0.55, 0.54, 1.05, 0.36 |

\* Vanguard, price only. The spec's rule for them (drop December and any window whose first day fell by more
than a typical monthly distribution, proxied as the 10-year yield / 12) drops **18 to 34 of 94 months**,
mostly ordinary down days, so it removes losing windows and **inflates these six numbers**; treat them as
upper bounds and do not compare them with the iShares rows. Credit after removing each fund's slope on IEF:
VCIT +12.5 bp (t 1.96, upper bound), MBB +2.9 (0.84), EMB −6.1 (−0.58), VCLT +8.9 (0.62). **The bump scales
with duration (SHY < IEI < IEF < TLT) and credit adds nothing clear.** BNDX (hedged foreign bonds) shows a
bump, but its holdings' dollar value moves with US rates through the hedge, so it is not independent of A1.

![A3](figs/A3_duration.png)

## A4. The account, in dollars ($5,000, Jan 2019 to Oct 2026, retail costs; BIL used throughout)

| Account | Gain, total | Gain a year | Worst month | Orders a year |
|---|---|---|---|---|
| 1. All in BIL (the floor) | $1,143 | $146 | −$1.60 (2020-04) | 0.3 |
| 2. R5-B sleeve, idle in cash at 0, + $2,500 BIL | $1,182 | $151 | −$32.70 (2022-12) | 24 |
| 3. R5-B sleeve, idle in BIL (a cash day before each buy), + $2,500 BIL | **$1,462** | **$187** | −$31.40 (2021-03) | 48 |
| 4. $2,500 IEF always + $2,500 BIL | $737 | $94 | −$114.80 (2022-09) | 0.3 |

By year, account 3 minus account 1: +$66, +$115, −$37, +$23, −$57, +$40, +$167, +$2. The sleeve beats bills in
6 of 8 years. **Account 3 adds about $41 a year over bills** on $5,000; account 2 (idle money in cash) adds
only $5, because the bills it forgoes in 2023-25 cost almost as much as the window earns. Lesson for Isaac:
if R5-B is run, keep the idle sleeve in a bill ETF. That costs 4 orders a month and the free-riding care
in the runbook. Holding IEF all year (account 4) earned less than bills, with 2022's −$400.

![A4](figs/A4_account.png)

## Stage K: the run kit (`kit/`)

`calendar.csv` (Dec 2026 and all of 2027; first row checked: buy Wed 2026-12-23, sell Thu 2026-12-31, the
13:00 close of 24 December inside the window; November 2027 has the 26th inside), `RUNBOOK.md` (one page),
`moc_order.py` (print by default; `--send-paper` only to 127.0.0.1 on 7497 or 4002 and only if every account
starts `DU`; no live mode; **never run against any account**), `fills_log.csv` (template, example row marked).
`ib_async` 3.1.0 installs in `.venv-arm`. **15 mocked tests pass** (refusal on non-`DU` accounts, on ports
7496/4001/4000/7498/80 and other hosts, order fields IEF/SMART/USD, BUY 27, MOC, DAY; no live switch in code).

Facts, verified or not (detail in the runbook): $0.35 tiered minimum, **verified** (PROJECT_CONTEXT);
TWS paper port 7497, **verified** (IBKR API setup page); Gateway paper port 4002, IBKR Campus snippet only;
"DU" paper prefix, **not verified** (IBKR pages refused our fetcher); MOC cutoffs, IBKR's own pages
disagree (15:45/15:50 NYSE, 15:50/15:55 Nasdaq), runbook says enter by **15:40 ET**; cash-account settlement
(buying power is settled cash, free riding = 90 days cash-up-front), IBKR FAQ snippets only; Canadians can buy
US-listed ETFs (PRIIPs limits are EU/UK only), likely, not verified per ticker; IEF is a 1940-Act fund with
1099s, not verified on a prospectus; **IEF's December ex-dates (about the 1st and the 15th-19th) never fall
in the window**, verified 2018-2026. Isaac files a W-9 as a US citizen, so treaty withholding does not apply.

## Scorecard for R5-B (quotable)

| Development t (1990-2018, US zero, last 3 days) | 4.90 |
|---|---|
| Test t (IEF, 94 months, net) | 2.39 |
| Second ETF (TLT, same window, 2019-26) | +32.2 bp, t 1.82 (inside − outside t 2.35) |
| Foreign replication, raw (UK, DE, JP pooled) | +1.36 bp/day, t 1.78: **fail** |
| Foreign replication, US-adjusted | −0.22 bp/day, t −0.40: **fail** |
| Quarter-end split | refunding months carry it in every period; quarter-ends unstable (+14, +33, −12 bp) |
| Scales with duration | **yes** (5/10/20-year zeros 18/30/58 bp in 2005-18; SHY<IEI<IEF<TLT) |
| Dollars a year per $2,500 sleeve | $71 (R5-B); in a $5,000 account with idle money in bills, +$41 over bills |

## Six context tests

| Test | R5-B as run from the kit |
|---|---|
| Latency | pass: dates known a year ahead |
| Cost | pass: about 23 bp gross a window against about 5 bp round trip on $2,500 |
| Exit | pass: MOC in, MOC out, official closes |
| Robustness | mixed: US 1990-2026 in every period; **not seen abroad** |
| Executable (IBKR API, US product) | pass: two MOC orders a month in a Nasdaq ETF (four with the bill sleeve) |
| Account | pass: cash account, $2,500 sleeve, no leverage; one cash day before each buy avoids free riding |

Configurations examined: A1 one gated (plus three ungated views); A2 five tables; A3 twelve funds; A4 four
accounts. No rule was built from A2 to A4. Spend: $0.
