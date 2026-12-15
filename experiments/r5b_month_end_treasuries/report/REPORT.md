# R5-B: the month-end bid (hold IEF only over the last 5 trading days of each month)

**Bottom line: PASS on all eight pre-registered items, the first pass of the program.** Over 94 month-ends from
January 2019 to October 2026, holding the 7-10 year Treasury ETF IEF from the close five trading days before
month-end to the last close earned **+23.0 bp a month over bills before costs, +19.0 bp after 2 bp a side
(t 2.39)**. Days inside the window beat the same month's other days by 7.0 bp a day (t 3.67), so this is a
calendar effect, not a good bond market. On a $2,500 sleeve with real IBKR commissions it made **$553 over
7.8 years, about $71 a year**, using the money 5 days a month. A pass means "a candidate for paper trading in
round 6", not proven. Two warnings below: the effect sat in non-quarter months, and one earlier window (19
days before month-end) did slightly better than the real one.

**Terms.** *Treasury note*: a US government bond; its price rises when yields fall. *IEF / TLT*: iShares ETFs
holding 7-10 year and 20+ year Treasuries; they pay a distribution every month. *Zero-coupon yield*: the
Federal Reserve's daily estimate of the yield on a bond with one payment; from it a clean daily return of a
10-year zero is computed (development data). *Excess return*: return minus what a Treasury bill paid over the
same days. *Window*: the last $k$ trading days of a month. *Index extension*: at each month-end the big bond
indexes add newly issued bonds and lengthen; funds tracking them must buy longer bonds at that close.

## B0: the paper reproduces (10-year zero, 1990 to 2018, 348 months)

| last $k$ days | ours: mean (t) | paper | rest of month, ours | paper |
|---|---|---|---|---|
| 1 | 0.145% (4.69) | 0.14% | 0.31% | 0.19% |
| 2 | 0.211% (4.90) | 0.20% | 0.24% | 0.13% |
| 3 | **0.260% (4.90)** | **0.25%** | 0.19% | 0.07% |
| 4 | 0.254% (4.35) | 0.24% | 0.20% | 0.10% |
| 5 | 0.300% (4.85) | 0.28% | 0.15% | 0.06% |

Window means match the paper's Table 1 to within 0.02 points. Our rest-of-month returns are higher than the
paper's (a different bill series, probably); they enter no gate. Before 1990 there is nothing: 1972 to 1989,
$k$ = 3 gives +0.04% (t 0.48). Five-year blocks ($k$ = 3, % a month): 1990-94 0.15, 1995-99 0.26, 2000-04 0.31,
2005-09 0.22, 2010-14 0.34, 2015-18 0.28 (paper: 0.15, 0.25, 0.30, 0.21, 0.33, 0.27).

## B1: four configurations, all pass; frozen IEF, k = 5

| Config (ETF-sized: IEF = 0.70 x 10-yr zero, TLT = 0.81 x 20-yr) | 1990-2018 % (t) | 2009-18 % (t) | in − out, bp/day (t) | gross per trip |
|---|---|---|---|---|
| IEF k=3 | 0.18 (4.90) | 0.20 (3.58) | 6.2 (3.13) | 20 bp |
| **IEF k=5** | 0.21 (4.86) | 0.26 (**3.84**) | 5.2 (3.19) | 26 bp |
| TLT k=3 | 0.43 (5.60) | 0.44 (3.49) | 15.2 (3.28) | 45 bp |
| TLT k=5 | 0.49 (5.44) | 0.52 (3.58) | 11.6 (3.09) | 53 bp |

Frozen by the highest 2009-2018 t. Stooq was unavailable, so (e) is IEF's own 8 windows of May to December
2018: +1.20, +0.34, −0.06, −0.32, +0.12, −0.32, +0.41, +0.90% (no gate). Configurations examined: 4, plus the
ten B0 rows. PREREG commit `572659e`.

![profile](figs/B_profile.png)

## B2: the test, January 2019 to October 2026 (94 month-ends, IEF closes and distributions)

| Item | Required | Result | Pass |
|---|---|---|---|
| 1 | mean net window excess > 0, t ≥ 2.0 | +19.0 bp, t 2.39 | yes |
| 2 | inside − outside > 0, t ≥ 1.65 | +7.0 bp a day, t 3.67 | yes |
| 3 | mean gross window return ≥ 15 bp | 28.6 bp | yes |
| 4 | > 0 in ≥ 5 of 8 years; > 0 without March 2020; net > 0 at double cost | 6 of 8 (2021 −1.2, 2023 −4.8 bp); 21.7 bp; 15.0 bp | yes |
| 5 | at most 1 of 20 earlier windows beats the real one | exactly 1 (19 days earlier: 25.5 vs 23.0 bp) | yes, at the limit |
| 6 | $2,500 retail, real commissions, profit > 0 | +$553 | yes |
| 7 | TLT, same window, mean > 0 | +32.2 bp (t 1.82) | yes |
| 8 | ex-dates inside windows handled | none inside; December windows run 22-27 to 29-31 Dec, after the mid-December ex-dates | yes |

![blocks](figs/B_blocks.png)

![shift](figs/B_shift.png)

![hist](figs/B_hist.png)

![equity](figs/B_equity.png)

**Information.** Quarter-end windows averaged **−6.7 bp**, other month-ends **+37.5 bp**. Worst window December
2022 (−155 bp), best February 2020 (+258 bp). Growth of $1 over the test: $1.257 for the window rule (net),
$1.066 for holding IEF all month. The profile shows the gain spread over the last five days, not piled on the
last one as in development, which may be what front-running looks like.

## Dollars

$2,500 sleeve: about **$71 a year** after commissions (24 orders a year), worst window
−$38, money in use about 60 trading days a year. At this size the commission minimum ($0.35 a side) costs
about 3 bp a round trip; at $10,000 the same rule earns about $300 a year. TLT earned about 1.4 times as much a
window (32 bp) with more risk (t 1.82).

## How it would run through IBKR

No market data. Buy dates and sell dates of a year are known on 1 January from the NYSE calendar. Two MOC
orders a month in a Nasdaq-listed ETF: Nasdaq accepts MOC orders until 15:55 ET and LOC until 15:58
([Nasdaq closing cross FAQ](https://www.nasdaqtrader.com/content/productsservices/Trading/ClosingCrossfaq.pdf));
IBKR asks for MOC orders about 15 minutes before the close
([IBKR MOC page](https://www1.interactivebrokers.com/en/trading/orders/moc.php)), so enter them in the morning
(whether IBKR accepts a day-ahead GTD MOC was not checked). Cash account: buy with settled cash, sell 5 days
later, no day trades. IEF is an ordinary 1940-Act ETF (1099 tax form, no K-1; not checked against IBKR's
complex-products list).

## Six context tests

| Test | Result |
|---|---|
| Latency | none needed: dates known a year ahead |
| Cost ≥ 3x round trip | 28.6 bp gross vs about 5 bp retail round trip: passes (5.7x) |
| Explicit exit | MOC in, MOC out, official closing prices |
| Robustness | positive in 9 of 11 five-year blocks since 1972 (all since 1987), 6 of 8 test years, both ETFs |
| Executable via IBKR | two MOC orders a month, no data |
| Account | cash, $2,500 for 5 days a month, no leverage |

**Which gate decided it:** the pre-registered pass rule, all items; the closest call was item 5 (one
shifted window higher, the limit). **Most surprising:** the bump moved off quarter-ends in the test (quarter
ends −6.7 bp, other months +37.5 bp), the opposite of a window-dressing story. **What I would test next with
my own money:** paper-trade IEF over the last 5 days for six months in round 6 and record the actual MOC fills,
and look again at whether the effect has drifted earlier in the month (the 19-days-earlier window).
Spend: $0 beyond Task 0.
