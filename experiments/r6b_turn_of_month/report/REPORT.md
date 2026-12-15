# R6-B: the turn of the month in US stocks

**Bottom line. STOP at gate B1(b): the effect is gone after its second paper.** Over 1926 to 2005 the US market
earned 0.16% a day on the four turn-of-month days against 0.015% on other days (t 7.95), reproducing McConnell
and Xu almost exactly. From 2006 to 2018, the 13 years after their sample, the four days earned **nothing
extra: −0.17 bp a day (t −0.04), alpha −0.57% a year**. The decade path shows a steady fade, from 15 to 21 bp a
day before 1960 to 2 bp in the 2010s. No PREREG was written and no test was run. An information-only run on
SPY 2019 to 2026 (labelled, not a test) agrees: +2.9 bp a day (t 0.44), alpha t 0.41, 4 of 7 pass items
failing. Spend $0. Configurations examined: one rule.

**Terms.** *Turn-of-the-month (TOM) days*: the last trading day of a month and the first three of the next.
*Window return*: the compounded return over those four days. *Inside minus outside*: mean daily return on TOM
days minus the mean on all other days (Newey-West t, 10 lags). *Alpha*: what the rule earns beyond holding the
same average market exposure all year, with idle cash earning the bill rate (the round 6 yardstick). *Beta*:
the rule's average market exposure (about 0.19 for a rule in the market 19% of days).

## B0. Reproduce the papers (gate passed)

| Period, US value-weighted market | TOM mean | Other days | Inside − outside (t) | Window − 4 × other | Alpha (t) |
|---|---|---|---|---|---|
| 1926-07 to 2005-12 | **0.161%** | 0.015% | 14.7 bp (**7.95**) | 59 bp | 5.1% (7.3) |
| 1926-07 to 1986-12 | 0.163% | 0.013% | 15.0 bp (7.25) | 60 bp | 5.2% (6.7) |
| 1987-01 to 2005-12 | 0.157% | 0.022% | 13.5 bp (3.35) | 53 bp | 4.7% (2.9) |
| Papers | McConnell-Xu 1926-2005: 0.15% vs about 0; secondary summary 1987-2005: 0.14% vs −0.01% | | | | |

Gate: TOM mean ≥ 0.12% (0.161), other days within ±0.02% (0.015), t ≥ 4 (7.95): **pass**. The calendar code
reproduces the literature.

## B1. After the papers (STOP on item b)

| Item | Required | Achieved | |
|---|---|---|---|
| a. 1987-2018 inside − outside | ≥ 5 bp, t ≥ 2.0 | 7.9 bp, t 2.58 | pass |
| **b. 2006-2018 inside − outside, alpha** | > 0 with t ≥ 1.0; alpha > 0 | **−0.17 bp, t −0.04; alpha −0.57%** | **fail** |
| c. 1987-2018 alpha t | ≥ 2.0 | 2.62% a year, t 2.15, beta 0.18 | pass |
| d. 1987-2018 window − 4 × other | ≥ 15 bp | 30.3 bp | pass |
| e. (a) without Oct 1987 / without Sep 2008-Mar 2009 | still holds | 7.2 bp (t 2.36) / 7.9 bp (t 2.65) | pass |

Items a, c and d pass only because 1987-2005 is in the sample; the 13 years that followed carry no effect.

## The path, by decade

| Decade | TOM mean | Other | Inside − outside, bp (t) | Window − 4 × other | Alpha % (t) |
|---|---|---|---|---|---|
| 1920s (from 1926-07) | 0.234% | 0.025% | 20.9 (2.50) | 77 bp | 6.5 (2.03) |
| 1930s | 0.180% | −0.018% | 19.8 (2.44) | 79 | 6.4 (2.34) |
| 1940s | 0.170% | 0.006% | 16.5 (4.47) | 65 | 5.3 (3.90) |
| 1950s | 0.209% | 0.034% | 17.5 (5.75) | 70 | 6.4 (5.12) |
| 1960s | 0.128% | 0.011% | 11.6 (3.37) | 46 | 4.0 (2.91) |
| 1970s | 0.117% | 0.006% | 11.2 (2.14) | 45 | 3.7 (1.83) |
| 1980s | 0.188% | 0.038% | 15.0 (2.92) | 62 | 5.8 (2.81) |
| 1990s | 0.146% | 0.051% | 9.5 (2.04) | 38 | 2.9 (1.52) |
| 2000s | 0.053% | −0.002% | 5.6 (0.85) | 27 | 1.7 (0.69) |
| 2010s (to 2018) | 0.064% | 0.046% | 1.8 (0.36) | 5 | −0.03 (−0.01) |

![decades](figs/B_decades.png)

**Answers to the designer's questions.** (1) The effect did not fade after 1988 (the 1980s and 1990s are still
strong); it faded **after the 1990s**, and was gone by the 2010s. (2) Alpha and inside-minus-outside agree in
every decade, as expected for four ordinary days: R5-A's lesson (a timing effect that is only pay for risk) does
not repeat here; the beta stays near 0.18, the share of days invested. (3) In 2006-2018 the profile is flat
around month-end; in 2019-26 SPY's last day is mildly positive and the next days are not (figure). (4) Dollars:
see the information run.

![profile](figs/B_profile.png)

## Information only, not a test: SPY 2019-01 to 2026-11 (run after the stop, as round 5 did)

| Item of the would-be pass rule | Value | Would pass? |
|---|---|---|
| 1. Alpha vs SPY, NW(10) | +1.07% a year, **t 0.41**, beta 0.16 | no |
| 2. Inside − outside | +2.9 bp a day, t 0.44 | no |
| 3. Window − 4 × other | 11.7 bp (needs 15) | no |
| 4. Years > 0; alpha ex-2020; doubled costs | 4 of 8 years (needs 5); +0.43%; +0.59% | no |
| 5. Shifted windows higher than the real one (36.0 bp) | 2 of 11 (days +4: 38.6, +5: 41.9) | no |
| 6. $2,500 retail sleeve vs bills | $3,269 vs $3,136 | yes |
| 7. QQQ inside − outside | +4.1 bp (t 0.49) | yes |

Worst window on $2,500: **−$139** (turn of July/August 2019); best +$129 (February/March 2020).
The sleeve beats bills on dollars only because stocks rose a lot in these years: the four days carried
their share of that rise and no more.

![equity](figs/B_equity_info.png)
![shift](figs/B_shift_info.png)
![hist](figs/B_hist_info.png)

## Six context tests (as designed; the rule stopped before any could matter)

| Test | Turn of the month |
|---|---|
| Latency | pass: dates known a year ahead |
| Cost | **fail in recent data**: the four days earn −3 bp against four ordinary days in 2006-2018 and +12 bp in 2019-26 (information), against a gate of 15 bp |
| Exit | pass: MOC in and out |
| Robustness | **fail**: strong 1926-1999, absent 2006-2018 |
| Executable | pass: two MOC orders a month in SPY (NYSE Arca) |
| Account | pass: cash account, a $2,500 sleeve separate from R5-B |

Section 5 of the spec (the two sleeves together) is skipped, as it applies only after a pass.
