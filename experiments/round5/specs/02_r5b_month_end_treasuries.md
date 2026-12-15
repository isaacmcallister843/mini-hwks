# R5-B: the month-end bid. Hold a Treasury ETF only over the last days of each month

Slot: my choice. Folder: `experiments/r5b_month_end_treasuries/`. Data cap
**$0.10** (Task 0 buys the data). My odds: about 65% that the paper
reproduces, about 40% that it clears the development gate, about 15% that
it passes the test.

## 1. The idea

Every experiment so far needed a signal, and every signal was either late
or weak. This one has no signal at all. The claim is that US Treasury notes
earn their whole excess return in the last few trading days of the month,
and nothing the rest of the time. The dates are known years ahead, so there
is nothing to be late for.

I chose it because, of everything left that needs no one's permission, it
has the best ratio of edge to noise per trade (design log, "the arithmetic
that sorts them"): a published 25 bp against a 3-day standard deviation of
about 70 bp, twelve times a year.

**Terms.** *Treasury note*: a US government bond; its price rises when its
yield falls. *Duration*: how many percent the price moves when the yield
moves one percentage point (about 7.5 for IEF, about 17 for TLT). *IEF*,
*TLT*: iShares ETFs holding 7- to 10-year and 20+ year Treasuries; both are
listed on Nasdaq and pay a distribution every month. *Excess return*: the
return minus what a Treasury bill paid over the same days. *Zero-coupon
bond*: a bond with one payment at maturity; the Federal Reserve publishes
daily zero-coupon yields, from which a clean daily return can be computed
(Task 0, `tsy10`, `tsy20`). *Bond index extension*: the big bond indexes
add the month's new issues on the last business day, which lengthens the
index; funds that track it must buy longer bonds at that close. *Window
dressing*: institutions adjusting holdings before a reporting date.

**Evidence.** Hartley and Schwarz, "Predictable end-of-month Treasury
returns" (working paper, November 2019;
[PDF](https://rodneywhitecenter.wharton.upenn.edu/wp-content/uploads/2019/12/17-19.Schwarz.pdf),
read). Zero-coupon yields, January 1990 to December 2018. A 10-year
position held over the last 3 trading days of the month earns 0.25% a
month (3% a year); returns on all other days are not different from zero;
the Sharpe ratio is about 1 after costs; the window return is positive in
every five-year block, and smaller but still significant in 2015 to 2018;
the same shows in Treasury futures and swaps. They trace it to insurers
and index trackers buying on index rebalancing dates. Harvey, Mazzoleni and
Melone (R5-C's paper) note separately that funds spread month-end trades
over the last several days.

**Against.** A practitioner review (CXO Advisory, read in summary only)
reports that TLT's prices did not show the pattern. Whether that is the
ETF, the dates or the method is unknown; it is why the replication and the
ETF bridge come first.

**Who is on the other side.** Bond index funds and insurers who must buy at
the month-end close whatever the price. We would buy a few days earlier and
sell to them.

**Why it may not work.**
* Published in 2019 and already weaker in 2015 to 2018. Dealers know the
  size of each month's extension in advance.
* 2022 and 2023 were the worst bond years on record; a window that is long
  bonds three days a month shares in that.
* An ETF's closing price is not a zero-coupon yield. If the effect sits in
  specific bonds on specific minutes, an ETF held for three days may not
  catch it.
* The dollars are small: on a $2,500 sleeve, 12 trades of 17 bp (IEF) is
  about $50 a year before costs of about $14; with TLT about $120. Its
  merit is that the money is in use three days a month and free for
  anything else the rest of the time.

## 2. Definitions

`eom_k[t]` = trading days left in the month after day $t$ (Task 0). For
window length $k$:

$$\text{pos}_t = \mathbf 1\{1 \le \texttt{eom\_k}[t] \le k\},$$

so the position is bought at the close of the day with $k$ trading days
left and sold at the close of the last trading day of the month. The
**window return** of month $m$ is the compounded return over those $k$
days minus the bill return over the same calendar days (`rf`, or `DTB3`
x days / 360).

Four configurations and no others: $k \in \{3, 5\}$ x instrument
$\in \{\text{IEF}, \text{TLT}\}$. In development the instruments are
represented by `tsy10` and `tsy20` (IEF ≈ 0.7 x `tsy10`, TLT ≈ 0.85 x
`tsy20`; use the slopes Task 0 measured in check T4).

## 3. Stages and gates

**B0: can the paper be reproduced?** `tsy10`, January 1990 to December
2018. Mean window excess return for $k = 1,\dots,5$ with t (months as the
unit), and the mean excess return over the rest of the month. **Gate:** for
$k = 3$ the mean is at least 0.12% with t ≥ 3.0 (the paper has 0.25%).
Else **STOP**. Report also 1972 to 1989, which the paper did not use.

**B1: development** (to December 2018). For each of the four
configurations, on the synthetic series:

| | Required |
|---|---|
| a | 1990–2018: mean window excess return > 0 with t ≥ 3.0 |
| b | 2009–2018 alone: mean > 0 with t ≥ 2.0 |
| c | per month, mean daily excess return inside the window minus the mean outside it; the average of these differences > 0 with t ≥ 2.0 (2009–2018) |
| d | expected gross return per round trip on the ETF (the 2009–2018 mean x the T4 slope) ≥ 15 bp |
| e | if Stooq prices passed Task 0's check: the ETF's own window mean, August 2002 to December 2018, is > 0. If Stooq was not available, the ETF's own windows from May to December 2018 are reported (8 months; no gate) |

None passing: **STOP**, write the report. **Freeze** one configuration
(highest t in 2009–2018; tie: $k = 3$, then IEF). Commit `PREREG.md`.

**B2: the test.** January 2019 to October 2026 (94 month-ends; November
2026 is incomplete on disk). The frozen ETF's actual closes and
distributions.

## 4. PREREG text

> **R5-B pre-registration.** Instrument **[IEF or TLT]**, window
> **[k]** trading days: buy at the official close of the day with [k]
> trading days left in the month, sell at the official close of the last
> trading day. Total returns (distributions added on ex-dates); excess over
> the bill rate. Test months: January 2019 to October 2026. Costs: 2 bp a
> side (research), README retail model for item 6. Four configurations were
> examined on development data (1990 to 2018).
>
> **Pass rule, all required, on the test months:**
> 1. Mean net window excess return > 0 with t ≥ 2.0 (months as the unit).
> 2. The monthly inside-minus-outside difference in mean daily excess
>    return is > 0 on average, with t ≥ 1.65.
> 3. Mean gross window return ≥ 15 bp (3x the retail round trip).
> 4. Mean > 0 in at least 5 of the 8 calendar years; mean > 0 with March
>    2020 removed; net > 0 with costs doubled.
> 5. Shift the window 1 to 20 trading days earlier in the month: at most
>    one of the 20 shifted windows has a higher mean than the real one.
> 6. Retail account: $2,500 in the frozen ETF, real commissions: net profit
>    > 0 over the test months.
> 7. The other ETF, same window: mean > 0.
> 8. No ex-distribution date falls inside a window without its
>    distribution being added back (list the December windows).
>
> No other window, instrument or period will be tested.

**Stop conditions.** Fail 1: the month-end window is not in ETF prices
after 2018; closed. Pass 1, fail 2: it is bond-market drift, not the
calendar; closed. Pass 1 and 2, fail 3 or 6: real and too small at this
account size; report the size at which it would pay. Fail 7 or 8 alone:
report as a pass with a warning, and say which.

## 5. How this would run through IBKR

* No market data at all. The twelve buy dates and twelve sell dates of a
  year are known on 1 January (check the exchange holiday calendar and the
  early closes).
* Two MOC orders a month in a Nasdaq-listed ETF. Find Nasdaq's and IBKR's
  MOC cutoffs and cite them. Check whether IBKR lets a MOC order be entered
  a day ahead (good-till-date) or only on the day.
* Cash account: buy with settled cash, hold three or five days, sell. The
  proceeds settle the next day and are free for the rest of the month. No
  day trades.
* Tax and permissions: IEF and TLT are ordinary funds (a 1099, no K-1; not
  on IBKR's complex-products list). Confirm on the iShares pages and cite.

## 6. What I want back

`report/REPORT.md` (about 150 lines at most) and `report/summary.json`:

* Bottom line and which gate decided it.
* B0: the replication table for $k = 1$ to 5 beside the paper's Table 1
  numbers you can read from the PDF, and the five-year blocks beside its
  Table 4.
* `figs/B_profile.png`: mean daily excess return by trading day relative
  to month-end, from 10 days before to 10 days after, with standard-error
  bars; development and (after the PREREG) test in two panels, synthetic
  and ETF. This is the picture of the effect.
* `figs/B_blocks.png`: window mean by five-year block, 1972 to 2026, test
  blocks marked.
* `figs/B_hist.png`: histogram of window returns, development and test;
  worst and best window named.
* `figs/B_equity.png`: growth of $1 for the window rule against holding
  the ETF all month, test period.
* `figs/B_shift.png`: the 21 window means of pass-rule item 5.
* Split of test windows into quarter-ends and other month-ends
  (information only).
* Dollars: profit a year on a $2,500 sleeve, worst window, days in use.
* The IBKR items, the six context tests, spend, the PREREG commit hash.

What I am looking for, in order: (1) does the profile plot have a hump at
the end of the month, in ETF prices, after 2018; (2) is it in the last
three days or spread over five, and did it move earlier over time (a sign
of front-running); (3) the inside-minus-outside difference, which separates
a calendar effect from a bond market that simply went up or down; (4)
whether IEF and TLT agree; (5) honest dollars.
