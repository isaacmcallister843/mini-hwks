# Task 0 (round 6): the yardstick, foreign curves, bond ETF closes, and R5-A's closing numbers

Mandatory, first. Folder: `experiments/r6_task0/`. Data in `data/r6/`.
Cap **$0.30**. Round 5 ran in about two hours, so there is no speed-up task.

## 1. The yardstick (no new code)

`timing.run` already takes `idle`. From this round every scored run passes
`rf=rf, idle=rf`, so idle cash earns the bill rate and `stats()` returns
alpha on a fair basis. Add one test to `experiments/common/test_timing.py`:
a rule that is never invested, run with `idle=rf`, has alpha 0 and beta 0
to rounding. Bill rate: French `rf` to 2026-10-30, then `dtb3`/252/100 (the
column is in percent a year; check the unit against `rf` on an overlap day
and print both).

## 2. Foreign government yield curves (free, official)

For R6-A. Fetch each, save the raw files under `data/r6/free/`, log URL and
UTC time. Follow links from the page named; the file names I give are from
memory and may have changed. **If a site returns a blocked page or wants a
script-driven browser, skip that country and say so.** R6-A needs at least
two of the four.

| Country | Publisher and page | What to take | Compounding (verify in the publisher's notes and record) |
|---|---|---|---|
| UK | Bank of England, "Yield curves" (`bankofengland.co.uk/statistics/yield-curves`), the nominal government liability curve archive (a zip of spreadsheets by period plus a "latest" file) | daily nominal **spot** rates at 9, 9.5 and 10 years (and 1 year), from 1990 | continuous, I believe |
| Germany | Deutsche Bundesbank time-series database, "Term structure of interest rates on listed Federal securities (method by Svensson)", daily | either the zero rates for residual maturities of 9 and 10 years (and 1 year), or the six Svensson parameters (keys beginning `BBSIS.D.I.ZST`), from 1997-08 | annual; convert with $y_c = \ln(1+y)$ |
| Canada | Bank of Canada, "Yield curves for zero-coupon bonds" (`bankofcanada.ca/rates/interest-rates/bond-yield-curves/`), the historical CSV | columns for 1, 9, 9.5 (if present) and 10 years, from 1991 (1986 to 1990 are mostly "na") | check the page's notes |
| Japan | Ministry of Finance, JGB interest-rate history, `jgbcme_all.csv` under `mof.go.jp/english/policy/jgbs/reference/interest_rate/historical/` | **par** yields at 1, 9 and 10 years, from 1990 | semi-annual par yields |

If Svensson parameters are used, the zero rate at maturity $m$ years is
$$y(m)=\beta_0+\beta_1\frac{1-e^{-m/\tau_1}}{m/\tau_1}
+\beta_2\Big(\frac{1-e^{-m/\tau_1}}{m/\tau_1}-e^{-m/\tau_1}\Big)
+\beta_3\Big(\frac{1-e^{-m/\tau_2}}{m/\tau_2}-e^{-m/\tau_2}\Big),$$
in percent; check one date against a published zero rate.

**Daily return of a 10-year bond**, same construction as round 5's `tsy10`.
With continuously compounded zero yields $y_t(m)$ as decimals and
$\Delta$ = calendar days since the previous observation over 365:
$$r_t = \exp\{-(10-\Delta)\,\tilde y_t + 10\,y_{t-1}(10)\}-1,$$
where $\tilde y_t$ is the yield at maturity $10-\Delta$, linearly
interpolated between the 9- (or 9.5-) and 10-year points on day $t$.
For Japan (par yields $y$ as decimals, semi-annual):
$r_t = -D_{t-1}\,(y_t-y_{t-1}) + y_{t-1}\Delta$ with
$D = \big(1-(1+y/2)^{-20}\big)/y$ (use $D=10$ when $|y|<10^{-6}$).

Output `data/r6/intl_daily.parquet`: `date`, `country`, `y10`, `y1`,
`ret10`, and `eom_k` computed **from that country's own dates**, with the
convention of `data/r5/daily.parquet` (0 = last observation of the calendar
month, 1 = the one before, and so on).

Checks (no month-end statistic here):
* I1 coverage by country and year; days per year between 240 and 262.
* I2 sanity: annualised standard deviation of `ret10` between 3% and 12%
  for each country and decade; correlation of weekly sums with the US
  `tsy10` weekly sums printed (expect 0.3 to 0.8).
* I3 no return above 5% in absolute value without a note (curve-fit jumps
  and file breaks show up here); list the ten largest by country.

## 3. Bond ETF closing prices (Databento)

For R6-A stage A3. Nasdaq closing cross (`XNAS.ITCH`, `statistics`,
stat_type 11, as in round 5) for **SHY, IEI, VGIT, VGLT, BND, VCIT, VCLT,
MBB, EMB, BNDX**, 2018-05-01 to 2026-11-28. Quote first; expected about
$0.05; cap $0.15. A symbol with no closing-cross rows is not Nasdaq-listed:
drop it and say so. Official closes from `EQUS.SUMMARY` for the same
symbols from 2024-07-02 (cap $0.05); they must equal the cross on the
overlap, as IEF's did.

Distributions: iShares pages for SHY, IEI, MBB and EMB (the round 5 parser).
For the Vanguard funds try the fund page once; if the table is not in the
page source, use price-only returns and drop every December window and any
window in which the price falls by more than the fund's typical monthly
distribution overnight on the first day (list them). Output
`data/r6/bond_etfs.parquet`: `date`, `symbol`, `close`, `tr` (total
return), `has_dist_table`.

## 4. The NYSE calendar for the kit

From the NYSE's own "Holidays and trading hours" page: full holidays and
early closes for 2026 and 2027. Save as `data/r6/free/nyse_calendar.csv`
with the URL. R6-A stage K uses it.

## 5. R5-A's closing numbers (information only; nothing here can reopen R5-A)

Using round 5's code and data, threshold 1%, market series for 1999-03-03
to 2018-12-31 (L0) and the SPY/QQQ book for 2019 to 2026 (L15):

1. Alpha a year and its t **with idle cash at the bill rate**, both periods.
2. Is it the fall or the risk? Let $\sigma^2_t$ be an exponentially weighted
   average of squared daily returns through day $t$, half-life 10 trading
   days. Regress $r_{t+1}$ (excess) on $1\{S_t \ge 1\%\}$ alone, then on
   $1\{S_t \ge 1\%\}$ and $\sigma^2_t$ (Newey-West 10 lags). Report both
   coefficients on the indicator with t, both periods.
3. One table: among the 10% of days with the highest $\sigma^2_t$, the mean
   next-day excess return when $S_t \ge 1\%$, when $0 < S_t < 1\%$ and when
   $S_t \le 0$, with counts.

What I am looking for: if the indicator loses most of its size once
$\sigma^2_t$ is in the regression, and risky days after rises pay about as
well as risky days after falls, then R5-A was pay for risk. If it keeps its
size, the reversal is real and the final report says so, as a fact about
the market and not as a strategy.

## What I want back

`experiments/r6_task0/report/REPORT.md` (about 80 lines):
* The sources table (URL, time, what was taken, what was skipped and why).
* Checks I1 to I3 and one figure `figs/T_intl.png`: cumulative `ret10` by
  country with the US `tsy10`, 1990 to 2026.
* The Databento quotes and spend; the symbols dropped.
* The R5-A closing table, with one sentence that answers "fall or risk?".
* The yardstick test passing.
