# R6-A pre-registration (committed before any month-end statistic on data/r6/intl_daily.parquet)

Written 2026-12-15 by the implementer, text from `experiments/round6/specs/01_r6a_month_end_abroad.md` section 3.
Task 0 fetched the UK, Germany and Japan. **Canada is not included**: the Bank of Canada's server returned
"Access Denied" (see `experiments/r6_task0/report/REPORT.md`). Three markets remain (at least two required).

> **R6-A pre-registration.** Markets: the UK, Germany and Japan (those fetched; Canada could not be fetched).
> Variable: the daily return `ret10` of a 10-year government bond computed from the official curve (Task 0).
> Window: the last **5** observations of each calendar month in that market's own file, as frozen in R5-B.
> Months: January 1990 (or the series' first full month: Germany September 1997) to November 2026.
>
> For market $c$ and month $m$: $D_{c,m}$ = mean of `ret10` on the 5 window days minus the mean on the month's
> other days. Pooled: $P_m$ = the equal-weighted mean of $D_{c,m}$ over the markets available that month.
>
> US-adjusted version: regress each market's `ret10` on the US `tsy10` return of the same date and of the
> previous US trading day (full sample, with intercept); recompute $D$ and $P$ on the residuals, $P^{res}_m$.
>
> **Pass ("the month-end bid replicates outside the US"), all required:**
> 1. Mean of $P_m$ > 0 with t ≥ 2.0 (Newey-West, 3 lags, months as the unit).
> 2. Mean of $D_{c,m}$ > 0 in every market but at most one.
> 3. Mean of $P_m$ > 0 over January 2019 to November 2026.
> 4. Mean of $P^{res}_m$ > 0 with t ≥ 1.65.
>
> One configuration. Also reported without a gate: the same with a 3-day window; each market by decade; the
> day-by-day profile.
>
> A fail does not un-pass R5-B. It means the final report will say "seen in US data only".

Readings fixed now (the simplest, written down before computing):
* "Same date" US return: `tsy10` on that calendar date if it is a US trading day, else 0 (missing); "previous US
  trading day": the last US date strictly before it. Missing values count as 0 in the regression.
* The bill rate is not subtracted: $D$ is a within-month difference, so it cancels.
* A month is used only if the market has at least 10 observations in it (so "the other days" exist).
