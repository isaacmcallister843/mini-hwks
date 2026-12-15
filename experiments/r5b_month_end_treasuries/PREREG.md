# R5-B pre-registration

Committed after development (B0 and B1 on rows to 2018-12-31) and before this experiment's code reads any 2019+
row. Development result: B0 reproduces the paper (10-year zero, last 3 days, 1990-2018: +0.26% a month, t 4.90;
paper 0.25%). All four configurations pass B1; the frozen one has the highest 2009-2018 t (3.84).

> **R5-B pre-registration.** Instrument **IEF**, window **5** trading days: buy at the official close of the day
> with 5 trading days left in the month, sell at the official close of the last trading day. Total returns
> (distributions added on ex-dates); excess over the bill rate. Test months: January 2019 to October 2026. Costs:
> 2 bp a side (research), README retail model for item 6. Four configurations were examined on development data
> (1990 to 2018).
>
> **Pass rule, all required, on the test months:**
> 1. Mean net window excess return > 0 with t ≥ 2.0 (months as the unit).
> 2. The monthly inside-minus-outside difference in mean daily excess return is > 0 on average, with t ≥ 1.65.
> 3. Mean gross window return ≥ 15 bp (3x the retail round trip).
> 4. Mean > 0 in at least 5 of the 8 calendar years; mean > 0 with March 2020 removed; net > 0 with costs doubled.
> 5. Shift the window 1 to 20 trading days earlier in the month: at most one of the 20 shifted windows has a
>    higher mean than the real one.
> 6. Retail account: $2,500 in the frozen ETF, real commissions: net profit > 0 over the test months.
> 7. The other ETF, same window: mean > 0.
> 8. No ex-distribution date falls inside a window without its distribution being added back (list the December
>    windows).
>
> No other window, instrument or period will be tested.

## How each item is computed (fixed now, before the test rows are read)

* Code: `experiments/r5b_month_end_treasuries/analysis.py test`, as committed with this file.
* Daily IEF total return = (official close + distribution on its ex-date) / previous official close - 1 (Task 0's
  `ief_tr`; closes are the Nasdaq closing cross before 2024-07-02 and `EQUS.SUMMARY` after). Bill = French `RF`.
* Window return = the compounded IEF return over the 5 trading days that end on the month's last trading day;
  excess = window return minus the compounded bill over the same days. Net = excess minus 4 bp. t = mean over
  the standard error across months (plain, months independent). 94 months.
* Item 2: for each month, the mean daily excess return on the 5 window days minus the mean on the month's other
  days; t across months.
* Item 3: mean of the window return itself (not excess), in bp.
* Item 4: "mean" is the mean window excess return; calendar-year means for 2019 to 2026 (2026 has ten months).
* Item 5: shifted window s = the 5 trading days ending s trading days before the month's last day (it may start
  in the previous month); compare mean excess returns.
* Item 6: for each window, $2,500 x window return minus the README retail cost on the buy and on the sale
  (commission min(max($0.35, 0.0035 n), 1% of value), clearing 0.0002 n, SEC fee on the sale, 1 bp a side for the
  auction, n = floor(2500 / price)); summed over the test months.
* Item 7: TLT, last 5 days, mean window excess return > 0.
* Verdict as the spec's stop conditions: fail 1 closes it; pass 1 and fail 2 closes it; pass 1 and 2 and fail 3
  or 6: too small at this size; fail 7 or 8 alone: pass with a warning.
