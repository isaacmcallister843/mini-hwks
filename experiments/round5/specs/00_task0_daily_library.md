# Task 0: a daily-data library and one harness for once-a-day rules

Mandatory, first. Folder: `experiments/r5_task0_daily/`. Data under
`data/r5/` (gitignored). Shared code in `experiments/common/timing.py`. Data
cap **$1.90**. Time: about 45 minutes of work; if a free source fights back,
take its fallback and move on.

Round 4 was not slow, so there is no speed-up task this round. This task
exists because all three experiments are the same kind of object: a rule
that decides once a day, near the close, whether to hold one ETF tomorrow.
Build the data and the scoring once.

## 1. Free official data (no key, no login)

Fetch each file once, save it unchanged under `data/r5/free/` with the URL
and UTC time in `data/r5/free/fetched_utc.txt`. Generic client name, no
personal details. If a source asks for a key, a login or a captcha, skip it.

| What | Where | Used for |
|---|---|---|
| US stock market daily return, 1926-07 to the latest month: columns `Mkt-RF` and `RF` in percent; market return = `Mkt-RF` + `RF` | Kenneth French's data library, file `F-F_Research_Data_Factors_daily_CSV.zip` under `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/` (the link "Fama/French 3 Factors [Daily]" on the [library page](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)) | R5-A and R5-C development; the 1987 replay |
| Zero-coupon Treasury yields, daily from 1961: columns `SVENY01` to `SVENY30`, percent, continuously compounded (Gürkaynak, Sack and Wright) | Federal Reserve Board, `https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv` | synthetic Treasury returns for R5-B and R5-C |
| `DGS10` (10-year constant-maturity yield), `NASDAQ100` (index level from 1986), `DTB3`, `VIXCLS` | FRED, `https://fred.stlouisfed.org/graph/fredgraph.csv?id=<series>` (worked in round 4) | fallback for the yield file; second index for R5-A; bill rate; VIX |
| Distribution (dividend) history of SPY, QQQ, IEF and TLT, May 2018 to November 2026: ex-date and amount | the issuers' product pages (State Street, Invesco, iShares), downloaded or typed, page cited | total returns for the ETFs |
| Optional, third-party: daily ETF closes from inception for SPY, QQQ, IEF, TLT | Stooq CSV (`https://stooq.com/q/d/l/?s=spy.us&i=d`). Not an official source. If it needs a key or shows a captcha, skip it. | a development-period bridge between index data and ETF prices |

If the distribution tables cannot be had in 15 minutes: carry on with price
returns, and flag every ETF day whose return is within the window of a
likely ex-date (SPY and QQQ: the days around the third Friday of March,
June, September and December; IEF and TLT: the first two business days of
each month and 10 to 24 December). The experiments say what to do with the
flags.

## 2. Databento (through `experiments/common/dbget.py`, quote first)

| What | Request | Expected | Cap |
|---|---|---|---|
| Daily bars 2018-05-01 to 2026-11-28 for `SPY QQQ IWM IEF TLT SGOV BIL` | `XNAS.ITCH` `ohlcv-1d`, one request | under $0.05 | $0.15 |
| Official daily bars 2024-07-02 to 2026-11-28 for `QQQ IWM IEF TLT SGOV BIL` (SPY is on disk) | `EQUS.SUMMARY` `ohlcv-1d` | under $0.02 | $0.05 |
| QQQ 1-minute bars 2019-01-02 to 2026-11-28 | `XNAS.ITCH` `ohlcv-1m` | about $1.00 (SPY cost $0.94) | $1.10 |
| IEF 1-minute bars 2023-03-01 to 2026-11-28 | `XNAS.ITCH` `ohlcv-1m` | about $0.30 | $0.50 |

If the QQQ quote is above $1.10, do not buy it: R5-A then scores QQQ at L1
and SPY at L15, and says so. If the IEF quote is above $0.50, do not buy it:
R5-C then uses IEF's return to the previous close in its 15:50 signal.

## 3. The table to build

`data/r5/daily.parquet`, one row per NYSE trading day from 1961-06-14 (or the
first day of the yield file) to 2026-11-25, with a `source` note per column:

| Column | Definition |
|---|---|
| `mkt` | French market return (decimal), `rf` the daily bill return from the same file |
| `ndx` | daily return of the Nasdaq-100 index level (price only; say so) |
| `y20`, `y19`, `y10`, `y09`, `y05`, `y04` | zero-coupon yields, decimals |
| `tsy10` | synthetic return of holding a 10-year zero-coupon Treasury from the previous trading day: $\exp\{-(10-\Delta)\,\tilde y_t + 10\,y_{t-1}(10)\} - 1$, with $\Delta$ = calendar days / 365 and $\tilde y_t = y_t(10) - \Delta\,[y_t(10) - y_t(9)]$ |
| `tsy20`, `tsy5` | the same for a 20-year zero (with `y20`, `y19`) and a 5-year zero (with `y05`, `y04`) |
| `spy_c`, `qqq_c`, `iwm_c`, `ief_c`, `tlt_c`, `sgov_c`, `bil_c` | closing prices from May 2018: the `EQUS.SUMMARY` close where it exists, else the `XNAS.ITCH` daily close |
| `spy_tr`, `qqq_tr`, `ief_tr`, `tlt_tr` | total daily returns (price return plus the distribution on its ex-date); `*_exflag` where the distribution table is missing |
| `spy_1550`, `qqq_1550`, `ief_1550` | the close of the 1-minute bar that starts 15:49 New York time (the last print at or before 15:50); on early-close days (13:00 close; list them) the bar that starts 12:49. Missing bar: the last earlier bar that day, flagged |
| `vix` | `VIXCLS` |
| `eom_k` | trading days left in the month after this one (0 on the last trading day), from the NYSE calendar of the table itself |

Fallback if the Fed file is unreachable: build `tsy10` from `DGS10` as a par
bond, $P(y;c,n) = \frac{c}{y}\left(1-(1+\tfrac y2)^{-2n}\right) + (1+\tfrac y2)^{-2n}$,
return $= P(y_t;\,c{=}y_{t-1},\,n{=}10) - 1 + y_{t-1}\,\Delta$, and say so;
`tsy5` and `tsy20` then come from `DGS5` and `DGS20`.

## 4. The harness (`experiments/common/timing.py`)

Lift the working parts of `experiments/r4b_volatility_carry/analysis.py`
(`ols_nw`, `max_dd`, `spells`, `stats`, `placebo`, `cost_per_switch`) into
one module with tests. A rule is a series `pos[t]` in $[0, 1]$: the fraction
of the sleeve held in the instrument **over day $t+1$**, decided on day $t$.

$$R_{t+1} = \text{pos}_t \, r_{t+1} - k\,|\text{pos}_t - \text{pos}_{t-1}|$$

Functions:

* `run(pos, ret, costs)` with `costs` = research (2 bp a side) or retail
  (the commission formula in the README at a given sleeve and price, plus
  1 bp a side), and a cost multiplier.
* `stats(R, pos, mkt, rf)`: annual return, annualised standard deviation,
  Sharpe ratio over the bill rate, maximum drawdown, worst day, worst month,
  share of days invested, round trips a year, median days held, mean gross
  return per round trip in bp, **alpha** and beta against `mkt` with a
  Newey-West t (10 lags), and **on minus off**: the mean of $r_{t+1}$ on
  invested days minus the mean on other days, with a Newey-West t.
* `placebo(pos, ret, shifts)`: circular shifts of `pos` by 21, 26, 31, …
  trading days (200 shifts); returns the distribution of the chosen
  statistic.
* `blocks(R, edges)`: the same statistics by sub-period.
* `components(R, pos, ret)`: gross return on invested days, the market's
  ordinary return on those days (invested days x the full-period mean daily
  return), the remainder (the timing part), and costs.

## 5. Checks (Task 0 computes no rule's return on a test period)

| Check | Pass |
|---|---|
| T1 coverage | every trading day 1990-01-02 to 2026-11-25 has `tsy10`; `mkt` to its last published month; ETF closes on every trading day from 2018-05-01; list gaps |
| T2 close source | median absolute gap between the `XNAS.ITCH` close and the official close on the overlap (July 2024 on), per ETF, in bp. Expected under 2 bp for QQQ, IEF and TLT (Nasdaq-listed) and under 5 bp for SPY and IWM |
| T3 15:50 bar | share of days with a bar at 15:49; median absolute return from 15:50 to the close, per ETF, in bp (a size check, not a signal) |
| T4 bond bridge (May to December 2018 only) | daily correlation of `ief_tr` with `tsy10`, and of `tlt_tr` with `tsy20`, at least 0.9 each; report the two slopes (expected about 0.7 and 0.85: the ETFs hold coupon bonds a little shorter than the zeros) |
| T5 stock bridge (May to December 2018 only) | daily correlation of `spy_tr` with `mkt` at least 0.98 |
| T6 harness | `pos` ≡ 1 reproduces buy-and-hold; `pos` ≡ 0 gives zero; R4-B's buy-and-hold SPY Sharpe ratio (0.47 on its period, from `experiments/r4b_volatility_carry/report/summary.json`) is reproduced within 0.02 from the hourly file |
| T7 Stooq (if fetched) | its SPY closes match `spy_c` on 2018-05 to 2018-12 within 5 bp after adjusting for its dividend adjustment; else do not use it |

If T4 or T5 fails, stop and report: the experiments' development data would
not describe the instruments they trade.

## 6. What I want back

`report/REPORT.md` (about 60 lines) and `report/summary.json`: the sources
with URLs and fetch times; the spend; the seven checks with their numbers;
`figs/T_coverage.png` (one bar per column: first and last date);
`figs/T_bridges.png` (scatter of IEF against `tsy10` and SPY against `mkt`,
2018 only); the list of early-close days; anything about the free sources
that the next round should know.
