# Task 0 (round 5): daily-data library and the once-a-day harness

**Bottom line.** `data/r5/daily.parquet` holds 16,473 NYSE trading days, 1961-06-14 to 2026-11-25, and all seven
checks that apply pass (T7 was skipped: Stooq served a browser check instead of a file). Spend **$1.29** against a
$1.90 cap. One surprise changed the build: Databento's `XNAS.ITCH` daily bar is not a closing price. It is the last
Nasdaq print of the UTC day, after-hours trades included, and sits a median 9 to 13 bp away from the official close
for SPY, QQQ and IWM. That is as large as the effects round 5 is looking for, so it is not used for any traded ETF.

## Sources (fetched 2026-12-15, generic client name, no personal details)

| Data | Source | Fetched (UTC) |
|---|---|---|
| Market return `mkt`, bill `rf` (1926-07-01 to 2026-10-30) | Kenneth French data library, `F-F_Research_Data_Factors_daily_CSV.zip` | 01:00:03 |
| Zero-coupon yields 1961-06-14 to 2026-12-04 | Federal Reserve, `feds200628.csv` (Gürkaynak-Sack-Wright) | 01:00:06 |
| `NASDAQ100` (from 1986), `DTB3`, `VIXCLS`, `DGS5/10/20` | FRED `fredgraph.csv` | 01:00:08 to 01:00:18 |
| SPY and BIL distributions | State Street, `spdr-etf-historical-distributions.xlsx` (linked from the SPY page, "ETF Historical Distributions") | 01:01:18 |
| IEF and TLT distributions | iShares product pages 239456 (IEF) and 239454 (TLT); the distribution table is embedded in the page | 01:00:55 |
| QQQ distributions | **not obtained**: Invesco's table is loaded by a script; fallback flags used (below) | |
| Stooq ETF closes | **not obtained**: JavaScript browser check | 01:00:21 |

All URLs and times are in `data/r5/free/fetched_utc.txt`.

## Databento spend

| Request | Quote | Cap |
|---|---|---|
| `XNAS.ITCH` `ohlcv-1d`, 7 ETFs, 2018-05-01 to 2026-11-28 | $0.0236 | $0.15 |
| `EQUS.SUMMARY` `ohlcv-1d`, 6 ETFs, 2024-07-02 to 2026-11-28 | $0.0057 | $0.05 |
| `XNAS.ITCH` `ohlcv-1m` QQQ 2019-01-02 to 2026-11-28 | $1.0272 | $1.10 |
| `XNAS.ITCH` `ohlcv-1m` IEF 2023-03-01 to 2026-11-28 | $0.2180 | $0.50 |
| added: `XNAS.ITCH` `statistics` QQQ, IEF, TLT, 2018-05-01 to 2026-11-28 (Nasdaq closing cross) | $0.0124 | (inside the Task 0 cap) |
| **Total** | **$1.2868** | $1.90 |

## How each closing price was built

| ETF | 2024-07-02 on | before |
|---|---|---|
| QQQ, IEF, TLT (Nasdaq-listed) | official close (`EQUS.SUMMARY`) | Nasdaq closing cross, `XNAS.ITCH statistics` stat_type 11; identical to the official close on all 605 overlap days |
| SPY (NYSE Arca-listed) | official close | close of the last 1-minute bar before 16:00 (2019 on), last hourly bar (2018); median gap to official 0.7 bp |
| IWM, SGOV, BIL | official close | `XNAS.ITCH` daily close (after-hours included); not used for any scored return |

Total returns add each distribution on its ex-date. QQQ is price-only, and `qqq_exflag` marks the day before each
third Friday of March, June, September and December to two trading days after: 137 days since May 2018. R5-A drops
those QQQ returns from its signal and P&L, as its spec says.

## Checks

| Check | Result | Pass |
|---|---|---|
| T1 coverage | `tsy10` on every trading day 1990-01-02 to 2026-11-25 (96 bond-market holidays carry the previous curve); `mkt` to 2026-10-30 with no gaps; ETF closes on every day from 2018-05-01 for SPY, QQQ, IWM, IEF, TLT (BIL misses 2018-06-28 and 2018-07-26; SGOV misses 211 days of thin early trading) | yes |
| T2 close source | `XNAS.ITCH` daily close vs official, median absolute gap: SPY 9.0, QQQ 12.8, IWM 11.9, IEF 4.5, TLT 8.0 bp (**fails** the expected 2 to 5 bp). Replacements: Nasdaq cross 0.0 bp (QQQ, IEF, TLT), SPY 1-minute close 0.7 bp | yes, after the replacement |
| T3 15:50 bar | a bar at 15:49 on 100% of days for SPY and QQQ, 89.8% for IEF (else the last earlier bar, flagged); median absolute move 15:50 to close: SPY 9.4, QQQ 10.9, IEF 1.6 bp | yes |
| T4 bond bridge (May-Dec 2018, 168 days) | IEF vs `tsy10`: correlation 0.956, slope 0.70; TLT vs `tsy20`: 0.960, slope 0.81 (spec expected 0.7 and 0.85) | yes |
| T5 stock bridge | SPY vs `mkt`: correlation 0.996 | yes |
| T6 harness | `pos`=1 reproduces the instrument, `pos`=0 gives zero; R4-B's buy-and-hold SPY Sharpe 0.474 reproduced exactly (0.474) | yes |
| T7 Stooq | not fetched | skipped |

![coverage](figs/T_coverage.png)

![bridges](figs/T_bridges.png)

## Early closes (13:00) inside the table's ETF years

2018-07-03, 2018-11-23, 2018-12-24, 2019-07-03, 2019-11-29, 2019-12-24, 2020-11-27, 2020-12-24, 2021-11-26,
2022-11-25, 2023-07-03, 2023-11-24, 2024-07-03, 2024-11-29, 2024-12-24, 2025-07-03, 2025-11-28, 2025-12-24.
On these the "15:50" price is the 12:49 bar.

## The harness

`experiments/common/timing.py` (tests in `experiments/common/test_timing.py`, 5 pass): `run`, `stats`, `placebo`,
`blocks`, `components`, `research_cost`, `retail_cost`, `ols_nw`, `nw_mean`, `round_trips`,
`next_day_after_exit`. Position decided at close $t$ applies to day $t+1$; the cost of a change at close $t$ is
booked on day $t+1$. The SEC fee is $27.80 per million of sales.

## For the next round

* Never use an `XNAS.ITCH` `ohlcv-1d` close as a closing price. For Nasdaq-listed names the closing cross in
  `statistics` costs about $0.0015 per symbol-year and equals the official close.
* `XNAS.ITCH` daily bars also exist on many Saturdays (2018 to 2026); build calendars from official data.
* State Street publishes one spreadsheet with every SPDR distribution; iShares embeds the table in each product
  page. Invesco and Stooq need a script-driven browser and were skipped.
* The French daily file currently ends on 2026-10-30 (CRSP's monthly update).
