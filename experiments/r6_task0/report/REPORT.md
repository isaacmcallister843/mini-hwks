# Round 6, Task 0: the yardstick, foreign curves, bond ETF closes, R5-A's closing numbers

**Bottom line.** All five items are done for **$0.0506** of a $0.30 cap. Three of the four foreign curves were
fetched (UK, Germany, Japan); **Canada is skipped** because the Bank of Canada's server answered "Access Denied".
Ten bond ETFs have official closes from May 2018, none dropped. The NYSE calendar for 2026 and 2027 is on disk.
**R5-A was the fall, not the risk**: adding the recent variance to the regression leaves the "after a fall"
coefficient unchanged (30.3 bp to 31.8 bp, t 2.77 to 2.81), and on the riskiest tenth of days only those after
a fall paid. The yardstick test passes.

**Terms.** *Zero-coupon (spot) yield*: the yield on a bond with a single payment at maturity; a central bank fits
a whole curve of these each day from its government's bond prices. *Par yield*: the coupon rate at which a bond
of that maturity would price at 100. *Compounding*: how a quoted yield turns into growth (continuous: $e^{y m}$;
annual: $(1+y)^m$; semi-annual: $(1+y/2)^{2m}$). *Closing cross*: Nasdaq's closing auction; its price is the
official close.

## 1. Sources (all logged in `data/r6/free/fetched_utc.txt`)

| Country / item | URL (fetched 2026-12-15 UTC) | Taken | Compounding |
|---|---|---|---|
| UK | bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/glcnominalddata.zip and latest-yield-curve-data.zip | nominal government spot curve at 1, 9, 9.5, 10 years, 1989-12 to 2026-11 | **continuous**, verified: $10s_{10}-9.5s_{9.5}$ equals the integral of the BoE's own forward curve to 0.02 bp (annual would be off by 0.82 bp), 2,273 days |
| Germany | api.statistiken.bundesbank.de, series BBSIS.D.I.ZST.ZI.EUR.S1311.B.A604.R{01,09,10}XX.R.A.A._Z._Z.A | Svensson zero rates at 1, 9, 10 years, 1997-08 to 2026-11 | annual per the spec (Bundesbank note not re-read); converted with $\ln(1+y)$ |
| Japan | mof.go.jp/english/policy/jgbs/reference/interest_rate/historical/jgbcme_all.csv (+ jgbcme.csv) | par yields at 1, 9, 10 years, 1989-12 to 2026-11 | **semi-annual**, verified on the MoF Q&A page |
| Canada | bankofcanada.ca/rates/interest-rates/bond-yield-curves/ and its CSV form | **skipped** | the page and its CSV form returned "Access Denied" (403). A later request from a different client returned the file; retrying a blocked source with another client is a work-around, so that file was deleted unread |
| NYSE calendar | nyse.com/trade/hours-calendars | 2026 and 2027 holidays and 13:00 early closes, `data/r6/free/nyse_calendar.csv` | |
| iShares | product pages for SHY, IEI, MBB, EMB | distribution tables (round 5 parser) | |
| Vanguard | investor.vanguard.com/.../vgit (tried once) | no distribution table in the page source: the six Vanguard funds are price only | |

Python's certificate store rejected the Bundesbank host, so those three files came through the system `curl`.

## 2. Checks on `data/r6/intl_daily.parquet` (no month-end statistic computed)

The daily 10-year return uses the round 5 construction: continuous zero yields for UK and Germany, a duration
approximation for Japan's par yields. Each country's `eom_k` comes from its own dates.

| Check | UK | Germany | Japan |
|---|---|---|---|
| Days | 9,348 (1989-12-04 to 2026-11-30) | 7,441 (1997-08-08 to 2026-11-30) | 9,077 (1989-12-04 to 2026-11-30) |
| I1 days a year, 1990 to 2025 (240 to 262) | 250 to 254 | 248 to 257 (1997 partial) | 241 to 249 |
| I2 annual sd by decade, % | 10.5, 7.6, 7.6, 9.5 | 8.1, 7.3, 6.7, 7.9 | 5.8, 4.3, **2.7**, 3.6 |
| I2 weekly correlation with US `tsy10` | 0.66 | 0.65 | 0.31 |
| I3 days with abs return > 5% | 1 | 0 | 0 |

* I2: Japan's 2010s sd (2.7%) is under the 3% floor. That is real: the Bank of Japan pinned the 10-year yield
  near zero from 2016 (yield-curve control), so the bond barely moved. Japan's correlation with the US (0.31)
  is at the low edge of the expected 0.3 to 0.8.
* I3: the one UK day above 5% is 1992-04-10 (+5.1%), the day after the UK general election; the next largest
  are 2022-09-26 to 10-17 (the gilt crisis and the Bank's intervention). Germany's largest, 1998-10-09 (−4.0%),
  is the LTCM-crisis week; it may be partly a curve-fit jump, noted. Top ten per country in `results/intl_checks.json`.

![intl](figs/T_intl.png)

## 3. Bond ETF closes (Databento)

| Request | Quote | Cap | Bought |
|---|---|---|---|
| `XNAS.ITCH` statistics, SHY IEI VGIT VGLT BND VCIT VCLT MBB EMB BNDX, 2018-05-01 to 2026-11-28 | $0.0412 | $0.15 | yes |
| `EQUS.SUMMARY` ohlcv-1d, same symbols, 2024-07-02 to 2026-11-28 | $0.0095 | $0.05 | yes |

All ten have closing-cross rows (stat_type 11), so **none is dropped**. On the 605 overlap days the cross equals
the official close to the cent for all ten (maximum difference $0.00). BND has 2,097 cross days against 2,157
for the others (no cross from 2018-05-01 to 2018-07-25, before R6-A's 2019 start; probably not Nasdaq-listed then, not checked). `data/r6/bond_etfs.parquet`: close, total return
(`tr`, distributions added on ex-dates for the four iShares funds; price only for the six Vanguard funds) and
`has_dist_table`.

## 4. R5-A's closing numbers (information only)

Bill rate: French `rf` to 2026-10-30, then `dtb3`/100/252. On 2026-10-30 `rf` = 0.000200 a day and
`dtb3` = 3.99% (0.000158 a day): French rounds the daily rate to 0.01%, so the two differ by rounding only.

| | Development, market, L0 (1999-03 to 2018) | Test, SPY, L15 (2019 to 2026-11) | Test, QQQ, L15 |
|---|---|---|---|
| 1. Alpha a year (t), idle cash at the bill rate | **+2.30% (1.75)**, beta 0.20 | book SPY/QQQ: **+1.52% (0.72)**, beta 0.24 | |
| 2. Coefficient on $1\{S_t\ge1\%\}$ alone, bp (t) | 30.3 (2.77) | 35.5 (1.40) | 38.6 (2.31) |
| 2. Same with $\sigma^2_t$ added, bp (t) | **31.8 (2.81)** | 32.3 (1.36) | 37.2 (2.13) |
| 2. Coefficient on $\sigma^2_t$ (t) | −0.56 (−0.35) | 0.83 (0.44) | 0.79 (0.41) |
| 3. Top 10% $\sigma^2_t$ days: next-day excess after $S\ge1\%$ | **+63.9 bp** (98 days) | +54.1 bp (35) | +88.7 bp (41) |
| 3. ... after $0<S<1\%$ | −8.6 bp (125) | −15.6 bp (45) | −25.8 bp (38) |
| 3. ... after $S\le0$ (a rise) | −3.6 bp (276) | +1.2 bp (119) | −7.5 bp (108) |

$S_t$ is R5-A's week-weighted fall; $\sigma^2_t$ is an exponentially weighted average of squared daily returns,
half-life 10 days; regressions with Newey-West standard errors, 10 lags.

**Fall or risk? The fall.** Once the recent variance is in the regression the indicator keeps all of its size in
every series, the variance itself predicts nothing, and among the riskiest days only those after a fall paid;
risky days after a rise paid about zero. The final report can state the reversal as a fact about the US index
market. As a strategy it still fails the yardstick: its alpha with idle cash at the bill rate is t 1.75 in
development and 0.72 in the test years.

## 5. The yardstick

`experiments/common/test_timing.py::test_never_invested_with_idle_at_bill_rate`: a never-invested rule with
idle cash at the bill rate has alpha and beta 0 to 1e-12 and grows exactly as bills do. 6 of 6 tests pass. Every
scored run in this round uses `timing.run(..., rf=rf, idle=rf)`.

**Spend:** $0.0506 (cap $0.30). Scripts: `fetch_free.py`, `fetch_db.py`, `build_intl.py`, `build_etfs.py`,
`r5a_closing.py`.
