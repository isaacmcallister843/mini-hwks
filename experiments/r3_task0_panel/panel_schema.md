# Panel schema: `data/r3/panel/panel_{dev,test}.parquet`

One row per name-day (stock `symbol`, trading day `date`, ET). Universe: `universe.csv` (400 Nasdaq-listed
common stocks, price at least $10, ranked by March 2025 Nasdaq dollar volume). Half days (13:00 early
closes) are not rows. Prices in USD, not split-adjusted; dividends ignored. Returns are natural-log returns.

| Column | Unit | Meaning / source |
|---|---|---|
| `date`, `symbol` | | trading day (ET), ticker as of that day |
| `O` | $ | official open = Nasdaq opening cross price. Source S4: `XNAS.ITCH` `statistics`, stat_type 1 |
| `C` | $ | official close = Nasdaq closing cross price. Source S1: `EQUS.SUMMARY` `ohlcv-1d` close |
| `C_s4` | $ | closing cross from S4 (stat_type 11), kept only to cross-check `C` |
| `O_s1_open` | $ | S1's `open` (NOT the cross: often the first consolidated trade); kept for the P0 record only |
| `volume` | shares | S1 consolidated daily volume |
| `C_prev` | $ | `C` on the previous trading day (NaN if that day is missing) |
| `rN` | log | overnight return log(O / C_prev) |
| `rD` | log | intraday return log(C / O) |
| `brk` | bool | break flag: abs(rN) > 0.25 or a missing price |
| `dv`, `dv20` | $ | C x volume; 20-day median of `dv` ending the day before (min 10 days) |
| `sdN20`, `sdD20` | log | 20-day standard deviation of rN, rD over earlier non-break days (min 15) |
| `bid0925`, `ask0925`, `last0925` | $ | `XNAS.ITCH` `bbo-1m`: Nasdaq best bid / ask in force at 09:25:00 and the last Nasdaq trade price before it |
| `bid0927`, `ask0927`, `last0927` | $ | same at 09:27:00 |
| `bid1550`, `ask1550`, `last1550` | $ | same at 15:50:00 |
| `mid0925`, `mid0927`, `mid1550` | $ | (bid+ask)/2; if the spread is above 100 bp or the quote is missing/crossed, the last trade price instead (flag `midlast…`); NaN if neither |
| `spread0925_bp`, `spread0927_bp`, `spread1550_bp` | bp | (ask-bid)/mid x 1e4 (NaN if no valid two-sided quote) |
| `midlast0925`, `midlast0927`, `midlast1550` | bool | the mid column holds the last trade price |
| `pm_vol` | shares | Nasdaq volume 08:00 to 09:00 ET (`XNAS.ITCH` `ohlcv-1h`, bar starting 08:00); 0 if no bar |
| `mN`, `mD` | log | equal-weight mean of rN, rD over that day's non-break names |
| `eN`, `eD` | log | excess returns rN - mN, rD - mD |
| `spy0925`, `spy0927`, `spy1550` | $ | SPY: close of the 1-minute bar ending at that time (`data/e3/spy_ohlcv1m.csv.gz`) |
| `spy0930` | $ | SPY: open of the 09:30 bar |
| `spy1600` | $ | SPY: close of the 15:59 bar |
| `spy1600_prev` | $ | spy1600 on the previous trading day |
| `spyN`, `spyD` | log | SPY overnight log(spy0930 / spy1600_prev), intraday log(spy1600 / spy0930) |
| `half_day` | bool | always False in the file (half days dropped) |
| `rank` | | universe rank by March 2025 Nasdaq dollar volume (1 = most traded) |

**bbo-1m convention.** A record's `ts_recv` is the minute boundary and holds the book in force at that
instant (its `ts_event` is the last update before it): "the quote at 09:27" is the record with
`ts_recv` = 09:27:00.000 ET. Checked on R2-C's files (first record of a 15:45 request has `ts_recv` 15:45:00
and `ts_event` 15:44:57).
