# E2: pick the pond

Lever: the universe. Same strategy idea, instruments chosen by how resting
orders actually fare instead of by spread width.
Odds of a net-positive, confirmed result: about 10%.
Spend cap: $4.70 in total, in gated steps.
Folder: `experiments/e2_pond/`.

## Terms

* **Maker / taker**: the resting order / the order that trades against it.
* **Effective half-spread**: what a taker pays relative to the mid,
  `eps * (p - m_before)`, with `eps` = +1 for a buy and -1 for a sell.
* **Realised spread at horizon h**: what the maker keeps after the price has
  reacted, `R_h = -eps * (m_{t+h} - p)`. It equals the effective half-spread
  minus the price impact. It is the maker's markout at the trade price.
* **Inverted venue**: an exchange that charges makers and pays takers (the
  reverse of Nasdaq). Takers' routers go there first, so a resting order
  there is hit before one at the same price elsewhere. Priority is bought
  with a fee instead of with speed.
* **ETF, closed-end fund, preferred share**: listed instruments whose fair
  value is pinned by something else (a basket, a net asset value, an interest
  rate), so there is little private information about them.

## Why it could clear costs

The first study chose 8 names by spread width and volume. In all 8 the
realised spread at the touch is about -0.3 cents at two minutes, roughly
minus the exchange rebate. That is the signature of a competitive market:
professional makers have bid the touch down to zero profit, and anyone
standing one tick in front of them loses about a tick. A filter cannot fix
that; a different pond might.

Makers earn a positive realised spread where competition among them is thin
or where takers are uninformed:

* names too small for professional market makers to bother with;
* instruments with a reference price (ETFs, closed-end funds, preferreds),
  where a taker rarely knows more than the reference;
* possibly inverted venues, if the orders that reach them first are the
  small, uninformed ones.

The realised spread can be measured for every name from trades and one-minute
quotes, which cost a few dollars for hundreds of names. The first study paid
for full order-by-order data on 8 names chosen blind; this screens first and
buys order-by-order data only for the survivors.

Arithmetic, cents per share: an inside quote keeps roughly
`R_120 - 1 tick + rebate - fees = R_120 - 1.17`. The 8 names have `R_120`
about -0.3, hence about -1.4, matching the first study. A name needs a
realised spread of about 1.5 cents or more at two minutes to pay. Such names
exist in principle (wide, slow instruments); whether enough of them trade
enough on Nasdaq's lit book is the open question. Expect small capacity:
tens of fills a day per name.

The honest counter-argument: wide spreads usually exist because the name is
dangerous to make markets in, and most uninformed retail orders never reach
an exchange (wholesalers fill them off-exchange). The screen may come back
empty. That would be a clean, cheap answer.

## Hypotheses

* H1: the realised spread at 120 s differs across instrument categories and
  volume buckets by more than a cent, and for some stratum of at least 20
  names its mean exceeds 1.2 cents.
* H2: the names ranked best on one week stay positive on the following two
  weeks in the full order-by-order simulation (net at 120 s above zero).
* H3 (venue): for the 8 original names, trades on inverted venues have a
  higher realised spread than trades on Nasdaq by more than the fee
  difference.

## Data and steps

All prices are `get_cost` quotes from 2026-12-13; re-quote before each
download and stop if a step exceeds its cap.

| Step | Data | Dates | Cap |
|---|---|---|---|
| 0. Calibrate the proxy | Nasdaq MBO for the 8 names (in hand) | 2025-03-10 to 03-21 | $0 |
| 1a. Candidate list | `data/screen/xnas_ohlcv1d.csv` (in hand, all Nasdaq-traded symbols, 03-03 to 03-07) | | $0 |
| 1b. Classify | Nasdaq Trader symbol directory (`nasdaqlisted.txt`, `otherlisted.txt`, free, public) | current | $0 |
| 1c. Spread pre-filter | XNAS.ITCH `bbo-1m`, candidate list, one day (2025-03-11) | | $0.50 |
| 1d. Screen | XNAS.ITCH `trades` + `bbo-1m` for names passing 1c, screen week W1 = 2025-03-10 to 03-14 | | $2.70 |
| 1e. Venue check | `trades` for the 8 original names on BATY.PITCH, EDGA.PITCH, XBOS.ITCH | 2025-03-10 to 03-21 | $0.30 |
| 2. Confirm | XNAS.ITCH `mbo` for the top 8 names, W2 = 2025-03-17 to 03-28 (10 trading days) | | $1.20 |

Reference prices: `trades` for 713 mid-volume names over 5 days quoted $2.25
and `bbo-1m` $0.47; `mbo` for the 8 original names over 15 days quoted $0.60 to
$0.79.

If 1d exceeds its cap: first cut W1 to three days (03-11 to 03-13), then
sample names within strata (keep at least 40 per stratum), in that order.

## Method

### Step 0: calibrate the proxy ($0)

From the existing `.day.pkl` files compute, for each actual displayed trade
(market-order events, aggressor known), `R_h` against the Nasdaq mid at
t + 120 s, and the same using only mids sampled once a minute (the first
one-minute snapshot at or after t + 120 s, so the horizon is 2 to 3
minutes). Check three things and stop to investigate if any fails:

* `R_120` per name is close to the simulated inside-quote gross plus one tick
  (pooled: about -0.3);
* the one-minute-snapshot version agrees with the exact version within
  0.2 cents per name;
* trades with side `N` (executions against hidden orders) are excluded and
  their share of volume is reported.

### Step 1: the screen

**Candidates (1a, 1b).** From the daily file: median price $5 to $500,
median Nasdaq dollar volume at least $0.2M, traded all 5 days. Classify
each symbol as common stock, ETF, closed-end fund, preferred or note, ADR,
or other, from the directory's ETF flag and security name; drop warrants,
rights, units and test symbols. Strata: category by dollar-volume bucket
($0.2 to 1M, $1 to 3M, $3 to 15M, above $15M).

**Spread pre-filter (1c).** Keep names whose median one-minute Nasdaq spread
between 10:00 and 15:30 is at least 3 ticks.

**Screen statistic (1d).** For every trade with a known aggressor in regular
hours after 10:00, with the last one-minute spread at least 3 ticks:

```
R        = -eps * (m_after - p)            m_after = first 1-minute mid at or after t + 120 s
inside   = R - 0.01 + rebate - fees        proxy for a quote one tick inside
```

Per name: trades per day, median trade size, mean `R`, mean `inside`,
standard error across days, and a lower bound `LCB = mean(inside) - 1 SE`.
Require at least 30 qualifying trades a day.

Outputs:
* the map: a heat map of mean `inside` by category and volume bucket, with
  the number of names in each cell;
* a scatter of `R` against median spread, one point per name, coloured by
  category;
* the ranked table of names by `LCB`.

**Venue check (1e).** For the 8 original names, the realised spread of trades
on each inverted venue against the Nasdaq mid (and against the 4-venue mid
where `data/raw/` has it), minus that venue's current maker fee (look the fee
schedules up; they change), next to the Nasdaq figure plus rebate. Report
trades per day on each venue; if there are fewer than 20 a day, say that the
venue is too thin to matter whatever the markout.

### Step 2: confirmation

Pre-register in `PREREG.md` before downloading: the 8 names (the top 8 by
`LCB`, at most 4 from any one stratum), W2, and the test below. Then run the
existing pipeline unchanged (`prepare_day` with `InsideSpreadQuoter`, latency
0.5 s, `add_markouts` with the 300 s horizon added) on W2. No model, no
filter: all fills. If E1's ladder quoter exists by then, also run delta = 0
with both fill rules, as a secondary result.

Because names are picked for looking good on W1, their W1 numbers are biased
upward. W2 is the only evidence that counts.

## Metrics

Per name and pooled: fills per stock-day, shares per fill, capture, adverse
move at 5/30/120/300 s, rebate, fees, net, day-clustered t, dollars per
stock-day. Shrinkage from W1 to W2 per name (screen proxy against simulated
net), as a figure.

## Stop conditions

1. Step 0 fails its checks and the cause cannot be found: stop, the proxy is
   not trustworthy.
2. After step 1: if no stratum of at least 20 names has mean `inside` above
   zero **and** fewer than 8 names have `LCB` above zero, stop and do not buy
   step 2. Conclusion to write up: the lit Nasdaq book is competitive
   everywhere we can see, and inside quoting is closed as an idea.
3. After step 2: success needs pooled net at 120 s above zero with
   day-clustered t >= 3, and positive net on at least 5 of the 8 names.
   Otherwise stop.
4. If the pooled result is positive but dollars per stock-day are under $5,
   record it as real but too small to trade, and stop.

## If it passes

Next steps, outside this spec: add the other venues' quotes (is our quote
really the best price nationally), E1's markout model on the new names, a
round-trip simulation with a position limit, borrow availability for short
sales in thin names, and a check with IBKR that each name is tradable by API
from a Canadian account (US-listed products should be; Canadian-listed ones
are not).

## Reuse and additions

| Reuse | Add |
|---|---|
| `data/screen/xnas_ohlcv1d.csv`, the download scripts in `experiments/d1_markout/data_scripts/` as templates (cost check before download, symbol mapping through `symbology.resolve`) | `minihawks.data.load_trades` and `load_bbo1m` for Databento `trades` / `bbo-1m` files |
| `prepare_day`, `InsideSpreadQuoter`, `add_markouts`, `CostModel`, `summarise_fills` | `toxicity/realised_spread.py`: `realised_spread(trades, mids, horizons)` and the per-name summary |
| `run_full_study.py` structure (one worker per symbol, cached days) | `experiments/e2_pond/classify_symbols.py`, `screen.py`, `confirm.py`, report figures |

Known Databento quirks from the first study: `ohlcv-1d` for `ALL_SYMBOLS`
returns `symbol = NaN` and needs mapping from `instrument_id` through
`symbology.resolve` (free); EQUS.MINI quotes are not a national best bid and
offer, so use XNAS.ITCH throughout.
