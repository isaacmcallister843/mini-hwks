# E3: last-half-hour index momentum, gated by a Hawkes branching ratio

Lever: the market and the horizon. Leave single stocks, take liquidity in the
cheapest contract a retail account can trade, hold for 30 minutes.
Odds: about 15% that some rule here is net-positive and tradeable; about 5 to
8% that the Hawkes gate is what makes it so.
Spend cap: $4.90 (stage A $0.94, stage B up to $3.90).
Folder: `experiments/e3_intraday_momentum/`.

This is slower than the "seconds to minutes" Isaac prefers. It is here
because it is the one place where the cost of trading is small next to the
move being predicted.

## Terms

* **Future**: a contract whose price tracks an index. **MES** (Micro E-mini
  S&P 500) is worth $5 times the index; its smallest price step (tick) is
  0.25 index points = $1.25. It trades on one exchange (CME), nearly 24
  hours, long or short alike, and is available by API from IBKR Canada.
* **SPY**: the largest S&P 500 fund. Its price is about a tenth of the index
  and moves with the future almost tick for tick. Research uses SPY data
  because it is more than ten times cheaper than futures data at Databento; a live
  version would trade MES.
* **Basis point (bp)**: 0.01%.
* **Intraday momentum**: the tendency of the last half hour to continue in
  the direction the day has gone so far.
* **Branching ratio n**: the average number of further events each event
  triggers in a Hawkes model (spectral radius of the matrix
  `n_ij = mean mark * sum_k alpha_ijk`). Near 0, activity is driven from
  outside; near 1, the market is mostly reacting to itself ("reflexive").

## Why it could clear costs

**Cost.** One MES round trip, taking liquidity both ways: one tick of spread
($1.25) plus 2 x ($0.25 commission + about $0.37 exchange and regulatory fees)
= about $2.49, which is 2 ticks = 0.5 index points, or **about 0.7 to 0.8 bp**
with the index between 6,000 and 7,000. The commission is IBKR Canada's
published rate for micro futures (checked 2026-12-13); the exchange fee is
from memory, so confirm it on IBKR's fee tab.

**Move.** The last half hour of the S&P has a standard deviation of roughly
25 to 30 bp. Cost is about 3% of the typical move. In the first study, cost
plus adverse selection was larger than the whole spread being earned.

**Evidence that something is there.** Gao, Han, Li and Zhou (2018, Journal of
Financial Economics) found that the first half hour's return predicts the
last half hour's with an R-squared of about 1.6% on SPY, 1993 to 2013.
Baltussen, Da, Lammers and Martens (2021, same journal) found the same
pattern in more than 60 futures over 1974 to 2020 using the return from the
previous close to the last half hour, and tied it to hedging: dealers who
have sold options must buy when the market has risen and sell when it has
fallen, and much of that happens near the close. A correlation of 0.126
(the square root of 1.6%) on a 27 bp move is worth about 2.7 bp a day before
costs if you trade the sign every day. Published effects usually shrink after
publication; half of it would still leave about 0.6 bp a day after costs.
A widely circulated 2024 working paper (Zarattini, Aziz and Barbon) claims
much more for a related SPY rule; it is not peer reviewed and an informal
replication found far less, so it is not counted as evidence here.

**What Hawkes adds.** The direction comes from the day's return, which Hawkes
does not need to predict. Hawkes supplies a regime variable that a rolling
window cannot: how self-driven trading is right now. The hypothesis is that
continuation into the close is stronger when the branching ratio of signed
trades is high, because hedging and trend-chasing are exactly the kind of
flow that feeds on itself. This is a hypothesis with no published support
that I know of. The reverse (high reflexivity marks exhaustion) is also
plausible, so the sign is estimated, never assumed.

**Scale, so nobody is misled.** One MES contract is about $30,000 to $35,000
of exposure. A net edge of 1 bp a day is about $3.50 a day per contract. This
is a research result first and a modest income second.

## Hypotheses

* HA (base effect): trading the sign of the day's return over the last half
  hour had a positive mean net of 0.8 bp costs over 2019 to 2026.
* HB (gate): the interaction between that sign and the standardised
  branching ratio measured over 15:00 to 15:30 predicts the last-half-hour
  return, beyond what trade count, realised volatility, the size of the day's
  move and plain signed volume explain.

## Data

| Stage | Data | Range | Quote |
|---|---|---|---|
| A | XNAS.ITCH `ohlcv-1m`, SPY | 2019-01-02 to 2026-11-30 (about 1,990 days) | $0.94 |
| B | XNAS.ITCH `trades`, SPY, one window per day, 15:00 to 15:30 New York time | same days | about $0.0014 to $0.0023 a normal day (5,000 to 8,500 records), $0.007 on a March 2020 day; about $4.20 for all days at the sampled average |

Stage B cap: $3.90. If the exact quote is above it, drop the earliest days
until it fits and say so. Convert the window to UTC per day (daylight saving
changes it). Nasdaq prints are a minority sample of SPY trading; the
branching ratio of a thinned process is biased down, so only its level
relative to its own history is used.

Futures data for the same job would cost about $11 for ES one-minute bars
over 2018 to 2026 and about $150 a year for ES trades, which is why SPY is
used. If stage B is positive, a validation on ES windows is the first thing
to ask Isaac to fund.

## Method

### Stage A: is the base effect still there? ($0.94)

Clean-up: regular session only; drop half days (no bars after 13:05); drop
SPY ex-dividend dates (third Friday of March, June, September, December),
because the previous close is not comparable on those days.

Definitions, bars labelled by their start time, New York time:

```
C_prev   = close of the 15:59 bar on the previous kept day
r_ROD    = close(15:29 bar) / C_prev - 1          the day so far, known at 15:30
r_FH     = close(09:59 bar) / C_prev - 1          first half hour, including the overnight gap
r_LH     = close(15:59 bar) / open(15:31 bar) - 1  what we can earn: enter one minute after the signal
cost_t   = 0.5 / (10 * SPY price)                 two MES ticks expressed as a return
```

Rules, all fixed in advance:

* A1 (primary): position = sign(r_ROD), from 15:31 to 16:00.
* A2: position = sign(r_FH), same holding period (Gao et al.).
* A3: A1, but only on days when |r_ROD| exceeds its median absolute value
  over the previous 60 days.

For each rule: gross mean, cost, net mean (bp per day), daily t, annualised
Sharpe ratio (mean / standard deviation x sqrt(252)), hit rate, share of days
traded, a by-year table, and the cumulative net curve. Repeat with costs
doubled. Figure: scatter of r_LH against r_ROD with the fitted line and the
R-squared, to set beside the published 1.6%.

### Stage B: the Hawkes gate (up to $3.90)

Per day, from the 15:00 to 15:30 trades:

1. Keep trades with aggressor side B or A; merge prints with the same
   timestamp and side into one event (as `build_event_table` does); report
   the share dropped for side N.
2. Fit `MultiScaleHawkes(n_types=2, betas=(10, 1, 0.1, 0.01))` (memories of
   0.1, 1, 10 and 100 s), unit marks, on the window. Record the branching
   matrix, `n` (spectral radius), EM iterations and events used.
3. Gate variables:
   * `n`: reflexivity;
   * `h = ((n_bb + n_ss) - (n_bs + n_sb)) / 2`: herding, same-side triggering
     minus opposite-side triggering.
4. Controls with no Hawkes in them: number of events; realised volatility of
   one-minute returns 15:00 to 15:30; |r_ROD|; and signed volume imbalance
   `(buy - sell) / (buy + sell)` over the window.
5. Standardise each variable against its own previous 60 kept days
   (subtract the mean, divide by the standard deviation). Nothing from day t
   or later enters day t's value.

Also compute `n` from `OnlineHawkes` (half-life 10 minutes, initialised from
the previous day's batch fit) read at 15:30, as a secondary variable: does
the adaptive estimate gate better than the window fit?

**Test 1 (pre-registered regression, all days).** With `x = sign(r_ROD)` and
`y = r_LH / (60-day trailing standard deviation of r_LH)`:

```
y = a + b x + c x z_n + d x z_h + (x times each standardised control) + error
```

Report every coefficient with heteroskedasticity-robust t. The primary
statistic is the t of `c`; `d` is secondary. Repeat without controls, to show
how much of any effect the controls absorb.

**Test 2 (walk-forward trading).** From the 500th kept day onward: each day,
re-estimate Test 1 on all earlier days, and trade A1 only if the fitted
`c z_n + d z_h` is positive. Compare net results with (i) A1 every day, (ii)
A1 gated the same way by the controls alone, (iii) the sign of the signed
volume imbalance as the direction instead of r_ROD.

**Power, stated in advance.** With about 1,990 days and a 27 bp daily
standard deviation, a difference of 3 bp a day between gated-in and
gated-out days gives a t of about 2.4. Only a large effect can pass. A null
result means "not large", not "absent".

## Metrics

Basis points per day: gross, cost, net, each separately; t; Sharpe; hit rate;
days traded; by-year table; worst day and worst month; cumulative curves for
every rule on one figure. For the Hawkes fits: distribution of `n` and `h`,
their autocorrelation from day to day, correlation with each control, and
the share of days with `n` above 1.

## Stop conditions

1. Stage A: if A1 and A2 both have a gross mean at or below zero over 2019 to
   2026, stop and do not buy the trade windows. The effect the gate is meant
   to sharpen is gone.
2. Stage B: |t of c| below 2 in Test 1 with controls: stop. Hawkes adds
   nothing here.
3. Stage B: |t of c| between 2 and 3: report as suggestive, do not trade it,
   and ask Isaac whether to fund more independent data (QQQ and IWM windows,
   or ES).
4. Success needs all of: |t of c| at least 3; in Test 2 the gated rule has a
   positive net mean with t at least 2 and a higher Sharpe ratio than both
   (i) and (ii); and the result holds with costs doubled.
5. Separately from Hawkes: if A1 or A2 has a net t of at least 3 with doubled
   costs, say so plainly as a tradeable rule that does not need the model.

## If it passes

Outside this spec: validate on ES trades for a sample of days, check MES
spread and depth at 15:31 and 15:59 from `bbo-1m` (about $0.12 for three
months), then paper trade through IBKR for at least 60 sessions before any
money.

## Reuse and additions

| Reuse | Add |
|---|---|
| `MultiScaleHawkes` with `n_types=2`, `branching_matrix`, `branching_ratio` | `minihawks.data.load_trades`, `load_ohlcv` (shared with E2) |
| same-timestamp merge logic from `events/mbo.py` | `events/trades.py`: signed trade events from a `trades` file |
| `OnlineHawkes` from `00_shared_components.md` | `experiments/e3_intraday_momentum/get_bars.py`, `get_trade_windows.py` (one request per day, cost-checked, resumable), `stage_a.py`, `stage_b.py`, figures |

## Sources

* Gao, Han, Li and Zhou (2018), "Market intraday momentum", Journal of Financial Economics.
* Baltussen, Da, Lammers and Martens (2021), "Hedging demand and market intraday momentum", Journal of Financial Economics.
* Hardiman, Bercot and Bouchaud (2013), "Critical reflexivity in financial markets: a Hawkes process analysis", arXiv 1302.1405.
* Filimonov and Sornette (2015), "Apparent criticality and calibration issues in the Hawkes self-excited point process model", arXiv 1308.6756 (why `n` is used only relative to its own history).
* Zarattini, Aziz and Barbon (2024), "Beat the market: an effective intraday momentum strategy for S&P500 ETF (SPY)", Swiss Finance Institute paper 24-97 (unreviewed; not relied on).
* IBKR Canada futures commissions: https://www.interactivebrokers.ca/en/pricing/commissions-futures.php
