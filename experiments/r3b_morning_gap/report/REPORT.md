# R3-B: the morning gap (buy in the opening auction what fell overnight, sell at a close 0 to 5 days later)

**Bottom line: STOP at the B2 gate.** With true auction prices the famous overnight-reversal number
almost disappears: the paper's long-short (buy the stocks that fell most overnight, short those that rose
most, open to close) earns **7.5 bp a day (t 0.65)** here against the paper's 168 bp, i.e. about **4%** of
it. None of the 24 rules reaches t = 2; the best is t = **1.24** (B1, all volumes, hold 5 days). Per trade
the 5-day rules look large (+50 bp net excess) but that average comes from a few very volatile stocks and
the day-to-day noise swamps it. Pre-market volume does not separate reverting gaps from continuing ones.

**Terms.** *Gap*: the overnight move relative to the market (SPY). *Indicated gap* $g$: from the Nasdaq
quote at 09:27, before the 09:28 order cutoff: $g = \log(\text{mid}_{09:27}/C_{t-1}) -
\log(\text{SPY}_{09:27}/\text{SPY}_{16:00,t-1})$. *Realised gap* $g^*$: from the official open (known only
after the auction). *Quiet / loud*: pre-market volume (08:00 to 09:00) at most / above 3 times its 20-day
median. *MOO / MOC*: market-on-open / market-on-close orders, filled in the auctions. *H0, H1, H3, H5*:
exit at the closing auction 0, 1, 3, 5 trading days later. *Excess return*: the trade's log return minus
the 400-name equal-weight average over the same span. *bp*: 0.01%. *t*: mean over its standard error; for
H0 the unit is the day; for H1 to H5 it is the daily return of the book of open positions, with Newey-West
standard errors (lag = hold), which allow for the overlap of positions held several days.

## B1: what do gaps do with auction prices?

![intraday by gap](figs/B1_intraday_by_gap.png)

* **Same-day open-to-close excess return by decile of the realised gap** (left): the two most-fallen
  deciles gain +5.0 and +4.8 bp (se 6.6 and 3.7), the most-risen decile −2.5 bp (se 7.0). The shape is
  reverting, but every decile is within 2 se of zero. **By the indicated (09:27) gap** (right): flat
  (−1.0 bp for the most-fallen decile).
* **The paper's long-short with real prices:** 7.5 bp a day, t 0.65 (long leg +5.0, short leg +2.5).
  Della Corte, Kosowski and Wang report 168 bp a day for 1993 to 2014 with first-trade opens. **About 4% of
  it survives** when the open is an auction price in liquid stocks (and in a different decade); the rest
  is consistent with bid-ask bounce in first-trade prices plus decay.

![event path](figs/B1_event_path.png)

* **Days 0 to 5.** Gap-down names (solid) drift up relative to the market over five days and gap-up names
  (dashed) drift down, in both quiet and loud gaps: B1 quiet +17 bp on day 0 → +52 bp by day 5 (1,109
  events); B1 loud +20 → +73 (795); mirror B1 quiet −11 → −8, loud −28 → −20. That is a reversal shape that
  builds over the week, as Bahcivan, Dam and Gonenc suggest, but the standard errors per point are 15 to
  60 bp and the B3 quiet line has only 31 events. **Quiet and loud gaps behave the same**: pre-market volume
  is not the separator the design hoped for.

**How good is the 09:27 indication?**

| Band | Names a day (quiet / loud) | Realised gap in the same band | Median |g − g*| | Mean log(open / mid 09:27) |
|---|---|---|---|---|
| B1: −4% < g ≤ −2% | 8.6 (4.9 / 3.5) | 55% | 64 bp | **+40 bp** |
| B2: −7% < g ≤ −4% | 2.4 (0.9 / 1.5) | 56% | 85 bp | **+59 bp** |
| B3: g ≤ −7% | 1.3 (0.1 / 1.1) | 85% | 91 bp | **+31 bp** |

All names: median |g − g*| = 36 bp. The selected names open **higher** than their 09:27 mid by 30 to 60 bp
on average: part of the gap has already closed before we can buy. The Nasdaq-only pre-market quote is wide
(median 211 bp, Task 0), so about half the 09:27 "mids" are last trades; this is a data limit as much as a
market fact.

## B2: the 24 rules

![rules](figs/B2_rules.png)

Research-book mean (H0: per day; H1 to H5: per day of the open book), its t, the per-trade means, and the
retail book (2 slots of $2,500, most negative $g$ first). Cost is 4.2 to 4.5 bp a round trip.

| Rule | Trades/day | Book bp/day | t | Gross excess / trade | Plain gross / trade | Net excess / trade | Worst trade | Retail plain net $ | Pos. weeks | Worst week $ |
|---|---|---|---|---|---|---|---|---|---|---|
| B1 all H0 | 8.6 | −3.5 | −0.22 | 15.6 | 12.5 | 11.4 | −2,042 | +1,374 | 54% | −871 |
| B1 all H1 | 8.5 | 4.6 | 0.50 | 13.4 | 34.5 | 9.2 | −3,161 | +2,205 | 58% | −743 |
| B1 all H3 | 8.4 | 4.0 | 0.56 | 28.4 | 64.2 | 24.2 | −4,023 | +941 | 42% | −531 |
| **B1 all H5** | 8.3 | 8.3 | **1.24** | 56.8 | 108.1 | 52.7 | −6,566 | +3,940 | 60% | −656 |
| B1 quiet H0 | 4.9 | 11.3 | 0.62 | 21.1 | 24.6 | 16.9 | −1,901 | +2,987 | 54% | −720 |
| B1 quiet H1 | 4.8 | 6.7 | 0.56 | 17.2 | 54.8 | 12.9 | −3,161 | +3,606 | 52% | −429 |
| B1 quiet H3 | 4.8 | 12.4 | 1.23 | 22.6 | 60.2 | 18.4 | −4,023 | +4,704 | 58% | −778 |
| B1 quiet H5 | 4.7 | 10.7 | 1.18 | 55.0 | 129.8 | 50.8 | −6,566 | +6,630 | 62% | −543 |
| B2 all H0 | 2.4 | 2.4 | 0.08 | 46.0 | 51.4 | 41.7 | −3,933 | +3,184 | 61% | −679 |
| B2 all H1 | 2.4 | 0.2 | 0.01 | 49.1 | 41.9 | 44.8 | −3,682 | +3,170 | 60% | −620 |
| B2 all H3 | 2.4 | −5.6 | −0.50 | 39.1 | 67.9 | 34.8 | −3,713 | +38 | 54% | −1,054 |
| B2 all H5 | 2.3 | 5.1 | 0.62 | 101.4 | 156.1 | 97.2 | −3,088 | +1,986 | 50% | −400 |
| B2 quiet H0 | 0.9 | 0.1 | 0.00 | 80.9 | 102.7 | 76.4 | −1,588 | +1,045 | 56% | −449 |
| B2 quiet H1 | 0.9 | −31.4 | −1.00 | 69.2 | 63.8 | 64.7 | −1,772 | +1,488 | 53% | −620 |
| B2 quiet H3 | 0.9 | −10.2 | −0.47 | 52.0 | 61.1 | 47.5 | −3,276 | +1,971 | 65% | −1,054 |
| B2 quiet H5 | 0.9 | 4.1 | 0.25 | 125.4 | 163.6 | 120.9 | −3,088 | +1,617 | 58% | −745 |
| B3 all H0 | 1.3 | 20.7 | 0.55 | 37.6 | 29.7 | 33.3 | −1,873 | +1,427 | 52% | −623 |
| B3 all H1 | 1.3 | 10.2 | 0.34 | 35.7 | −17.3 | 31.4 | −2,637 | +808 | 49% | −1,074 |
| B3 all H3 | 1.2 | 6.2 | 0.29 | 28.6 | 13.2 | 24.4 | −3,741 | +895 | 49% | −470 |
| B3 all H5 | 1.2 | 17.4 | 1.02 | 70.6 | 100.2 | 66.3 | −5,610 | +648 | 49% | −513 |
| B3 quiet H0 | 0.1 | −176.9 | −1.74 | −81.3 | −53.6 | −85.7 | −1,210 | −411 | 40% | −283 |
| B3 quiet H1 | 0.1 | −153.6 | −1.50 | −176.2 | −246.5 | −180.5 | −2,637 | −364 | 43% | −691 |
| B3 quiet H3 | 0.1 | −38.7 | −0.67 | −38.2 | −68.2 | −42.5 | −2,385 | +65 | 64% | −843 |
| B3 quiet H5 | 0.1 | 25.2 | 0.75 | 159.3 | 332.3 | 155.0 | −1,812 | +1,616 | 57% | −385 |

"Loud only" rows (for information) are in `report/summary.json`; none has t above 1.11.

**Why per-trade means of +50 bp come with t near 1.** The per-trade averages are pulled up by a handful of
volatile 2025 names (crypto miners and AI momentum stocks such as HUT, BTDR, NBIS, RKLB, each +10% to +30%
in five days). Removing the best 1% of B1-all-H5 trades cuts its net from +53 to +24 bp a trade; removing
the worst 1% raises it to +85. The retail books' large dollar gains (+79% for B1-all-H5, +133% for
B1-quiet-H5 over eleven months) come from the same few names in a strong year for them; the share of
positive weeks is only 54 to 62%.

**Gate: research-book net excess > 0 and t ≥ 2; gross ≥ 2x cost; retail plain net > 0.** No rule passes
(best t 1.24) → **STOP**. No `PREREG.md`, no test half.

Checks on the best rule (B1 all H5), for the design thread:

| Check | Result |
|---|---|
| Selection at 09:25 in place of 09:27 (latency) | 1,495 trades, +71 bp net excess per trade, t 1.15 |
| Positions $1,000 / $5,000 (net per trade) | +48.4 / +53.8 bp |
| Auction fees doubled | +52.0 bp |
| Top 100 names only | 633 trades, +76.0 bp a trade |
| By SPY volatility tercile (low / mid / high) | +133 / −49 / +62 bp a trade |
| Limit-on-open at the 09:27 mid in place of MOO | fills 38%; filled trades +37 bp, **missed trades +62 bp** |

The limit-on-open row says the fills we would miss (stocks that opened above the 09:27 mid) are the
*better* ones: names already bouncing before the open keep bouncing.

![components](figs/B2_components.png)

![by month](figs/B2_by_month.png)

## IBKR feasibility (section 6)

* Orders: MOO (`tif="OPG"`) entry, MOC or marketable LOC exit; two orders per position. Nasdaq accepts
  MOO and LOO orders until 09:28 ET (Nasdaq's opening-cross FAQ: new MOO and LOO orders accepted 09:25 to
  09:28; IBKR's MOO page: Nasdaq MOO must be submitted before 09:28). Whether an API MOO sent at 09:27:30
  is reliably accepted: **[UNCONFIRMED; test on paper]**.
* Latency: decide on the 09:27:00 quote, order in by 09:28:00. The 09:25 selection gives the same picture
  (t 1.15 vs 1.24).
* Data: pre-market quotes for Nasdaq-listed stocks through the API need a Nasdaq real-time subscription
  (Nasdaq TotalView $16.50 a month non-professional per the context file; whether the cheaper US bundle
  carries pre-market Nasdaq quotes via API is **[UNCONFIRMED]**). 400 names exceed 100 lines; top 100 only
  is in the table above; rotating batches between 09:20 and 09:27 is the alternative. SPY needs one line.
* Account: H0 is a day trade every day (margin account and the day-trading question, context file
  section 5). H1, H3, H5 are not day trades and work in a cash account: with two $2,500 slots and a 5-day
  hold, the slots turn over about twice a week (1.95 trades a week in the retail book); T+1 settlement does
  not bind because sale proceeds settle the next day and a slot is reused at the earliest the morning after
  the exit.
* Long-only throughout.

## Six context tests (best rule, B1 all H5)

| Test | Result | Evidence |
|---|---|---|
| Latency | pass | 09:25 selection: t 1.15 vs 1.24 |
| Cost: gross ≥ 3x cost | pass on the mean | 56.8 bp gross vs 4.2 bp cost per trade |
| Exit: explicit exit | pass | official closing-cross price, MOC |
| Robustness | **fail** | t 1.24; driven by a few volatile names; low/mid/high-volatility terciles +133 / −49 / +62 bp |
| Executable through IBKR | pass with caveats | MOO by 09:28; pre-market data subscription unconfirmed |
| Account | pass | cash account, 5-day hold, about 2 trades a week |

## For the design thread

1. **Gate hit:** B2 gate. Deciding number: best t = 1.24 (B1 all H5) against 2.0; mirror and test half not
   reached.
2. **Most surprising:** how little of the published 168 bp a day survives true auction prices: 7.5 bp
   (4%), not significant. The selected names also open 30 to 60 bp above their 09:27 mid, so part of the
   reversal happens before an MOO order can be in.
3. **If it were my money:** not this. The one shape worth a second look is the slow five-day drift after
   gaps in both directions (event path), which would need a much longer panel (several years, cheap with
   the Task 0 sources at about $0.03 a month for prices) and a proper earnings-date filter, rather than
   pre-market volume, to separate news from noise.

Spend: **$0** beyond the panel. Dividends ignored. Configurations examined: 24 (plus 12 "loud only" for
information, and the 09:25 and limit-on-open rows on the best rule).
