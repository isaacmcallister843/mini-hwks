# R3-A: the night shift. Buy in the closing auction, sell in the opening auction, on the nights that are predictable

Slot: improvement on the best surviving path (R2-C). Folder:
`experiments/r3a_night_shift/`. Needs the Task 0 panel. Extra data cap
**$0.30**. My odds of a pass: about 10%.

## 1. The idea

R2-C bought in the closing auction and sold in the next opening auction. The
mechanics worked and the reversal was real, but on an ordinary night it is
worth 5 bp and costs 4. The order types and the holding period were fine; the
*choice of night* was not. This experiment keeps R2-C's trade exactly (in at
the close, out at the open, no spread crossed, no speed) and asks on which
stock-nights the overnight move is large and known by 15:50. Two families of
signals, each from a paper.

**Family P: price pressure into the close.** Some sellers must sell at the
close whatever the price. The cleanest case is the leveraged single-stock ETF
(a fund that promises, say, twice the daily return of TSLA). To keep its
promise a fund with assets $A$ and leverage $L$ must trade $A\,(L^2-L)\,r$
dollars of the stock at the close, where $r$ is the stock's return since the
previous close: after a −5% day a 2x fund sells $0.10\,A$, and a −1x fund
sells the same amount. The size is public arithmetic by 15:50. Barbon,
Beckmeyer, Buraschi and Moerke ("Liquidity provision to leveraged ETFs and
equity options rebalancing flows: evidence from end-of-day stock prices",
SSRN 3925725; abstract and summaries read, not the full text) find that this
flow pushes prices in the direction of the day's move near the close, that
the push "quickly reverts at the next day's open", and that the leveraged-ETF
effect was the larger of their two channels but has shrunk over time in their
index-fund sample. Single-stock leveraged funds barely existed in that sample
and are now large. More generally a stock that has fallen hard all day, more
than the market, is where forced or panicked selling into the close is most
likely.

**Family T: the tug of war.** Lou, Polk and Skouras ("A tug of war: overnight
versus intraday expected returns", *Journal of Financial Economics* 134, 2019)
split each day's return into the overnight part and the intraday part and
find that each part persists in the cross-section: stocks that have been
gaining overnight keep gaining overnight and keep losing intraday, with the
spread between the two on the order of 2% a month (about 10 bp a night). They
read it as two clienteles, one that buys at the open (individuals) and one
that sells during the day (institutions). Berkman, Koch, Tuttle and Zhang
("Paying attention: overnight returns and the hidden cost of buying at the
open", *JFQA* 47, 2012) report the same shape for stocks retail traders are
watching (about +10 bp overnight and −7 bp intraday per day in their working
paper). A trader who only holds overnight, in and out through the auctions,
collects the first half and skips the second.

**Terms.** *LOC*: limit-on-close order, fills only in the closing auction at
the auction price, if that price is no worse than the limit. A *marketable*
LOC has its limit set 2% through the market so it nearly always fills (it
replaces a market-on-close order, whose cutoff is earlier). *MOO*:
market-on-open, fills in the opening auction. *Leveraged ETF (LETF)*: defined
above. *Excess return*, *research book*, *retail book*, $C$, $O$, $r^N$, $r^D$:
see the README.

**Who is on the other side, and why would they lose to us?** P: funds that
must rebalance at the close and traders who will not hold a falling stock
overnight; they pay for immediacy at the one moment we can supply it without
a speed disadvantage. T: buyers at the open who pay up, every day, for the
same stocks. **Why it may not work:** closing-auction liquidity is a business
for firms that can hedge and we cannot; a stock that fell 5% often fell for a
reason that continues overnight; the tug-of-war paper's data end in 2013 and
the pattern is now well known; the stocks with the strongest overnight habit
are the most volatile ones, and one earnings night can erase a month.

## 2. Data

* The Task 0 panel (development half first).
* **LETF list** (free, by hand): single-stock leveraged and inverse ETFs
  listed in the US whose underlying stock is in the universe. Sources: the
  issuers' own product pages (Direxion, GraniteShares, T-Rex, Tradr, Defiance,
  Leverage Shares and any other you find). Record ticker, underlying, leverage
  $L$, launch date and the page it came from in `letf_list.csv`. Use a fund
  only from its launch date.
* **LETF activity** (≤ $0.30): daily bars for those tickers over the panel
  dates, from the source Task 0 chose (or `XNAS.ITCH` `ohlcv-1d`; here a dirty
  close does not matter, only price x volume). Historical assets are not in
  our data, so use a proxy and call it one:
  $F_{i,t} = \sum_{\text{funds on } i} |L^2-L| \times \text{DV}^{20}_{\text{fund}} \,/\, \text{DV}^{20}_{i}$,
  with $\text{DV}^{20}$ the 20-day median dollar volume ending the day before.

## 3. Signals (all known at 15:50 on day $t$)

* $x_{i,t} = \log(\text{mid1550}_{i,t}/O_{i,t}) - \log(\text{SPY}_{15:50}/\text{SPY}_{09:30})$:
  how the stock has done today beyond the market.
* $z_{i,t} = x_{i,t}/\sigma^D_{i}$, with $\sigma^D_i$ the 20-day standard
  deviation of $r^D$ (earlier days only).
* $y_{i,t} = \log(\text{mid1550}_{i,t}/C_{i,t-1})$: the raw return since
  yesterday's close, which is what an LETF rebalances on.
* $S^{(n)}_{i,t}$ = mean of the excess overnight return $e^N$ over the last
  $n$ valid days up to and including this morning's; and its t-statistic form
  $S^{(n)}\sqrt{n}/\text{sd}$.

## 4. Step A1: descriptive (development half)

1. Figure `A1_overnight_by_x.png`: mean next-night excess return
   $e^N_{i,t+1}$ (bp, with day-clustered error bars) by decile of $x$, and the
   same by decile of $z$. Same figure for the push into the close,
   $\log(C_{i,t}/\text{mid1550}_{i,t})$.
2. LETF regression, pooled, standard errors clustered by day:
   $e^N_{i,t+1} = a + b\,y_{i,t} + c\,y_{i,t}F_{i,t} + u$, and the same with
   $\log(C_{i,t}/\text{mid1550}_{i,t})$ on the left. The mechanism predicts
   $c < 0$ in the first (more reversal where funds are large) and $c > 0$ in
   the second (the push). Figure `A1_letf.png`: $e^N_{t+1}$ by tercile of $y$
   for LETF names against all other names in the top 100 by dollar volume.
3. Figure `A1_tug.png`: mean $e^N_{t+1}$ and mean $e^D_{t+1}$ by decile of
   $S^{(20)}$. The paper's signature is overnight rising and intraday falling
   across deciles. Report the top-minus-bottom spread in bp a night next to
   the paper's "order of 2% a month".
4. Table: universe mean overnight and intraday return per day by month (how
   much plain drift there was to mistake for skill).

## 5. Step A2: the tradable rules (development half)

Every rule: at 15:50 pick names; for each, one marketable LOC buy (limit =
`ask1550` x 1.02; filled at $C_t$ if $C_t \le$ limit, which should be nearly
always; report the fill rate), then one MOO sell next morning at $O_{t+1}$.
Costs from the README table. Skip names with a break flag, a missing 15:50
quote, or a 15:50 spread above 100 bp.

| Family | Rule | Count |
|---|---|---|
| P, any name | $x \le -3\%$; $x \le -5\%$; $z \le -2$ | 3 |
| P, LETF names | $y \le -3\%$; $y \le -5\%$; $y \le -3\%$ and $F$ above its median | 3 |
| T | lookback $n \in \{20, 60\}$ x top decile or top 2% of names x raw mean or t-statistic form | 8 |

14 rules. Retail book for P rules: the 2 selected names with the most
negative signal; for T rules: the 2 names with the highest $S$.

For each rule report: trades a day; fill rate; per trade (bp) gross excess,
plain long-only gross, cost components, net excess with day-clustered t,
median, share of positive days, worst day; by month; by tercile of SPY's
20-day realised volatility; with the 1% of trades with the largest
$|r^N_{t+1}|$ removed (earnings nights: does the result live in the tails?);
at $1,000 and $5,000 positions; fees doubled; restricted to the top 100 names
by dollar volume (what fits in IBKR's 100 data lines); SPY-hedged in place of
universe-excess; the retail book (README).

**Gate, per family.** At least one rule with: research-book net excess mean
> 0 and day-clustered t ≥ 2; gross excess at least 2x the round-trip cost at
$2,500; retail-book plain net return over the development half > 0. No rule
in a family: **STOP that family**. Neither family: stop the experiment.

**Freeze** at most one rule per family (highest t among those passing; ties:
the one with fewer trades a day). Commit `PREREG.md` (rules, the 14 examined,
`letf_list.csv`, the pass rule below) before the test half is read.

## 6. Test half: pass rule, per frozen rule (all required)

1. Research-book net excess per trade > 0 with day-clustered t ≥ 2.5 on the
   test half, and t ≥ 3 on development and test together.
2. Gross excess per trade at least 3x the all-in round-trip cost at $2,500.
3. Net excess > 0 in each half of the test window, and with auction fees
   doubled.
4. Retail book: net excess > 0 and plain net return > 0 over the test window.
5. Permutation placebo: reassign each day's signal values to random names 200
   times; the real rule's t is above the 97.5th percentile of the placebo t's.

**Stop conditions.** Fail 1 or 2: closed in this form. Pass 1, 2, 3, 5 but
fail 4: "real but not at this account size"; report and stop.

## 7. How this would run through IBKR

* Orders: LOC at the close, MOO (`tif = "OPG"`) at the open. Two orders per
  position per day, no cancels. Cutoffs R2-C found: Nasdaq LOC until 15:58 ET;
  IBKR's pages give 09:28 ET for MOO. **Verify and cite** IBKR's own cutoff
  for a Nasdaq LOC and whether it accepts a LOC priced through the market.
* Latency is irrelevant: the decision is at 15:50 and the cutoff is minutes
  later. State the margin.
* Data. Family T needs only yesterday's and today's official opens and
  closes: say where they would come from live (IBKR daily bars, or the Task 0
  source) and whether the open is available by 15:50 the same day. Family P
  needs a 15:50 quote for every candidate: 400 names is over IBKR's 100
  streaming lines, so report the top-100 result, and the cost of the
  alternatives (four rotating batches between 15:44 and 15:50; a Quote
  Booster pack at $30 a month; snapshots at $0.01 each).
* Account. Overnight holds only, so no day trades. In a cash account the
  morning's sale settles the next day, so the same dollars cannot be used
  again that evening: report the retail book twice, with the full $5,000
  every night (margin account, nothing borrowed) and with two alternating
  $2,500 sleeves (cash account).
* Long-only. The short side (after a big up day, or the bottom of $S$) is
  reported for information and is not part of any pass rule.

## 8. What I want back

`report/REPORT.md` with the three A1 figures and the drift table, plus
`A2_rules.png` (14 rules: net excess per trade with error bars, and plain
long-only beside it), `A2_components.png` (frozen rules: gross excess, market
drift, each cost), `A2_by_month.png`, `A3_test_equity.png` (research and
retail books, excess and plain), `A3_placebo.png`. `report/summary.json`:
LETF list size and the $F$ distribution; A1 regression coefficients with
standard errors; decile tables; the 14-rule table; gates; frozen rules; test
items 1 to 5; trades a day; the IBKR facts from section 7; spend.

What I am looking for, in order: (1) the slope of the next night's excess
return on today's move, and whether it is steeper for LETF names (coefficient
$c$): is there forced selling to lean against at all; (2) whether the
tug-of-war spread is still about 10 bp a night in 2025-26 and whether its
long side alone clears 12 bp gross; (3) how much of any long-only gain is
plain overnight drift (the R2-C trap); (4) whether the result survives
removing the tail nights; (5) whether two names a night is enough to see it.
