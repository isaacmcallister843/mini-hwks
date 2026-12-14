# R3-B: the morning gap. Buy in the opening auction what fell overnight, sell at the close or days later

Slot: my choice. Folder: `experiments/r3b_morning_gap/`. Needs the Task 0
panel; no other purchase. My odds of a pass: about 12%.

## 1. The idea

R2-C's deviation was 5 bp because nothing much happens in the last minutes of
an ordinary day. The largest regular dislocation in a stock's day is the
other auction: the open, after sixteen hours in which almost nobody could
trade. A stock that is indicated 4% lower before the open, on a morning when
the market is flat, is either repricing real news or being sold into a thin
pre-market by people who cannot wait. The first kind should keep falling or
stay; the second should come back. The opening auction lets us buy either
kind at one price with no spread and no race, so the only question is which
kind dominates, and for how long to hold.

What the papers say:

* Della Corte, Kosowski and Wang ("Market closure and short-term reversal",
  working paper, November 2015; I read a summary by CXO Advisory, not the
  paper) sort US stocks each morning on the overnight return, buy the losers
  and sell the winners at the open, and close at the end of the day. For
  1993 to 2014 they report **1.68% a day gross**, five times the classic
  close-to-close reversal, with about 100% turnover a day. A number that size
  has to be partly an artefact: their opening prices are first trades, which
  bounce between bid and ask, and a bounce is a reversal. Nobody can trade at
  a bounce. With true auction prices in liquid stocks I expect a small
  fraction of it. How small is the experiment.
* Bahcivan, Dam and Gonenc ("New avenues in expected returns: investor
  overreaction and overnight price jumps in US stock markets", University of
  Groningen SOM report 2023002-EEF, 2023; abstract only) find overreaction to
  overnight jumps with **reversal over up to five days**. If so, the better
  exit is not the same day's close but a few days later, which also suits a
  small account (no day trade, fewer orders).
* Berkman, Koch, Tuttle and Zhang (*JFQA* 47, 2012) and Akbas, Boehmer, Jiang
  and Koch ("Overnight returns, daytime reversals, and future stock returns",
  *Journal of Financial Economics* 145, 2022) document the up side: stocks
  that open high on attention give it back during the day. That side needs a
  short sale; here it is reported as a check, not traded.

**Terms.** *Gap*: the overnight return, here always relative to the market.
*Indicated gap*: the gap implied by the pre-market quote at 09:27, before the
order cutoff. *MOO / MOC*: market-on-open / market-on-close, orders that fill
in the opening / closing auction. *Quiet / loud gap*: a gap on ordinary /
unusually high pre-market volume (a rough "is there news" proxy; we have no
earnings calendar).

**Who is on the other side, and why would they lose to us?** People who sell
before or at the open after an overnight scare and pay whatever the thin
pre-market asks. Supplying that liquidity means holding a stock that just
fell, through the day or the week, which fast firms that end each day flat do
less of. **Why it may not work:** most large gaps are news (earnings,
guidance, downgrades) and news drifts rather than reverts; the opening auction
is watched by every professional desk; the paper's number is probably mostly
bounce; a few thousand dollars means two positions, so one bad gap matters.

## 2. Signals and definitions

At 09:27 on day $t$ (all from the panel):

* Indicated gap
  $g_{i,t} = \log(\text{mid0927}_{i,t}/C_{i,t-1}) - \log(\text{SPY}_{09:27}/\text{SPY}_{16:00,\,t-1})$.
* Realised gap $g^*_{i,t} = r^N_{i,t} - r^N_{\text{SPY},t}$ (known only at the
  open; used for description, never for selection).
* Pre-market volume ratio $v_{i,t}$ = `pm_vol` divided by its median over the
  previous 20 days (if the median is 0 use the mean; if `pm_vol` was dropped in
  Task 0, run without the quiet/loud split and say so). **Quiet**: $v \le 3$.
  **Loud**: $v > 3$.
* Bands: **B1** $-4\% < g \le -2\%$; **B2** $-7\% < g \le -4\%$; **B3**
  $g \le -7\%$.
* Exits: **H0** the same day's closing auction; **H1**, **H3**, **H5** the
  closing auction 1, 3, 5 trading days later.
* Excess return of a trade = its log return from $O_t$ to the exit close minus
  the universe's equal-weight return over the same span.

Skip a name on a day with a break flag, no usable 09:27 price, or a 09:27
spread above 100 bp with no last trade (Task 0 rule). A position that meets a
break flag while held is dropped and counted.

## 3. Step B1: descriptive (development half)

1. Figure `B1_intraday_by_gap.png`: mean intraday excess return $e^D_t$ (bp,
   day-clustered error bars) by decile of the realised gap $g^*$, both tails.
   Beside it the same by decile of the indicated gap $g$.
2. The paper's strategy with real prices: each day long the bottom decile of
   $g^*$ and short the top decile, open auction to close auction, gross. Mean
   per day and t, against the paper's 1.68%. One sentence on what share
   survives when the open is an auction price.
3. Figure `B1_event_path.png`: cumulative excess return from the open over
   days 0 to 5, for B1, B2, B3 and their mirror images (gap up by the same
   amounts), quiet and loud separately.
4. Table: how good is the 09:27 indication? Median $|g - g^*|$ in bp; share of
   names selected into each band whose realised gap is in the same band;
   mean $\log(O/\text{mid0927})$ for selected names (do they open lower still,
   or bounce before we get in?). Counts per day in each band, quiet and loud.

## 4. Step B2: the tradable rules (development half)

Rule = band x volume filter x exit. Entry: one MOO buy, filled at $O_t$. Exit:
one MOC sell (or marketable LOC), filled at the exit day's $C$. Costs from the
README table.

Grid: {B1, B2, B3} x {all, quiet only} x {H0, H1, H3, H5} = **24 rules**
(report "loud only" beside them for information). Retail book: each morning
fill free slots (2 in all) with the rule's candidates in order of most
negative $g$.

For each rule report: trades a day; per trade (bp) gross excess, plain
long-only gross, cost components, net excess with its t (day-clustered for
H0; for H1 to H5 the daily return of the open book with Newey-West, lag =
hold), median, share of positive days, worst day and worst single trade; by
month; by tercile of SPY's 20-day realised volatility; with the 1% largest
losses removed and with the 1% largest gains removed; at $1,000 and $5,000;
fees doubled; top 100 names by dollar volume only; **selection at 09:25 in
place of 09:27** (the latency check); the retail book (README).

One extra row for the best rule only, not part of the grid: entry by
limit-on-open at `mid0927` in place of MOO (fills only if the stock opens at
or below the 09:27 mid). It shows whether the fills we would miss are the good
ones.

**Gate.** At least one rule with: research-book net excess mean > 0 and
t ≥ 2; gross excess at least 2x the round-trip cost at $2,500; retail-book
plain net return over the development half > 0. Otherwise **STOP**.

**Freeze** one rule (highest t among those passing; ties: the shorter hold).
Commit `PREREG.md` (rule, the 24 examined, pass rule) before the test half is
read.

## 5. Test half: pass rule (all required)

1. Research-book net excess per trade > 0 with t ≥ 2.5 on the test half, and
   t ≥ 3 on development and test together.
2. Gross excess per trade at least 3x the all-in round-trip cost at $2,500.
3. Net excess > 0 in each half of the test window, with auction fees doubled,
   and with selection at 09:25.
4. Retail book: net excess > 0 and plain net return > 0 over the test window.
5. Mirror placebo: the same rule on the mirror band (gap up by the same
   amount, bought the same way) does not also have a significantly positive
   net excess (t < 2). If both are positive it is not a reversal.

**Stop conditions.** Fail 1 or 2: closed in this form. Pass 1, 2, 3, 5 but
fail 4: "real but not at this account size"; report and stop.

## 6. How this would run through IBKR

* Orders: MOO (`tif = "OPG"`) for entry, MOC or marketable LOC for exit. Two
  orders per position. IBKR's pages say Nasdaq MOO and LOO orders must be in
  before 09:28 ET (one page says LOO until 09:29:30). **Verify and cite** the
  cutoffs, and whether a MOO entered at 09:27:30 from the API is reliably
  accepted.
* Latency: the decision uses the 09:27:00 quote and the order must arrive
  before 09:28:00, so there are tens of seconds of slack. The 09:25 row in
  the results is the evidence.
* Data: a pre-market quote for each candidate at 09:27. **Verify and state**
  which IBKR subscription carries Nasdaq pre-market quotes for Nasdaq-listed
  stocks through the API, and its monthly cost. 400 names is over the 100
  streaming lines: report the top-100 result and the rotating-batch
  alternative (as in R3-A). SPY needs one line.
* Account. H0 is a day trade on every trading day, so it needs either a
  margin account used without borrowing plus a clear answer on the day-trading
  rule for Isaac (context file section 5, unconfirmed), or confirmation that a
  same-day round trip with settled cash is allowed in a cash account. H1, H3
  and H5 are not day trades and work in a cash account: with two slots and a
  hold of $H$ days, say how many trades a week the settlement cycle allows.
* Long-only. No shorts anywhere in the pass rule.

## 7. What I want back

`report/REPORT.md` with the B1 figures and tables, plus `B2_rules.png` (24
rules as a band x exit grid, quiet and all, net excess with error bars),
`B2_components.png` (frozen rule: gross excess, market move, each cost),
`B2_by_month.png`, `B3_test_equity.png` (research and retail books, excess
and plain), `B3_mirror.png`. `report/summary.json`: counts per band a day;
the decile tables; the long-short number against the paper's; the indication
table; the 24-rule table; gate; frozen rule; test items 1 to 5; the IBKR
facts from section 6; spend (should be $0).

What I am looking for, in order: (1) the shape of the intraday return across
gap deciles with true auction prices: flat, reverting or continuing, and how
much of the paper's 1.68% is left; (2) whether quiet gaps revert and loud
gaps continue (if volume separates them, that is the signal worth carrying
forward); (3) whether the excess return keeps growing from day 0 to day 5 or
is over by the first close; (4) whether the 09:27 quote is good enough to
pick the names; (5) whether the mirror band is flat.
