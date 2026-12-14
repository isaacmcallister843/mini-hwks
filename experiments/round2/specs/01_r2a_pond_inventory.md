# R2-A: does the wide spread in thin names pay for holding the shares?

Slot: improvement on the one surviving path (E2). Folder:
`experiments/r2a_pond_inventory/`. Cap **$2.00**. My odds of a pass: about 8%.

## 1. Where this comes from

E2 found that in eight very thin Nasdaq names a quote one tick inside the
spread earned +7.2 c/share marked at the mid two minutes later (t 5.4, out of
sample). It then failed three ways: closing each fill by crossing the spread
lost 28 c; holding inventory and flattening at 15:59 lost $50 per name-day; one
rival quoting ahead of us removed the fills.

Two facts in E2's own numbers say what to test next:

* With a 100-share limit the position at the close averaged 71 shares. The
  book was **pinned at its limit most days**. Order flow in these names runs
  one way for hours, so "wait for the other side" can mean waiting until
  tomorrow.
* For any strategy, P&L marked at the final mid equals the sum over its fills
  of each fill's markout **to the end**, minus the cost of liquidating what is
  left. A 120-second markout says nothing about that sum if the price keeps
  drifting for hours. The markout fell from 7.2 c at 120 s to 5.3 c at 300 s and
  was not followed further.

So the open question is not a cleverer quote. It is whether the spread in
these names is larger than the price drift over the hours or days it takes to
get out, when we get out without paying the spread (passively, or in the
closing auction).

**Terms.** *Markout*: fill P&L marked at the mid some time later. *Inventory*:
shares held after fills that have not been offset. *Lot*: our quote size, here
$2,000 of stock. *Pennying*: posting one tick better than the best quote.
*Closing auction (closing cross)*: the single-price batch trade at 16:00 that
sets the official close; a market-on-close (MOC) order trades there without
crossing a spread. *Hazard*: the rate at which something happens per unit
time, here a rival pennying us.

## 2. Hypotheses

* **H1 (kill test).** The markout of inside-quote fills stays positive at long
  horizons (30 minutes, 2 hours, the close, the next close).
* **H2.** A long-only, inventory-capped quoting policy that never crosses the
  spread earns positive net P&L per name-day after realistic costs and after
  rivals react.
* **H3 (the Hawkes seat).** Order flow in thin names is persistent because
  large orders are split. Standing aside on the bid while selling pressure is
  predicted improves H2, and a Hawkes forecast of the flow does this better
  than a simple count.
* **H4.** It holds in months other than March 2025 and on names chosen in
  March 2025.

**Who is on the other side, and why would they lose to us?** People who must
trade a thin name now and pay its spread: funds rebalancing, holders
liquidating, algorithms working a parent order with a deadline. The spread is
wide because few market makers bother: each name offers tens of dollars a day,
below a professional desk's attention, and the risk is holding an illiquid
stock for days. A retail account has no minimum profit per name and can hold.
**Why it may not work:** the wide spread may be exactly the fair price of that
holding risk; the flow that reaches the lit book may be the informed part
(uninformed retail orders are filled off-exchange); and any second pennying
algorithm takes the fills.

## 3. Data

Stage 0 and 1 use only what is on disk: MBO for DJCO QVCGP DHIL OBT BFC PLPC
UTF BHFAL, 17 to 28 Mar 2025 (80 name-days), prepared days in `data/e1cache/`,
other-venue quotes in `data/e2/nbbo/`, E2's fills in
`experiments/e2_pond/results/confirm_fills.pkl`, daily bars in
`data/screen/ohlcv1d.csv`. **This is development data: it has been looked at.**

Stage 2 (only if the Stage 1 gate passes), cap $2.00 in total:
* Names: the 39 names with `LCB_c > 0` and `eligible` in
  `experiments/e2_pond/results/screen_names.csv` (includes the eight). The list
  is frozen; do not re-rank it.
* Windows (10 trading days each): **2025-06-02..06-13**, **2025-09-08..09-19**,
  **2026-10-05..10-16**.
* `XNAS.ITCH` `mbo`, regular hours plus the closing cross (request 09:25 to
  16:05 ET). Expected about $0.95. Then `mbp-1` from ARCX.PILLAR, BATS.PITCH,
  EDGX.PITCH, XNYS.PILLAR and IEXG.TOPS for the same names and days (expected
  about $0.35), to rebuild the national best bid and offer (NBBO).
* If quotes exceed the cap: keep the top 24 names by `LCB_c`, then drop the
  September window. Floor: 24 names x 2 windows. Symbols that no longer exist
  are dropped and listed in the report.

## 4. Stage 0: three free diagnostics on the development data

**0a. Long-horizon markouts (H1).** For every fill in `confirm_fills.pkl` (the
registered inside quote, 0.5 s latency), compute net markouts at 2, 5, 10, 30,
60, 120 minutes, at 15:59 the same day, at 09:45 and at 15:59 the next trading
day on disk. Mark three ways: Nasdaq mid, NBBO mid, and (for the two close
horizons) the official closing-cross price. Fills whose horizon runs past the
data are dropped from that horizon only. Express each also as a fraction of
the half-spread at the fill.
* Figure `A0_long_markout.png`: mean with day-clustered 95% band against
  horizon (log axis), one line per mark.
* Table: per name and pooled, markout at 2 min, 30 min, close, next close, with t.

**0b. Flow anatomy.** From the displayed-order trades (aggressor side known):
* autocorrelation of the trade sign at lags 1 to 50 trades, and of 5-minute
  net signed volume at lags 1 to 24 (per name, pooled line);
* distribution over name-days of |buy volume − sell volume| / total volume;
* **passive exit time**: for each bid fill, the time until later
  buyer-initiated volume at or above our would-be ask reaches the fill size
  (and the mirror for ask fills). Report median, 75th percentile, and the share
  not offset by the close and not by the end of the next day.
* Figures `A0_flow_persistence.png`, `A0_exit_time.png`.

**0c. Rival census.** From the MBO add, cancel and fill messages:
* share of time the Nasdaq spread is at least 4 ticks, and at least 10;
* per name-day, the number of *improving orders* by others (an add that sets a
  new best price inside the previous spread), their sizes and lifetimes;
* **pennying hazard**: after an improving order appears, the time until
  another order betters it on the same side. Kaplan-Meier survival curve
  (censored when the first order is cancelled or filled), pooled and per name;
* what happened to those real improving orders: share filled, and the realised
  markout of the filled ones at 120 s and at the close. This is the same
  strategy done by real participants with real reactions, so it is the most
  honest preview we can get for free;
* share of volume executed against hidden orders (prints with no aggressor
  side), and confirm that E2's simulator never counts such a print as our fill.
* Figures `A0_penny_hazard.png`, `A0_rival_markout.png`; table per name.

Stage 0 has no stop of its own (80 name-days are too few to kill on), but its
numbers go at the top of the report, and 0c supplies the hazard used below.

## 5. Stage 1: inventory simulator on the development data ($0)

Build `sim.py`: an event-driven replay of one name over consecutive days, with
state (inventory q, cash, average cost, working orders) carried across days.

**Clock and latency.** Decisions every 5 s and after each own fill. Every
action takes effect 0.5 s later (report 2 s as a sensitivity). A working order
is repriced only if the wanted price differs by at least one tick; count
messages per name-day.

**Quotes (long-only is primary: thin names are often impossible to borrow).**
* Quote only if the spread seen is at least `s_min`.
* Bid: one tick above the best bid of others, size one lot
  (round($2,000 / price) shares, at least 1), only while q < `Q_max`.
* Ask: one tick below the best ask of others, size min(q, one lot), only while
  q > 0.
* Never post a bid at or above our own ask.

**Fills.** Use E2's registered rule so results are comparable: when we are
strictly better than the displayed best, an aggressor order on that side fills
us first, up to the smaller of our size and the shares it printed at or through
our price; hidden-order prints never fill us. **Reproduction check, required
before anything else:** with inventory, rivals and exits switched off and a
100-share two-sided quote, the simulator must reproduce E2's +7.18 c at 120 s
within 0.1 c.

**Rivals.** Each time we post an improving quote, draw a rival reaction time
from the Stage 0c survival curve for that name (pooled curve if the name has
fewer than 30 events). From that time until our next reprice the rival stands
one tick ahead of us with the median rival size and takes fills first. We may
re-improve at the next decision, at most 3 times per side per 10 minutes.
Settings: `none`, `empirical`, `double` (hazard x 2). **`empirical` is the one
that counts**; the others are shown beside it.

**End of day.**
* `X2`: sell everything in the closing auction (MOC). Price = the official
  closing-cross price that day (identify the cross print in the MBO after
  16:00:00 and check it against `ohlcv1d.csv`; write the identification rule in
  the report). If our shares exceed 20% of that day's cross volume, price the
  whole order at the 16:00 NBBO bid instead. No cross that day: carry to the
  next day.
* `X3`: carry overnight. Any lot older than 5 trading days is sold MOC as in X2.
* For reference only, also run E2's `X1` (cross the spread at 15:59).
* At the end of the sample, remaining shares are valued at the last NBBO bid.

**Flow filter (H3).** A rule that switches the bid off:
* `none`.
* `cooloff`: bid dark for 10 minutes after each own bid fill.
* `count`: bid dark while, over the last 30 minutes, there were at least 3
  aggressor trades and (sells − buys)/(sells + buys) ≥ 0.4 by count.
* `hawkes`: a 2-type model (buyer- and seller-initiated trades, same-timestamp
  prints merged), decays 1/30, 1/300, 1/3000 per second, fitted per name on
  the earlier days of the window (no filter on the first two days), through
  the frozen engine and its cache. At each decision compute the expected
  sells minus buys over the next 30 minutes (`expected_counts`). Bid dark while
  that exceeds the 70th percentile of its own absolute value on the training
  days.

**Grid (pre-declared, 32 variants).** `s_min` ∈ {4 ticks and 10 bp, 10 ticks
and 25 bp} x `Q_max` ∈ {1 lot, 3 lots} x end of day ∈ {X2, X3} x filter ∈
{none, cooloff, count, hawkes}. Each is run under rivals `none` and `empirical`.

**Costs.** As in the README. Commission minimum: base case one $0.35 minimum
per order per day; pessimistic one per fill.

**Per variant, report:** mean, median, day-clustered t, share of positive
name-days, worst name-day of P&L in dollars and in bp of `Q_max` notional;
the P&L split into spread captured against the mid at the fill, rebate,
commission and fees, intraday price move on inventory, overnight price move,
end-of-day and end-of-sample exit cost; fills, round trips, average holding
time, share of time at the cap, messages per name-day, peak capital.

**Gate to Stage 2.** At least one variant, under rivals `empirical`, 0.5 s
latency and base costs, has mean > 0 **and** median ≥ 0 P&L per name-day,
**and** stays > 0 with the rebate set to 0. Otherwise **STOP**: the conclusion
is "the spread does not pay for the inventory", the E2 line is closed, and
nothing is bought.

**Freeze.** Choose the one variant with the highest day-clustered t (ties: the
simpler one) and its `filter = none` twin. Commit `PREREG.md` (variant, names,
windows, pass rule, 32 variants x 2 rival settings examined) before requesting
Stage 2 data.

## 6. Stage 2: three later windows (≤ $2.00)

Run the frozen variant and its twin, unchanged, on all names and windows.
Estimate the rival hazard afresh in each window from that window's first five
days and apply it to the last five; apply the March curve to the first five.
Refit the Hawkes model only as the frozen rule says. Re-run 0a and 0c on the
new data.

**Pass, all required:**
1. Pooled mean P&L per name-day > 0 with day-clustered t ≥ 2.5 (rivals
   `empirical`, 0.5 s, base costs).
2. Positive mean in at least 2 of the 3 windows.
3. At least 55% of names with positive total P&L.
4. Still > 0 under each of: rebate 0; 2 s latency; commission minimum per fill.
5. Gross spread captured per round trip at least 3x the all-in cost per round
   trip (context cost test).

**Stop conditions.** Fail 1: the Nasdaq inside-quote pond is closed for good.
Do not retune on Stage 2 data. Pass 1 to 5 but under $10 per name-day or under
3 bp a day on capital: real but too small; report and stop.

H3 is judged separately on Stage 2: paired difference in P&L per name-day,
frozen variant minus twin, and `hawkes` minus `count` if the frozen filter is
either of them. Report the t; under 2 means "no evidence the filter helps".

## 7. How this would run through IBKR (context executable test)

* Orders: DAY limit orders routed directly to Nasdaq (to earn the add rebate;
  SMART routing may send them elsewhere), MOC for the daily exit. All are in
  the API's supported list.
* Message rate: report replaces per name-day and the ratio of orders sent or
  modified to orders filled. If that ratio is above 20, add a minimum quote
  life of 30 s and report the effect; IBKR polices this ratio.
* Live data: top-of-book for up to 39 names fits the default 100 data lines.
  The 250 ms snapshots are adequate because these books change a few times a
  minute; the 2 s latency sensitivity covers it. The `count` filter needs only
  last-trade ticks classified against the quote. The `hawkes` filter needs the
  same events, not order-by-order data.
* Capital: `Q_max` notional x names: $2,000 to $6,000 a name, so roughly $80k
  to $230k if every name sat at its cap at once. Report the peak and the
  average actually used, and the result at a $1,000 lot, so Isaac can scale it.
* Overnight positions, long only: no borrow, no day-trade counting issue for
  the carried variant.
* A quote under 100 shares is an odd lot and is not part of the protected
  national quote, so fewer orders may be routed to it than a round lot would
  attract. The replay only counts orders that reached Nasdaq anyway. Say so in
  the report.

## 8. What I want back

`report/REPORT.md` with the figures named above plus:
* `A1_grid.png`: the 32 variants, mean P&L per name-day with error bars, rivals
  none vs empirical;
* `A1_pnl_components.png`: stacked components for the frozen variant;
* `A1_inventory_paths.png`: inventory through time for 3 typical name-days;
* `A2_windows.png`: Stage 2 P&L by window and by name;
* `A2_equity.png`: cumulative P&L of the equal-weight portfolio.

`report/summary.json`: reproduction number; 0a markouts by horizon and mark;
0b exit-time quantiles; 0c hazard quantiles and rival markouts; Stage 1 table
(all 64 rows); gate decision; frozen variant; Stage 2 pass items 1 to 5 with
numbers; spend.

What I am looking for, in order: (1) does the markout survive to the close
and the next close (0a); (2) how real participants who pennied actually fared
(0c); (3) whether inventory ever turns over without the auction (0b, holding
times); (4) the gap between rivals `none` and `empirical`; (5) whether any
filter beats `none`, and whether Hawkes beats the count.
