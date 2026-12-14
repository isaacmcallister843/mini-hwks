# R2-B: quote the thin share class, price it off the liquid one, hedge with it

Slot: my choice. Folder: `experiments/r2b_twin_classes/`. Cap **$2.00**.
My odds of a pass: about 8%.

## 1. The idea

E2 died for two reasons: we could not get out without paying a wide spread,
and we did not know what the stock was worth, so every fill might be someone
who knew more. Some companies have **two share classes with the same claim on
profits** (same dividends, differing in votes), for example a voting class and
a non-voting class. One class is usually liquid with a one-cent spread. The
other is thin with a wide spread. For the thin class both E2 problems have an
answer:

* **Fair value is known.** It is the liquid class's price times a slowly
  moving ratio (the *premium* between classes). News about the company shows up
  in the liquid class first, and we can read that price.
* **The exit is replaced by a hedge.** When someone sells us the thin class, we
  sell the same dollar amount of the liquid class at once, at a cost of about
  one cent of spread. We are then exposed only to the premium changing, not to
  the company. We wait for a buyer in the thin class for as long as it takes.

So the trade is: stand inside the thin class's wide spread, at prices that are
good against fair value, and hedge every fill in the liquid class.

**Terms.** *Share class*: a separate listed stock of the same company
(e.g. class A and class B). *Premium* $\pi_t = \log(m^{\text{thin}}_t / m^{\text{liq}}_t)$,
with $m$ the mid price. *Fair value* of the thin class:
$F_t = m^{\text{liq}}_t\, e^{\bar\pi}$, with $\bar\pi$ a slow average of past
premiums. *Hedge*: an offsetting position in the liquid class. *Edge at fill*:
how far our fill price is on the good side of $F_t$.

**Papers.** Schultz and Shive (2010, *Journal of Financial Economics* 98,
"Mispricing of dual-class shares: Profit opportunities, arbitrage, and
trading") study classes with equal cash-flow rights. From its abstract: a
simple strategy on price gaps appears profitable after transaction costs;
gaps are closed mostly by one-sided trades, not by long-short arbitrage; and
the more liquid class is usually the one that moves away. I could read only
the abstract, so no number from it is used here. Bacry, Delattre, Hoffmann and
Muzy (2013, *Quantitative Finance*, "Modelling microstructure noise with
mutually exciting point processes") model two related prices with a
cross-exciting Hawkes process; section 6 borrows that to measure which class
leads and how fast the other follows.

**Who is on the other side, and why would they lose to us?** Holders who need
that particular class and trade it with marketable orders: funds that track an
index holding both classes, family or insider holders of the voting class,
retail holders. They pay the thin class's spread because that is the only
place that class trades. They are not trading on news about the company;
someone with news would use the liquid class. **Why it may not work:** this is
a textbook arbitrage, so professional firms may already quote the thin class
tightly around fair value; the clean pairs may not be thin enough; and the
premium itself may move by more than the spread we collect.

## 2. Stage 0: build the pair list ($0)

Candidates (verify each; some may have been merged, renamed or collapsed):

* Nasdaq-listed: GOOGL/GOOG, FOXA/FOX, NWSA/NWS, LBRDA/LBRDK, LBTYA/LBTYK,
  LBTYB/LBTYK, LILA/LILAK, FWONA/FWONK, BATRA/BATRK, LLYVA/LLYVK, RUSHA/RUSHB,
  CENT/CENTA, ZG/Z, UONE/UONEK, KELYA/KELYB, SENEA/SENEB, QVCGA/QVCGB.
* NYSE-listed but also traded on Nasdaq (second tier, use only if fewer than 6
  Nasdaq-listed pairs qualify): LEN/LEN.B, HEI/HEI.A, BF.A/BF.B, MOG.A/MOG.B,
  CWEN/CWEN.A, UA/UAA, TAP/TAP.A, MKC/MKC.V, WSO/WSO.B, GTN/GTN.A, CRD.A/CRD.B,
  BIO/BIO.B, WLY/WLYB.
* Known to have **unequal dividends**, exclude: GEF/GEF.B, UHAL/UHAL.B,
  HVT/HVT.A, DGICA/DGICB, BELFA/BELFB.

Steps:
1. Resolve each symbol with Databento symbology (free) for both test windows
   below. Drop pairs missing a leg.
2. From `data/screen/ohlcv1d.csv` (daily bars from March 2025) compute per
   pair: Nasdaq dollar volume of each leg, and the standard deviation of the
   daily change in $\log(\text{close}^A/\text{close}^B)$.
3. From `experiments/e2_pond/results/prefilter.csv`, the median spread of each
   leg (convert ticks to bp with the price).
4. The **thin leg** is the one with lower dollar volume. Keep a pair if: daily
   premium change has standard deviation under 1%; no jump over 2% in the ratio
   (unequal dividends and corporate actions show up as jumps); thin-leg median
   spread at least 15 bp; liquid-leg spread at most one third of the thin leg's;
   thin-leg Nasdaq volume at least $50k a day.
5. Keep at most 10 pairs, widest thin-leg spread first. Keep GOOGL/GOOG out of
   the tradable set but include it as a **control** in the measurements if its
   data fits the cap (a pair where professionals certainly do this; expect no
   edge). **Stop** if fewer than 4 pairs qualify: report the table and stop.

Table for the report: every candidate, why kept or dropped.

## 3. Data (≤ $2.00)

Two windows of 20 trading days: **development 2025-09-08..10-03**,
**test 2026-10-05..10-30**. Download development first. The test window is
requested only after the gate and `PREREG.md`.

Per kept pair and window, from `XNAS.ITCH`, 09:30 to 16:00 ET:
* thin leg: `mbo` (expected about $0.001 to $0.006 per name-day);
* liquid leg: quotes at the finest of `bbo-1s`, `ohlcv-1s`, `bbo-1m` whose
  quoted total for the window keeps the whole experiment under the cap (get
  the three quotes, choose, and say which);
* thin leg, other venues: `mbp-1` from ARCX.PILLAR, BATS.PITCH, EDGX.PITCH,
  XNYS.PILLAR, IEXG.TOPS, to rebuild the national best bid and offer (NBBO).

If the development window alone quotes above $1.00, cut pairs from the bottom
of the list (floor 4 pairs), then days (floor 12).

## 4. Measurements on the development window

**M1. Premium behaviour.** Sample $\pi_t$ every minute (thin and liquid mids).
Per pair: standard deviation of the daily change and of the 5-minute change;
the half-life of deviations of $\pi_t$ from its slow average (AR(1) fit on
5-minute samples and on daily closes). Figure `B1_premium.png`: $\pi_t$ over
the window for each pair with the slow average.

**M2. Where the thin quotes sit.** With $F_t$ built from past data only
($\bar\pi$ = exponentially weighted average of the *previous days'* median
premium, half-life H): the distributions of (thin ask − F)/F and (F − thin
bid)/F in bp; the share of time F lies inside the thin spread. Figure
`B2_quotes_vs_fair.png`.

**M3. What the passive side of real thin-leg trades earned.** For every
thin-leg trade with a known aggressor (sign $\varepsilon$ = +1 buyer, −1 seller, price p):
* edge at fill against fair value: $-\varepsilon\,(p - F_t)/F_t$, in bp;
* hedged markout at h = 1 min, 10 min, 60 min, the close, the next close:
  $-\varepsilon\,[\,(X_{t+h} - p)/p - (m^{\text{liq}}_{t+h} - m^{\text{liq}}_t)/m^{\text{liq}}_t\,]$
  with $X$ taken two ways: the thin mid, and the fair value $F_{t+h}$.
Table per pair and pooled, with day-clustered t. Figure `B3_hedged_markout.png`.
This is the round's analogue of E2's screen: it says whether being the passive
side of the thin class, hedged, was paid.

**M4. Who leads, and how fast.** Event study: after the liquid mid moves at
least 10 bp within 5 s, the path of the thin mid and of each thin quote over
the next 1 s to 10 min (median and quartiles). If the thin quotes re-centre
within a second or two, machines are already pricing the thin class off the
liquid one. Optional, only if it quotes under $0.20: three days of `mbp-1` for
the liquid legs, and a 4-type Hawkes model (liquid mid up/down, thin mid
up/down; frozen engine) reporting the cross-branching matrix (liquid → thin
against thin → liquid). Descriptive only; no decision rests on it. Figure
`B4_lead_lag.png`.

**M5. Rival census on the thin legs.** Same as R2-A Stage 0c: improving orders
by others, the pennying hazard curve, and how real improving orders fared.

## 5. The quoting simulation

Reuse R2-A's simulator core (import it) with these rules.

* **Fair value** $F_t$ as in M2, using the liquid mid as seen 0.5 s ago.
* **Quotes.** Wanted bid = F(1 − k) rounded down to a tick; wanted ask =
  F(1 + k) rounded up. Post the bid only if it is at least one tick above the
  best bid of others and at least one tick below the best ask; otherwise no
  bid. Mirror for the ask. So we stand inside the spread only where the price
  is good against fair value by at least k.
* **Lot** $5,000 of stock (so the $0.35 commission minimum is small);
  thin-leg position limit 2 lots.
* **Repricing.** Check every second; replace an order only when the wanted
  price differs from the working price by at least max(1 tick, 5 bp of price).
  Count messages.
* **Fills.** As R2-A (strictly better than the displayed best; hidden prints
  never fill us), with the rival overlay from M5 (`none` / `empirical`).
* **Hedge.** 0.5 s after each thin fill, trade the same dollar amount of the
  liquid leg at its far touch (sell at the bid, buy at the ask), paying the
  taker fee and commission. With 1-minute liquid data, charge instead a fixed
  half-spread equal to the liquid leg's median from `prefilter.csv` plus the
  absolute 1-minute move as slippage noise.
* **Shorts.** `S0` (primary): never short the thin leg; ask only what we own;
  the hedge is a short in the liquid leg, which is easy to borrow. `S1`:
  two-sided in the thin leg with a 3%/year borrow cost.
* **Carry.** Positions and hedges are held overnight. At the end of the window
  value the thin position two ways: at F (optimistic) and at the NBBO bid
  (pessimistic); report both.
* **Grid (12 variants):** H ∈ {1 day, 5 days} x k ∈ {10, 20, 40 bp} x {S0, S1}.

P&L per pair-day, in dollars and in bp of the position limit ($10,000), split
into: edge at fill against F; hedge spread and fees; thin-leg commission and
rebate; premium change on carried inventory; end-of-window liquidation.

## 6. Gate, freeze, test

**Gate to buy the test window.** On development data: (a) M3 pooled hedged
markout at the next close, marked at F, net of one hedge round trip, is
positive with t ≥ 2; and (b) the best `S0` variant under rivals `empirical`
has mean P&L per pair-day > 0. If either fails, **STOP**.

**Freeze** the best `S0` variant by day-clustered t (and report `S1` beside
it). Commit `PREREG.md` (pairs, variant, 12 variants examined, pass rule)
before requesting the test window.

**Pass on the test window, all required:**
1. Pooled mean P&L per pair-day > 0, day-clustered t ≥ 2.5 (rivals
   `empirical`, pessimistic liquidation).
2. At least 60% of pairs positive.
3. Still > 0 with hedge delay 2 s, with rebate 0, and with the hazard doubled.
4. Edge at fill per round trip at least 3x the all-in cost per round trip.
5. Premium P&L on carried inventory does not exceed, in absolute value, half
   of the edge collected (otherwise the result is a bet on the premium).

**Stop conditions.** Fail 1 on test: closed. M2 shows the thin quotes already
centred within 5 bp of F with M4 response under 2 s on most pairs: closed as
"professionals already do this", whatever the simulation says.

## 7. How this would run through IBKR

* Orders: DAY limit in the thin leg (direct to Nasdaq), marketable limit in
  the liquid leg for the hedge. Both standard API order types.
* Live data: top-of-book for two symbols per pair: 20 lines for 10 pairs.
  The hedge decision uses the liquid quote; a 250 ms snapshot is fine because
  the 5 bp repricing band is far wider than what the liquid leg moves in that
  time. The 2 s sensitivity covers it.
* Message rate: report replaces per pair-day and orders-to-fills. A 5 bp band
  should give tens of replaces a day, not thousands.
* Capital: $10,000 limit per pair plus the short hedge (50% margin):
  about $15,000 a pair, $60k to $150k for 4 to 10 pairs at the caps. Report
  peak and average use, and the result at a $2,000 lot with the commission
  minimum biting.
* Holds are multi-day and hedged; trades per day are few. The short hedge leg
  pays a small borrow fee: include 0.5%/year.

## 8. What I want back

`report/REPORT.md` with the pair table, figures B1 to B4, plus
`B5_grid.png` (12 variants, rivals none vs empirical),
`B5_pnl_components.png` (frozen variant), `B6_test_by_pair.png`,
`B6_equity.png`. `report/summary.json`: pair list with spreads and premium
volatility; M1 half-lives; M2 quantiles; M3 table; M4 response times; gate
decision; frozen variant; test pass items 1 to 5; spend.

What I am looking for, in order: (1) how many clean pairs are thin enough
(Stage 0 table); (2) whether the passive side of the thin class was paid after
hedging (M3), and whether that survives to the next close; (3) how fast thin
quotes follow the liquid class (M4), i.e. whether we would be competing with
machines; (4) premium volatility against the spread (M1 vs M2); (5) the gap
between rivals `none` and `empirical`.
