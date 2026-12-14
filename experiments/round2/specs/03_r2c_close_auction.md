# R2-C: supply liquidity in the closing auction, hold overnight, sell at the open

Slot: dark horse (a different market mechanism, taken from the market-design
and closing-auction literature). Folder: `experiments/r2c_close_auction/`.
Cap **$2.50**. My odds of a pass: about 12%.

## 1. The idea

Everything we tested so far was in the continuous market, where the fastest
quote wins. US stocks also trade twice a day in a **batch auction**: all
orders collected, one price, everyone filled at that price at the same
instant. In a batch there is no race. Budish, Cramton and Shim (2015,
*Quarterly Journal of Economics*, "The high-frequency trading arms race:
frequent batch auctions as a market design response") argue this is exactly
why batching removes the advantage of speed. A trader with a 0.5 s delay loses
nothing in an auction.

What happens in the closing auction is documented by Bogousslavsky and
Muravyev ("Who trades at the close? Implications for price discovery and
liquidity", *Journal of Financial Markets* 66, 2023; I read the December 2020
working-paper version in full). Their sample is NYSE and Nasdaq common stocks,
2010 to 2018. The numbers that matter here:

* The auction is where index funds and ETFs trade (7.5% of all volume in
  2018). They want the closing price whatever it is, so they do not shop
  around.
* The auction price differs from the mid quote at 16:00 by **8.1 bp on
  average** (20.6 bp in the smallest fifth of stocks, 2.7 bp in the largest).
  Mostly this is half the bid-ask spread: the auction prints at the bid when
  sellers dominate and at the ask when buyers do (half-spread 7.6 bp, extra
  impact 0.6 bp).
* **About 85% of that gap is undone by 09:45 the next morning** (regression
  slope −0.85; essentially complete for large stocks; −0.91 to −0.95 after
  adjusting for the spread). A third to a half is undone within 40 minutes
  after the close. By contrast only 19% of the last five minutes' return
  reverses. So the gap is price pressure, not news.
* They read the reversal as pay for whoever takes the other side: exchange
  fees are charged to both sides in the auction, fills are uncertain, and the
  position must be carried overnight.
* They cite Wu and Jegadeesh (2020, "Closing auctions: information content and
  timeliness of price reaction", SSRN 3732955) as arguing that reversal
  strategies on market-on-close imbalances are profitable. I could not open
  that paper, so nothing here relies on it.

The trade: when the published imbalance says sellers dominate, put in a buy
order for the auction. We buy at about the bid without queueing and without
speed. Hold overnight. Sell in the next morning's opening auction, which also
has no spread to cross. Expected gross gain: about the half-spread at the
close.

**Terms.** *Closing cross / opening cross*: Nasdaq's closing and opening
auctions. *MOC / LOC*: market-on-close / limit-on-close orders, which trade
only in the closing cross (LOC only if the cross price is no worse than its
limit). *MOO*: market-on-open. *Imbalance*: shares on one side that cannot be
matched at the current reference price; Nasdaq publishes it with its side
during the last ten minutes. *Paired shares*: shares already matched.
*Deviation*: $d = \log(P^{\text{cross}} / m_{16:00})$, with $m$ the mid.

**Who is on the other side, and why would they lose to us?** Index funds, ETFs
and option hedgers who must trade at the close and accept the closing price.
They knowingly give up a few bp for certainty. The fastest firms prefer to be
flat overnight, so this liquidity is supplied by slower capital that can hold.
We can hold. **Why it may not work:** the paper's data end in 2018 and auction
liquidity provision has become a business since; the gain per trade is a few
bp against an overnight move of 100 bp or more, so it needs many positions and
patience; our order fills more often on the days the price is falling for a
reason; auction fees and the $0.35 commission minimum take 1 to 5 bp per
round trip depending on price and size.

## 2. Universe and data (≤ $2.50)

**Universe**, from `experiments/e2_pond/results/prefilter.csv` (March 2025
statistics) joined with `data/e2/nasdaqlisted.txt`:
* Nasdaq-listed common stocks only (the Nasdaq cross sets the official close
  only for Nasdaq listings), not ETFs, not test issues;
* price ≥ $20 (keeps the per-share costs small in bp);
* median spread between 8 and 60 bp (wide enough that the half-spread is at
  least about 3x the round-trip cost, the context cost test);
* Nasdaq dollar volume $1M to $50M a day.
* Sample **150 names**, stratified evenly over dollar-volume terciles, fixed
  seed. Add **20 control names**: the largest by dollar volume with spread
  under 3 bp, to check we reproduce the paper's large-stock numbers.
* Resolve symbols for 2026 with Databento symbology; drop the missing.

**Days.** Development: the 30 trading days from **2026-06-01**. Test: the 30
trading days from **2026-09-08** (includes the 18 September index rebalance
and quarter-end). Test data is requested only after `PREREG.md`.

**Per name-day, from `XNAS.ITCH`** (convert ET to UTC per day, as E3's
`get_trade_windows.py` does):
1. `imbalance`, 15:49:50 to 16:00:10 ET.
2. `trades`, 15:59:50 to 16:00:30 ET and, next morning, 09:29:50 to 09:30:40 ET
   (the cross prints).
3. `bbo-1m`, 15:45 to 16:00 and 09:30 to 09:50 ET.
4. `ohlcv-1d` for the whole span plus the 25 trading days before it (average
   daily volume; cross-check of the official open and close).
SPY overnight returns come from `data/e3/spy_ohlcv1m.*`, already on disk.

**Pilot before buying in bulk (a few cents):** 3 names x 2 days. Inspect the
`imbalance` fields (`ref_price`, `paired_qty`, `total_imbalance_qty`, `side`,
`cont_book_clr_price` = near price, `auct_interest_clr_price` = far price;
check against Databento's field table), the message times, and identify the
closing and opening cross prints in `trades` (the large print just after
16:00:00 / 09:30:00 whose size matches the last paired quantity; confirm two
of them against the official close in `ohlcv-1d` or a public source). Write the
identification rule into the report.

**Sizing rule.** Quote the development window. If it is above $1.25, cut
names proportionally in each stratum (floor 80 + 10 controls), then days
(floor 20). If the floor still quotes above $1.25, do not buy; report.

## 3. Step C1: is the effect still there? (development window)

For every name-day with a closing cross:
* $d = \log(P^{\text{cross}}/m_{16:00})$ and $|d|$ in bp: mean and quantiles
  by dollar-volume tercile and for the controls. Compare with the paper
  (8.1 bp overall, 2.7 bp large).
* Share of crosses at the bid, at the ask, inside, outside the 16:00 quote.
* Reversal regression, pooled with standard errors clustered by day:
  $\log(m_{09:45,\,t+1}/P^{\text{cross}}_t) = a + b\,d_t + e$, and the same with
  the next **opening-cross price** in place of $m_{09:45}$. The paper's b is
  −0.85.
* Figures `C1_deviation_hist.png`, `C1_reversal_scatter.png` (binned means of
  the overnight return against d, with the fitted line).

**Stop:** pooled b above −0.3 (less than 30% reverses) on both versions: the
effect is gone in 2026. Report and stop.

## 4. Step C2: what is known in time?

At decision times τ ∈ {15:54:30, 15:57:30}, from the latest imbalance message
at or before τ: side s (+1 buy imbalance, −1 sell), imbalance I, paired P,
$x = s\,I/(I+P)$, I divided by 20-day average daily volume, reference price,
and the Nasdaq mid and spread at τ (`bbo-1m`).
* Table and figure `C2_dev_by_imbalance.png`: mean d (bp) and mean overnight
  return by decile of x, at each τ.
* How often the imbalance side at τ equals the sign of d; how often it flips
  between τ and the cross.

## 5. Step C3: the tradable rule

At τ, for each name passing the rule, send one LOC order against the
imbalance, held to the cross, then one MOO order the next morning.

* **Entry order.** Buy (if sellers dominate) with limit = the Nasdaq mid at τ
  minus κ half-spreads; mirror for sells. Size = min($5,000 / price, 1% of
  paired shares at τ), in shares; skip if under 10 shares.
* **Fill.** Filled at $P^{\text{cross}}$ if the cross price is strictly better
  than our limit (for a buy: below it). Equal to the limit: not filled
  (pessimistic, base case); report the optimistic version beside it.
  Otherwise not filled.
* **Exit.** MOO at the next opening-cross price. If there is no opening cross,
  the first quote after 09:31 on the wrong side for us (sell at the bid).
* **Costs.** README table: commission with the $0.35 minimum on each leg,
  clearing, closing-cross and opening-cross fees, SEC fee on sales.
* **Hedge.** Each evening the book's net dollar exposure is hedged with SPY
  from the 16:00 bar to the 09:30 bar, charging one cent of spread and
  commission per round trip. Report unhedged and hedged.
* **Variants (14, development only):** rule ∈ {against the imbalance with
  $|x| \ge$ 0, 0.3 or 0.6; "blind": a buy LOC every day regardless of the
  imbalance} x κ ∈ {0, 1} x τ ∈ {15:54:30, 15:57:30} (the blind rule only at
  15:54:30). Each reported long-only (buys only; primary, no borrowing) and
  long-short.
* **Placebos:** the frozen rule with the side flipped; and "buy at the 16:00
  mid" (hypothetical), to separate the auction-price effect from a plain
  overnight drift. Also report the unconditional close-to-open return of the
  universe.

Per variant: fills per day; net bp per trade (mean, day-clustered t); the
split into deviation captured ($-s\,d$ in our favour), overnight move after
the deviation, fees; hedged daily book P&L in bp of gross and in dollars
(mean, t, share of positive days, worst day); results by dollar-volume
tercile, by imbalance decile and by day type (ordinary, month-end, third
Friday); dollars per day at the 1%-of-paired cap; results at a $1,000 and
$2,000 position (commission minimum biting).

**Gate to the test window.** Best long-only variant on development data has
net mean per trade > 0 and hedged daily mean > 0. Otherwise **STOP**.

**Freeze** the best long-only variant by day-clustered t of the hedged daily
book (ties: larger τ margin, i.e. 15:54:30). Commit `PREREG.md` (universe
list, variant, 14 variants examined, pass rule) before requesting test data.

## 6. Test window: pass rule (all required)

1. Net per-trade mean > 0, day-clustered t ≥ 3, pessimistic fills, base costs.
2. Hedged daily book mean > 0 with t ≥ 2.5, and at least 55% of days positive.
3. Still > 0 with auction fees doubled and with the commission minimum on a
   $2,000 position.
4. Gross gain per trade at least 3x the all-in round-trip cost.
5. The flipped-side placebo is not also positive (else it is overnight drift,
   not auction liquidity).

**Stop conditions.** Fail 1 or 2: closed in this form. Pass, but dollars per
day at the 1%-of-paired cap are under $20 for the whole universe: real but too
small; report and stop.

## 7. How this would run through IBKR

* Orders: LOC for entry, MOO for exit. Both are standard and in the API. Two
  orders per position per day; no cancels, no repricing, so pacing limits and
  the order-efficiency ratio are irrelevant. Latency is irrelevant.
* **To verify and state in the report** (web lookup): IBKR's own cutoff for
  Nasdaq LOC orders (Nasdaq itself takes LOC until 15:58, not cancellable);
  whether IBKR offers Nasdaq imbalance-only (IO) orders, which are re-priced
  to the 16:00 bid/ask and would suit this better; the current Nasdaq cross
  fees as IBKR passes them on.
* Live data: the imbalance feed. IBKR delivers auction imbalance ticks for
  subscribed exchanges (Nasdaq TotalView, $16.50 a month non-professional,
  per the context file); confirm that the API exposes them. The alternative
  is Databento's live `imbalance` schema. One read per name at τ: 170 lines
  would need one Quote Booster pack ($30 a month) or a rotating subscription.
* Capital: positions x $5,000. Report positions per day; at 40 a day that is
  $200k gross overnight, so also report the result with the 10 best-ranked
  names per day ($50k) and at $2,000 a position.
* Overnight holds: no day trades. Long-only primary: no borrowing.

## 8. What I want back

`report/REPORT.md` with figures C1 and C2 above plus `C3_variants.png` (14
variants, long-only and long-short, net bp per trade with error bars),
`C3_components.png`, `C3_by_stratum.png`, `C4_test_equity.png` (cumulative
hedged book, test window), `C4_placebo.png`. `report/summary.json`: universe
counts; cost quotes and spend; C1 deviations by stratum and both b's; C2
decile table; C3 table (all variants); gate; frozen variant; test pass items
1 to 5; capacity in dollars per day; the three IBKR facts from section 7.

What I am looking for, in order: (1) whether the 2010 to 2018 reversal is
still there in 2026 (C1's b, and the deviation size against the paper's);
(2) how much of the deviation our order actually captures once it has to be
placed minutes before the cross (C3 "deviation captured" against C1's mean
|d|); (3) whether the flipped placebo is flat; (4) whether the blind rule does
as well as the imbalance rule (if so, no data feed is needed); (5) capacity.
