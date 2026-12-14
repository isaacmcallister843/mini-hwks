# R2-C: supply liquidity in the closing auction, hold overnight, sell at the open

**Bottom line: FAIL on the test window; closed in this form.** The closing-auction reversal from the
literature is still there in 2026 as a regression coefficient: when the closing price sits below the
16:00 mid, it tends to come back overnight (slope b about −1, i.e. roughly full reversal). But the
deviations are small (mean |d| 5.5 bp in our names), and an order that has to be placed at 15:54:30
captures only 1 to 2 bp of them. That is less than half the ~4 bp round-trip cost. The development
"profit" (+15 bp a trade) was the market's overnight drift, which a hedge removes. On the pre-registered
test window the frozen rule made +5.1 bp a trade unhedged (t 0.74) and **−1.8 bp a day hedged** (t −0.21,
35% of days positive). Items 1 to 4 of the pass rule fail; only the placebo check (5) passes.

Spend: **$3.63** (development $1.91, test $1.72, pilot $0.003) against a $2.50 cap; Isaac approved the
overrun.

## Terms

* **Closing cross / closing auction.** At 16:00 ET Nasdaq matches all on-close orders at one price, the
  official close. **Opening cross**: the same at 09:30.
* **LOC (limit-on-close)**: an order that only executes in the closing cross, at the cross price, and only
  if the cross price is at least as good as its limit. **MOO (market-on-open)**: sells at the opening cross.
* **Imbalance feed.** From 15:50 Nasdaq publishes, about every second, how many on-close shares are
  matched (**paired**), how many are left over on one side (**imbalance**), and which side. Here
  $x = s\,I/(I+P)$: $s = +1$ for a buy imbalance, $-1$ for sell; $I$ = imbalance, $P$ = paired.
* **d** = log(closing-cross price / 16:00 mid), in bp. The mid is the average of the Nasdaq bid and ask.
  $d<0$: the auction printed below the screen price.
* **bp** = basis point = 0.01%.
* **Hedged book**: each evening the net dollar position is offset with SPY (the S&P 500 ETF) from 16:00 to
  09:30, so that market-wide overnight moves cancel.
* **Day-clustered t**: t-statistic that treats each day as one observation, because all names move
  together overnight.

## Data and universe

80 Nasdaq-listed names (27 low, 27 mid, 26 high dollar-volume tercile; price at least $20; median spread
8 to 60 bp; $1M to $50M a day) plus 10 large controls. Development: 20 days from 2026-06-01. Test: 20
days from 2026-09-08. Per name-day from `XNAS.ITCH`: imbalance messages 15:54:00 to 16:00:01, trades
16:00:00 to 16:00:05 and 09:30:00 to 09:30:10, bbo-1m 15:45 to 16:01 and 09:30 to 09:51, daily bars.

**Cross identification rule:** the largest print with side 'N' (no aggressor) in the 5 s after 16:00:00
(10 s after 09:30:00 for the open). Every name-day in both windows has both crosses (3,600 of 3,600).

## C1: is the reversal still there?

| | development (June) | test (Sept) | paper (2010-18) |
|---|---|---|---|
| mean \|d\|, all sampled names | 5.5 bp | 5.5 bp | 8.1 bp |
| mean \|d\|, low / mid / high tercile | 8.0 / 4.5 / 4.0 bp | 8.2 / 4.3 / 4.0 bp | |
| mean \|d\|, 10 large controls | 4.6 bp | 2.2 bp | 2.7 bp (large) |
| b, 09:45 mid (se) | −1.06 (0.68) | −1.55 (0.85) | −0.85 |
| b, next opening cross (se) | −0.21 (0.75) | −1.08 (0.84) | |

Regression: $\log(m_{09:45,t+1}/P^{cross}_t) = a + b\,d_t + e$, pooled over name-days, SE clustered by day.
$b=-1$ means the whole deviation reverses by the next morning. The stop rule (b above −0.3 on both
versions) is not triggered. The slopes are noisy (20 days, overnight moves of ±100 bp dwarf a 5 bp
deviation), but they point to a real reversal. About a third of crosses print inside the 16:00 quote,
half at the bid or ask, the rest outside.

![d histogram](figs/C1_deviation_hist.png)
![reversal](figs/C1_reversal_scatter.png)

Test-window versions: `figs/C1_deviation_hist_test.png`, `figs/C1_reversal_scatter_test.png`.

## C2: what is known at decision time?

The imbalance at 15:54:30 does predict the direction of d: deciles of x run from d = −4.8 bp (strong
sell imbalance) to +5.3 bp (strong buy). At 15:57:30 the spread is wider, −6.7 to +7.7 bp. The side
matches the sign of d 71% of the time at 15:54:30 and 84% at 15:57:30. But the overnight return
(close cross to open cross) shows no pattern across deciles: it is +8 to +38 bp everywhere, which is
the market drift in June.

![C2](figs/C2_dev_by_imbalance.png)

## C3: the tradable rule (development)

26 rows: 14 rules × long-only/long-short (blind only long-only). The LOC limit is the Nasdaq mid at τ
(κ = 0) or one half-spread better (κ = 1). Fill only if the cross is strictly better than the limit.

![variants](figs/C3_variants.png)

Every long-only rule shows +10 to +17 bp a trade, every long-short rule about 0. That pattern is the
signature of market drift, not of the auction. The decomposition of the frozen rule (blind, κ = 0,
15:54:30) makes it explicit:

![components](figs/C3_components.png)

| per trade (bp) | deviation captured | overnight move after | fees | net |
|---|---|---|---|---|
| development | +0.6 | +18.0 | −3.5 | +15.1 |
| test | +1.6 | +7.5 | −3.9 | +5.1 |

"Deviation captured" = how much below the 16:00 mid we bought ($-s\,d$ in our favour). The best
imbalance-conditioned rules captured 3 to 4 bp, still below the cost.

The gate (best long-only variant: net per trade > 0 and hedged daily > 0) passed on its letter: +15.1 bp
and +4.0 bp a day hedged (t 0.26). I froze the blind rule by the spec's criterion (highest hedged t), and
`PREREG.md` (commit e3fefd0) records, before the test data was bought, that the gain looked like drift.

![by stratum](figs/C3_by_stratum.png)

## Test window (pre-registered)

![equity](figs/C4_test_equity.png)
![placebos](figs/C4_placebo.png)

| Pass item | Needed | Result | |
|---|---|---|---|
| 1. net per trade, day-clustered t | > 0, t ≥ 3 | +5.1 bp, t 0.74 | **fail** |
| 2. hedged daily book | > 0, t ≥ 2.5, ≥ 55% days up | −1.8 bp, t −0.21, 35% | **fail** |
| 3. fees doubled / $2,000 positions | > 0 both | +4.5 bp / −2.0 bp | **fail** |
| 4. gross ≥ 3x round-trip cost | ≥ 3 × 3.9 = 11.8 bp | 9.0 bp | **fail** |
| 5. flipped placebo (sell LOC) not positive | ≤ 0 | −26.0 bp | pass |

Other numbers: 40.5 fills a day, $190k gross overnight; at 1% of paired shares the book would be about
$2.5M gross and make $3,760 a day unhedged, but the hedged mean is negative. 10 best names a day: +11.1 bp
unhedged, −0.2 bp hedged. "Buy at the 16:00 mid" placebo: +6.6 bp gross (+2.7 net of the same fees);
universe close-to-open: +13.4 bp. By tercile (net): low −0.7, mid +5.6, high +10.4 bp; the low tercile has
the biggest deviation captured (+2.9 bp) but the smallest drift.

## How this would run through IBKR (web check, December 2026)

* **LOC cutoff.** Nasdaq's quick guide and IBKR's campus lesson both give 15:58 ET as the last LOC entry
  for Nasdaq-listed stocks (not cancellable once entered). One older Nasdaq enhancement note says 15:55.
  Our τ = 15:54:30 is before either. I found no separate, earlier IBKR cutoff.
* **Imbalance-only (IO) orders.** Nasdaq offers them (closing cross only, must offset the imbalance,
  repriced to the 16:00 bid/ask). I found no IBKR documentation that exposes them; one forum report says
  IBKR rejected an IO-flagged LOC. Treat as unavailable.
* **Cross fees.** I could not confirm the 2026 per-share closing and opening cross fees from the Nasdaq
  price list snippets. I used the README's 0.16 c and 0.15 c; the fees-doubled check (item 3) covers a
  higher figure, and net stays near +4.5 bp unhedged there.
* Orders per position: 2 (LOC, MOO), no cancels. Data: imbalance feed (TotalView) for about 80 names.
  Capital: $5k × 40 names ≈ $200k overnight.

Sources: [IBKR LOC lesson](https://www.interactivebrokers.com/campus/trading-lessons/ibkr-desktop-limit-on-close/),
[Nasdaq open/close quick guide](https://www.nasdaqtrader.com/content/technicalsupport/specifications/TradingProducts/openclosequickguide.pdf),
[Nasdaq closing cross FAQ](https://www.nasdaqtrader.com/content/productsservices/Trading/ClosingCrossfaq.pdf),
[Nasdaq cross fact sheet](https://www.nasdaqtrader.com/content/ProductsServices/Trading/Crosses/ccfactsheet.pdf),
[EliteTrader IO thread](https://www.elitetrader.com/et/threads/executing-closing-offset-orders-on-nyse-listed-stocks.391104/latest),
[Nasdaq price list](https://www.nasdaqtrader.com/Trader.aspx?id=PriceListTrading2).

## Deviations from the spec

* **Size.** Floor sizing (80 + 10 names, 20 days) per window instead of 150 + 20 names and 30 days; the
  floor still quoted $1.87, above the spec's $1.25. Isaac approved it. The test window was cut to 20 days
  to match (recorded in PREREG).
* **Narrower request windows.** Only the slices the analysis uses (imbalance from 15:54:00, trades 5 s and
  10 s after the crosses, bbo-1m to 16:01 and 09:51) to keep the cost down; `FULL_WINDOWS` in
  `get_data.py` restores the spec's windows.
* **Trading universe** = the 80 sampled names; the 10 controls are used for C1 only.
* **Flipped placebo for a blind rule** = a blind sell LOC every day (the rule has no side to flip).
* Exit fallback when there is no opening cross: the 09:32 bbo-1m bid. Never needed.

## The three statements

1. **Stop hit:** test pass items 1 and 2: net per trade +5.1 bp with t 0.74 (needed t ≥ 3), hedged daily
   −1.8 bp (needed > 0, t ≥ 2.5).
2. **Most surprising:** the reversal is alive (b ≈ −1 to −1.5, steeper than the paper's −0.85), yet it is
   worth almost nothing to an order placed five minutes early, because the deviation is only 5 bp and
   we catch a third of it. The imbalance predicts d well (84% sign agreement at 15:57:30); what we
   cannot do is get filled at the deviated price *and* keep it net of costs.
3. **Next, if it were my money:** only a version that sees more of the deviation: the low tercile with
   τ at 15:57:30 (largest |d|, best sign agreement) with an IO-style order repriced at 16:00, if a broker
   offers it. Even then the arithmetic is tight: 8 bp mean |d| in the low tercile vs ~4 bp cost.

## The five context tests

| Test | Result | Evidence |
|---|---|---|
| Latency: survives 0.5 s and 2 s delay | pass (n/a) | one order at 15:54:30, one MOO; latency irrelevant |
| Cost: gross ≥ 3x round-trip cost | **fail** | test gross 9.0 bp vs cost 3.9 bp (2.3x); hedged gross about 2 bp |
| Exit: explicit exit | pass | MOO at the opening-cross price, fees charged |
| Robustness: separate months | **fail** | June +15.1 bp, Sept +5.1 bp unhedged; hedged +4.0 / −1.8 bp a day |
| IBKR executable | pass | LOC + MOO, 2 orders per position, imbalance via TotalView; IO orders unavailable |
