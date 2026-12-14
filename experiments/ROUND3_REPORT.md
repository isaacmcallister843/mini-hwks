# Round 3: auctions with bigger moves, and a cheap panel of official prices

**Bottom line. Nothing passed; both auction experiments stopped at their development gates, one of them
narrowly.** R3-A (buy at the close, sell at the next open, on chosen nights) came closest: buying stocks
with leveraged single-stock ETFs after a fall of 3% or more earned +23 bp of net excess a day with
**t = 1.98**, and the "tug of war" rule (stocks that habitually gain overnight) +15 bp with **t = 1.90**,
against a required t of 2. R3-B (buy at the open what gapped down overnight) found that with true
auction prices the published 1.68%-a-day reversal shrinks to **0.075% a day (t 0.65)**; its best rule had
t = 1.24. R3-C (insider purchases) is **parked** on Isaac's instruction, not tested. Task 0 found the
cheap source the design asked for: Nasdaq's own statistics feed gives the official opening price and
Databento's end-of-day summary the official close, both matching hand-identified auction prints on
99.75% to 100% of name-days, at about **$0.03 per month of 400 stocks**. Round spend: **$1.29** (cap $5.50).

| | Task 0: auction panel | R3-A: night shift | R3-B: morning gap | R3-C: insider clusters |
|---|---|---|---|---|
| Question | Is there a cheap daily source of true auction prices? | Is the overnight move predictable after forced selling or for "overnight habit" stocks? | Do overnight gap-downs come back over 0 to 5 days? | Do clusters of insider buys still pay after the filing? |
| Headline | Open: XNAS.ITCH statistics, 99.75% agree; close: EQUS.SUMMARY, 100%; 400 names x 237 days built and checked | LETF reversal coefficient c = −15 (t ≈ −3); best rules t 1.98 (P) and 1.90 (T); gross 18 to 22 bp vs 4 bp cost | Long-short 7.5 bp/day (paper 168); best t 1.24; quiet and loud gaps alike; names open 30 to 60 bp above the 09:27 mid | not run |
| Stop rule | delivered; test half not bought (no experiment needed it) | A2 gate, both families | B2 gate | parked by Isaac |
| Spend / cap | $1.26 / $3.00 | $0.03 / $0.30 | $0 / $0 | $0 / $1.50 |
| Status | **done** | **closed in this form** (near miss) | **closed in this form** | **parked** |

Reports: [Task 0](r3_task0_panel/REPORT.md) · [R3-A](r3a_night_shift/report/REPORT.md) ·
[R3-B](r3b_morning_gap/report/REPORT.md) · [R3-C](r3c_insider_clusters/report/REPORT.md).
Numbers: [`round3_results.json`](round3_results.json).

---

## Ranked by what survived

1. **R3-A, the leveraged-ETF night: a real mechanism just short of the bar.** Funds that promise 2x (or
   −1x) a stock's daily return must trade in the direction of the day's move at the close, by an amount
   anyone can compute. In 2025-26 the data show it: where fund volume is large relative to the stock, the
   close is pushed with the move (slope +4.4, t ≈ 3) and the next night reverses it (slope −15, t ≈ −3).
   The rule built on it (51 LETF stocks, a fall of 3% or more, fund volume above the day's median, about 3
   trades a day) made +17.5 bp gross per trade against 4 bp of costs, positive in 7 of 12 months, t 1.98.
   Restricted to the top 100 names it was t 2.08. The tug-of-war spread is still about 8 bp a night
   (paper: about 10), but its intraday mirror has gone.
   ![R3-A rules](r3a_night_shift/report/figs/A2_rules.png)
2. **R3-B: the opening reversal is mostly an artefact of first-trade prices.** With auction prices it is
   4% of the published number and not significant. Gap-down stocks do drift up relative to the market
   over five days (and gap-up stocks down) in both quiet and loud gaps, which is the right shape, but per
   trade it is driven by a few very volatile 2025 names and t never exceeds 1.24.
   ![R3-B event path](r3b_morning_gap/report/figs/B1_event_path.png)
3. **Task 0: the panel is cheap; the pre-open quote is not good.** Prices cost $0.36 for eleven months of 400
   names; the two one-minute quote snapshots cost twice that. Nasdaq's own pre-market book has a median
   09:27 spread of 211 bp, so half of the 09:27 "mids" are last trades, and the mid misses the open by a
   median 36 bp.
   ![coverage](r3_task0_panel/report/figs/P_coverage.png)

## Gates and the numbers that decided them

| Experiment | Gate | Required | Best achieved |
|---|---|---|---|
| R3-A family P (forced selling) | research-book net excess > 0, t ≥ 2, gross ≥ 2x cost, retail > 0 | t ≥ 2 | t 1.98 (LETF, y ≤ −3%, F > median); other three conditions met |
| R3-A family T (tug of war) | same | t ≥ 2 | t 1.90 (60-night habit, top 2%, t-form); other conditions met |
| R3-B | same | t ≥ 2 | t 1.24 (gap −2% to −4%, all volumes, hold 5 days) |

## Most surprising, per experiment

* Task 0: an almost free source of official opening prices (two messages a name a day) that was not on
  the spec's list.
* R3-A: the leveraged-ETF effect appears clearly in a regression while the trading rule built on it falls
  0.02 short in t.
* R3-B: 96% of the published opening reversal disappears with auction prices; and the stocks we would buy
  have already bounced 30 to 60 bp between 09:27 and the open.

## What I would test next if it were my money

* **R3-A's LETF night on more data**, not a new variant: the same frozen rule on the March to November 2026
  half (the panel's test half, $0.95 to buy (quoted, not bought)) as a straight
  pre-registered test, with real fund assets (shares outstanding from the issuers) in place of the volume
  proxy. This is the only line this round that is close.
* R3-C when Isaac has time for the SEC files: it is the only design so far that fits a cash account without
  caveats, and its budget is unspent.

## Deviations from the specs

* Task 0: added source S4 (`XNAS.ITCH` `statistics`) to P0; chosen for the open. The test half was not
  bought, because both experiments that needed it stopped.
* Task 0: half days come from the exchange calendar (2025-07-03, 2025-11-28, 2025-12-24): SPY's 1-minute
  bars include after-hours prints, so the bar test alone missed them.
* Task 0: the 09:27 / 15:50 quote is the latest `bbo-1m` record at or before that time (a record is only
  emitted for a minute with activity).
* R3-A: the LETF list comes from the Nasdaq Trader symbol directory (live funds only) rather than issuer
  pages; funds that closed before December 2026 are missing. "F above its median" is the day's
  cross-sectional median among LETF names.
* R3-A and R3-B: "research-book net excess" in the gate is the per-day mean (the README's unit of
  evidence), reported beside the per-trade mean. For R3-B's multi-day holds it is the daily return of the
  open book (Newey-West, lag = hold).
* R3-C: parked by Isaac (2026-12-13); no SEC requests were made.
* The round 3 README and design log say about $13.35 was spent before this round; that does not match the ledger: the ledger
  totals $13.20 *including* this round's $1.29. Worth reconciling.

## Spend

| Line | Spend | Cap |
|---|---|---|
| Task 0 (P0 checks and probes $0.07, development half $1.18) | $1.26 | $3.00 |
| R3-A (LETF daily bars) | $0.03 | $0.30 |
| R3-B | $0 | $0 |
| R3-C | $0 | $1.50 |
| **Round 3** | **$1.29** | **$5.50** |

All downloads went through `experiments/common/dbget.py` (free quote first, logged in
`data/spend_ledger.csv`).
