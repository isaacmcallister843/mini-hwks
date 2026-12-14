# Design log (the research tree)

Kept by the master design thread. Purpose: a restarted session can pick up
here without the chat. Update it at the end of every design round. Standing
constraints are in `docs/PROJECT_CONTEXT.md` (read-only); this file holds only
the state of the search.

## How the loop works

Fable (design) → Opus (implement, on Isaac's laptop) → results back to this
thread. Five implementation rounds from round 2 (rounds 2 to 6), ending with
a final design round that writes the closing report. Each design round: drop
what died, propose (1) an improvement on the best surviving path, (2) one
experiment of the designer's choice, (3) a dark horse taken from research
papers. Specs must tell the implementer exactly what to build, what to return,
and what the designer is looking for. Every surviving strategy has to be
runnable through a retail API (IBKR Canada, US products), with no leverage, no
options and a few thousand USD.

Budget: $35 of Databento for rounds 2 to 6. Ledger total after round 3:
**$13.20** (`data/spend_ledger.csv`; the "$13.35 before round 3" in the round 3
files was wrong). Left: $21.80, about $7 a round for rounds 4, 5 and 6. Round
4 cap: $4.00.

Working rules from Isaac (2026-12-14): everything runs on the laptop in **one**
implementation thread (no parallel threads fighting for cores; be patient);
the first task of a round is a speed-up when the last round was slow; R3-C
stays parked until he sets `SEC_USER_AGENT`.

## The tree after round 3

```
continuous market (the fastest quote wins) ............................ CLOSED
   D1, E1 quoting in liquid mid-caps; E2, R2-A thin "pond" names;
   R2-B twin share classes: all dead
index timing: E3 SPY last-half-hour momentum + Hawkes gate ............ DEAD
auctions (one price, no speed race)
├─ R2-C close → open on ordinary nights ............................... DEAD (5 bp against 4 bp of costs)
├─ R3-B open → close or +1/3/5 days after a gap down .................. DEAD (the paper's 168 bp a day is
│                                                                       7.5 bp with true auction prices; best t 1.24)
└─ R3-A close → open on chosen nights ................................. NEAR MISS (no pass)
   ├─ leveraged-ETF night: fall ≥ 3%, fund volume above the median .... t 1.98; mechanism t ≈ 3 ┐ R4-A: one frozen
   └─ tug of war: 60-night overnight habit, top 2% .................... t 1.90                  ┘ replication each
paid for bearing a risk, with a slow public off switch
└─ R4-B short-volatility ETF held only while the VIX curve slopes up .. ROUND 4 (my choice)
Hawkes at a slow clock (hours to days, auctions for execution)
└─ R4-C price shocks spreading between related stocks ................. ROUND 4 (dark horse; Isaac's request)
slow public filings (days to weeks, a handful of trades)
├─ R3-C clusters of insider purchases (SEC Form 4) .................... PARKED by Isaac (needs SEC_USER_AGENT)
└─ odd-lot tender offers (small holders are not prorated) ............. PARKED with it (needs the same SEC access)
```

## Dead, and why (do not revisit without new evidence)

| Line | Why it is dead |
|---|---|
| Passive quoting anywhere in the continuous market (D1, E1, E2, R2-A, R2-B) | In liquid names the touch is competitive and we are last in the queue. In thin names the +7 c markout is a two-minute effect that costs 28 c to leave and is gone by the close. Twin classes: no candidates. |
| Hawkes state as a predictor of direction, fill toxicity or flow **at sub-minute clocks** (D1, E1, E3, R2-A) | Four nulls; it never beat time-since-last-trade, counts or volatility. The engine is fast and frozen (`engine-freeze-r2`). R4-C is the first test at a clock where speed does not matter; it must still beat a simple baseline. |
| SPY end-of-day momentum, any gate (E3) | Base effect faded after 2023; gate has the wrong sign. |
| Closing-auction liquidity on ordinary nights (R2-C) | The deviation is 5 bp and an early order catches a third of it. |
| Buying overnight gap-downs at the open (R3-B) | With true auction prices the published reversal is 4% of its size and not significant; the 09:27 quote is too poor to pick names (median miss 36 bp). |
| Mid-price markouts as a score; long-only overnight numbers without a benchmark | E2: +7 c at the mid was −28 c at a real exit. R2-C: +15 bp a trade was overnight market drift. Score with explicit exits and as excess over the market. |

## Considered for round 4 and not chosen

| Idea | Why not now |
|---|---|
| New variants of the leveraged-ETF rule (real fund assets in place of the volume proxy; adding index and sector funds such as TQQQ or SOXL to each stock's pressure; a dose-response rule on $y \times F$) | Every one of these is a new choice made after seeing the development data. With a t of 1.98 the only honest next step is the same rule on nights nobody has looked at (R4-A). If it passes, these become round 5 hypotheses to be tested on data after November 2026. |
| The same close → open trade on SPY or QQQ after a sell-off (Boyarchenko, Larsen and Whelan 2023, "The overnight drift") | Free with the SPY bars on disk, but underpowered: a 5 to 10 bp effect against about 90 bp of overnight noise on about 40 nights a year gives t ≈ 1.4 over eight years. Same reason calendar effects (turn of the month, macro announcement days, option-expiry week) are out: eight years cannot confirm or kill them. |
| FINRA daily short-sale volume as a cross-sectional signal | Free and daily, but the published long-short effect is about 1.2% a month; the long-only half over a five-day hold is 5 to 10 bp against 4 bp of costs. Fails the cost test before any data. Also what the file measures is disputed (much of it is market makers filling retail buys). |
| Odd-lot tender offers: when a company buys back shares by tender, holders of fewer than 100 shares are often exempt from proration, so a 99-share position is bought in full at the tender price (Lakonishok and Vermaelen 1990, from memory, not re-read) | The most promising idea found this round for an account of this size: an edge that exists *because* the position is small. But the list of offers and their terms is in SEC filings, and SEC access is parked. First in line with R3-C when Isaac sets `SEC_USER_AGENT`. |
| Paper-trading mechanics test (IB Gateway on the ARM laptop, LOC and MOO orders, data lines) | Still the largest untested risk, but it needs Isaac to open the account and log in; an implementation thread cannot do that. Raised with him in the round 4 summary. |
| Treasury auction cycle, pre-FOMC drift, end-of-day reversal, IBKR dark-pool midpoint orders, IEX D-Limit, closed-end fund discounts, crypto market making, options | Unchanged from the round 3 list (too small since 2014; gone since 2015; day trade across a spread; no data; not offered; needs NAV data; fees; excluded). |

## Round 4 in one paragraph each

* **Task 0.** First the speed-up Isaac asked for: measure where round 3's hour
  went (the 713 small downloads on 4 threads, each quoted twice, were at
  least 20 minutes of it), fix the downloader, and check that nothing changes. Then
  extend the panel to two blocks nobody has looked at: forward (March to
  November 2026) and backward (July 2024 to mid March 2025).
* **R4-A (improvement).** No new rule. The two round 3 near misses, frozen
  exactly, run once on the two fresh blocks with a pre-registration committed
  before any fresh row is read. Pass needs t ≥ 2.5 on fresh nights alone (the
  development t does not count). Fail closes close → open trading in single
  stocks for good.
* **R4-B (my choice).** A different kind of edge: being paid to carry a risk.
  Hold the short-volatility ETF (SVXY, −0.5x VIX futures) only on days after
  the VIX term structure closed upward sloping (VIX below VIX3M), else cash;
  one daily decision from free public numbers, a few dozen trades a year,
  May 2018 to November 2026. Judged on alpha over a beta-matched SPY position,
  drawdown, and a replay of 5 February 2018 (Cheng 2019; Johnson 2017; Simon
  and Campasano 2014).
* **R4-C (dark horse, Isaac's request).** The seismologists' aftershock model
  (ETAS, a Hawkes process) on price shocks in hourly data: does a shock in one
  stock raise the rate of same-direction shocks in related stocks over the
  next hours and days, and does that beat counting shocks or yesterday's peer
  return? Model-free event study first, then the pooled Hawkes fit on the
  frozen engine, then a close-auction trading rule (Aït-Sahalia, Cacho-Diaz
  and Laeven 2015; Lillo and Mantegna 2003; Petersen et al. 2010; Scherbina
  and Schlusche 2020).

## Open questions I want round 4 to answer

1. Do the leveraged-ETF night and the tug of war hold on fresh nights, or was
   1.98 the top of a noisy heap of 14 rules? (R4-A)
2. Does the regression coefficient that carries the mechanism ($c$, more
   reversal where funds are large) replicate out of sample? (R4-A)
3. After 2018, is there still alpha in short volatility once equity beta is
   taken out, and does the term-structure switch keep the drawdown under a
   third? (R4-B)
4. At an hours-to-days clock, how much of a stock's shock rate comes from
   related stocks, with what half-life, and is it signed? (R4-C C0, C1)
5. Does a fitted Hawkes kernel predict next-night or next-day returns better
   than a shock count or the peers' return? (R4-C C2)
6. Where did the wall-clock time go, and how fast can a 400-name block be
   bought now? (Task 0)

## Notes for the next design round

* If R4-A passes for either rule: round 5 is a paper-trading design for it
  (needs Isaac's IBKR login) plus the parked refinements as new hypotheses on
  data after November 2026. If both fail: the auction path is closed for
  stocks at this account size. Do not design another variant.
* If R4-B passes: next are a premium estimate from VIX futures (Cheng's own
  measure) in place of the index ratio, position sizing, and the tax form
  question (commodity-pool ETFs issue a Schedule K-1). If it fails on alpha
  but not on drawdown, say so plainly in the final report: it is then a way to
  hold equity-like risk, not an edge.
* If R4-C finds signed spread between peers: extend the history with the
  backward block's hourly bars and test on the forward block. If it finds
  clustering without sign (the likely outcome): Hawkes at slow clocks predicts
  *when*, not *which way*, and without options that cannot be traded; close
  the Hawkes line in the final report with that sentence.
* If SEC access arrives: R3-C as specified, and odd-lot tenders as the dark
  horse.
* Facts worth keeping: official open = `XNAS.ITCH` `statistics` stat_type 1,
  official close = `EQUS.SUMMARY` `ohlcv-1d` (about $0.03 per month of 400
  names); `EQUS.SUMMARY` history appears to start 2024-07-01 (catalog pages;
  confirm with `metadata.get_dataset_range`); `bbo-1m` snapshots are the
  expensive part of a panel; the 09:27 Nasdaq quote is poor outside the top 50
  names; Databento allows 100 concurrent connections, 100 time-series and 20
  metadata requests a second (rate-limits page); Nasdaq takes LOC until 15:58
  and MOO until 09:28; the development, backward and forward blocks are
  contiguous (2024-07-01 to 2026-11-25); R2-C's files sit inside the forward
  block.

## Log

* 2026-12-13: round 2 designed. Specs in `experiments/round2/specs/`, branch
  `claude/project-thread-h67dno`.
* 2026-12-13: round 2 run on branch `claude/project-thread-xacrsa` (commit
  `e5aa1ae`): all three closed; engine frozen. `experiments/ROUND2_REPORT.md`.
* 2026-12-13: round 3 designed. Specs in `experiments/round3/specs/`, branch
  `claude/project-thread-f2dn4j`.
* 2026-12-13: round 3 run on branch `claude/project-thread-iczhos` (commit
  `1968dff`): nothing passed; R3-A near miss; R3-B dead; R3-C parked; cheap
  auction-price source found. `experiments/ROUND3_REPORT.md`. Spend $1.29.
* 2026-12-13: round 4 designed. Specs in `experiments/round4/specs/`, branch
  `claude/project-thread-pnysk9`.
