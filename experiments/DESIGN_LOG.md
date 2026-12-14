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

Budget: $35 of Databento for rounds 2 to 6. Spent before round 2: about $9.67.
Round 2: $3.68. Total so far: about $13.35. The coordinator's guide for rounds
3 to 6 is about $6 a round. Round 3 cap: $5.50.

## The tree after round 2

```
continuous market (the fastest quote wins)
├─ D1  inside quote + Hawkes toxicity filter, 8 Nasdaq mid-caps ........ DEAD (−1.1 c/share)
├─ E1  any depth, model-gated, same names ............................... DEAD (0 of 60 rules)
├─ E2  thin wide-spread names ("pond"), mid markout +7.2 c .............. DEAD
│      └─ R2-A  long-only inventory, auction/overnight exits ............ DEAD (best of 96 runs −$2.3
│               a name-day; spread +$44.6, inventory moves −$54.8;
│               the markout is gone by the next close)
└─ R2-B  thin class of twin share classes, hedged with the liquid one ... DEAD (0 of 35 pairs)
index timing
└─ E3  SPY last-half-hour momentum + Hawkes branching gate .............. DEAD (net −0.67 bp, gate t −1.6)
auctions (one price, no speed race)
├─ R2-C closing-auction liquidity on ordinary nights, exit at the open .. DEAD in this form
│       (reversal real, b ≈ −1 to −1.5, but 5 bp against 4 bp of costs;
│       failed the pre-registered test: hedged −1.8 bp a day)
├─ R3-A close → open on predictable nights: forced selling into the
│       close (incl. leveraged single-stock ETFs), overnight "tug of war" . ROUND 3 (improvement)
└─ R3-B open → close or +1/3/5 days after an overnight gap down ......... ROUND 3 (my choice)
slow public signals (days to weeks, a handful of trades)
└─ R3-C clusters of insider purchases (SEC Form 4), hold 1 to 12 weeks .. ROUND 3 (dark horse)
```

## Dead, and why (do not revisit without new evidence)

| Line | Why it is dead |
|---|---|
| Passive quoting in liquid mid-caps at any depth (D1, E1) | The touch is competitive; we lose about a tick standing in front of it and are last in queue at it. No feature set finds good fills. |
| Passive quoting in thin wide-spread names, any inventory or exit rule (E2, R2-A) | The +7 c markout is a two-minute effect. Held to the close it is noise; real participants who did the same lost 9.5 c by the close; half of fills are not offset by the close; the spread earned is less than the price moves on the shares held. |
| Quoting the thin class of dual-class companies (R2-B) | The "liquid" class is rarely liquid, and where one class is truly thin it barely trades. No candidates. |
| Hawkes state as a predictor of direction, fill toxicity or flow (D1, E1, E3, R2-A) | Four nulls. It never beat time-since-last-trade, counts or volatility. The engine is fast and frozen (`engine-freeze-r2`); use it only where a point process is the natural object, and always against a simple baseline. Nothing in round 3 uses it. |
| SPY end-of-day momentum, any gate (E3) | Base effect faded after 2023; gate has the wrong sign. |
| Closing-auction liquidity on ordinary nights, LOC placed minutes early (R2-C) | The deviation is 5 bp and an early order catches a third of it. Imbalance-only orders, which would catch more, are not offered by IBKR. |
| Mid-price markouts as a score; long-only overnight numbers without a hedge | E2: +7 c at the mid was −28 c at a real exit. R2-C: +15 bp a trade was overnight market drift. Score with explicit exits and as excess over the market. |

## Considered for round 3 and not chosen

| Idea | Why not now |
|---|---|
| Treasury auction cycle in bond ETFs (Lou, Yan and Zhang 2013: prices dip before auctions and recover, 9 to 24 bp over five days either side) | Fleming, Liu and Nguyen (NY Fed staff report 1188, 2026) extend it to 2024 with intraday data: the dip-and-recovery is about 17 bp for the 30-year bond over six hours, strongest 2007 to 2014 and weaker since, and the multi-day effect "does not persist at the same magnitude". The long-only half in TLT would be 5 to 8 bp against 3.4 bp of costs and 50 bp of noise. Fails the cost test before any data is bought. |
| Pre-FOMC drift on SPY (Lucca and Moench 2015) | Kurov, Wolfe and Gilbert (2021) find it gone after 2015, with or without a press conference. Free to test on the SPY bars on disk, but about 60 events cannot settle it either way. |
| End-of-day reversal in single stocks (Baltussen, Da and Soebhag 2025: the day's losers bounce in the last half hour) | Entry at 15:30 has to cross a spread and it is a day trade. If R3-A finds forced selling into the close, look at this next; it needs one more quote (15:30) in the panel. |
| Midpoint orders in IBKR's own dark pool against retail flow | The only place we might meet uninformed flow without speed, but there is no historical data for it and paper trading does not simulate it. Only a live test could tell; park until something else justifies opening the account. |
| Closing auction on index-rebalance days only | A handful of days a year; no test with power. R3-A's "forced seller" family covers the same mechanism with daily observations. |
| IEX D-Limit orders | IBKR does not appear to offer the order type. |
| Closed-end fund discounts | Needs daily NAV data from outside Databento. Now that R3-C uses free SEC data, a free NAV source would reopen this. |
| Crypto market making; options strategies | Fees above spreads; no options under Isaac's preference. |

## Round 3 in one paragraph each

* **Task 0.** One panel: official opening and closing auction prices, the
  quote at 09:27 and at 15:50, and pre-market volume, for the 400 most traded
  Nasdaq-listed stocks (universe fixed with March 2025 data), March 2025 to
  November 2026, split into a development half and a test half. First find the
  cheapest source that reproduces R2-C's cross prints.
* **R3-A (improvement on R2-C).** Same trade as R2-C (in at the close, out at
  the open), chosen nights: after a hard fall into the close, especially in
  stocks with leveraged single-stock ETFs that must sell at the close
  (Barbon, Beckmeyer, Buraschi and Moerke), and in stocks whose gains keep
  arriving overnight (Lou, Polk and Skouras). 14 rules.
* **R3-B (my choice).** The other auction. Buy at the open what gapped down
  overnight relative to the market, split by pre-market volume into quiet and
  loud gaps; sell at that close or 1, 3, 5 days later (Della Corte, Kosowski
  and Wang; Bahcivan, Dam and Gonenc). 24 rules.
* **R3-C (dark horse).** Clusters of insider purchases from SEC Form 4,
  entered a day after the filing at the real ask, held 5, 20 or 60 days, exit
  at the real bid; 2019 to 2023 development, 2024 to 2026 test (Cohen, Malloy
  and Pomorski; Alldredge and Blank). 24 rules. The first design that fits a
  cash account without caveats.

## Open questions I want round 3 to answer

1. Is there a one-row-a-day source of true auction prices? (Task 0 P0; it
   decides how long a panel later rounds can afford.)
2. Does a stock that fell hard by 15:50 come back overnight, and more so
   where leveraged ETFs must sell? (R3-A A1)
3. Is the overnight "tug of war" still about 10 bp a night, and does its long
   side clear 12 bp gross? (R3-A A1, A2)
4. With real auction prices, do overnight gaps revert or continue, and does
   pre-market volume tell the two apart? (R3-B B1)
5. Does the reversal, if any, keep building over five days? (R3-B)
6. Is the insider-cluster effect still there after the filing date and after
   real spreads? (R3-C C1, C2)

## Notes for the next design round

* If R3-A and R3-B both fail on size (effects of a few bp), the auction path
  is closed for stocks at this account size; do not design a fourth variant.
* If R3-B shows quiet gaps reverting over several days, the natural extension
  is the multi-day "liquidity provision" version with a proper news filter
  (earnings dates from a free calendar) and a longer panel.
* If R3-C passes its gate, the family to explore is other free public
  filings with a slow clock (large-holder 13D filings, buyback announcements)
  and closed-end fund discounts.
* If nothing survives round 3, round 4 should put one slot on a live,
  small-size paper test of mechanics (IB Gateway on the ARM laptop, order
  types, data lines), because several "unconfirmed" items in the context file
  now decide feasibility more than any backtest.
* Facts worth keeping: Nasdaq takes LOC orders until 15:58 and MOO orders
  until 09:28 (IBKR's pages agree; one says LOO until 09:29:30); Databento's
  daily bars on the Nasdaq feed are not official opens or closes; `imbalance`
  costs about $0.00065 a symbol-day whatever the window; ten seconds of
  `trades` after the open is too expensive for a wide panel; the FINRA
  pattern-day-trader rule was replaced on 4 June 2026 (see the context file
  for the IBKR caveat); IBKR streaming data is limited to 100 lines.

## Log

* 2026-12-13: round 2 designed. Specs in `experiments/round2/specs/`, branch
  `claude/project-thread-h67dno`.
* 2026-12-13: round 2 run on branch `claude/project-thread-xacrsa` (commit
  `e5aa1ae`): all three closed; engine frozen. `experiments/ROUND2_REPORT.md`.
* 2026-12-13: round 3 designed. Specs in `experiments/round3/specs/`, branch
  `claude/project-thread-f2dn4j`.
