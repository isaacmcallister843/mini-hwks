# Design log (the research tree)

Kept by the master design thread. Purpose: a restarted session can pick up
here without the chat. Update it at the end of every design round. Standing
constraints are in `docs/PROJECT_CONTEXT.md` (read-only); this file holds only
the state of the search.

## How the loop works

Fable (design) → Opus (implement, on Isaac's laptop) → results back to this
thread. Five implementation rounds from round 2, ending with a final design
round that writes the closing report. Each design round: drop what died,
propose (1) an improvement on the best surviving path, (2) one experiment of
the designer's choice, (3) a dark horse taken from papers in a neighbouring
field. Specs must tell the implementer exactly what to build, what to return,
and what the designer is looking for. Every surviving strategy has to be
runnable through a retail API (IBKR Canada, US products).

Budget: $35 of Databento for rounds 2 to 6 (about $7 a round). Spent before
round 2: about $9.67. Round 2 cap: $6.50.

## The tree after round 1

```
passive quoting, retail latency
├─ D1  inside quote + Hawkes toxicity filter, 8 Nasdaq mid-caps ........ DEAD (−1.1 c/share)
├─ E1  any depth, model-gated, same names ............................... DEAD (0 of 60 rules)
└─ E2  thin wide-spread names ("pond") .................................. ALIVE, wounded
       +7.2 c mid markout out of sample; fails crossing exit, fails
       flatten-at-close inventory, fails one rival ahead
       ├─ R2-A  does the spread pay for holding? long-only inventory,
       │        auction/overnight exits, rival hazard, 3 later windows ... ROUND 2
       └─ R2-B  thin class of twin share classes, priced off and hedged
                with the liquid class .................................... ROUND 2
index timing
└─ E3  SPY last-half-hour momentum + Hawkes branching gate .............. DEAD (net −0.67 bp, gate t −1.6)
batch auctions (no speed race)
└─ R2-C closing-auction liquidity, overnight, exit at the open .......... ROUND 2 (dark horse)
```

## Dead, and why (do not revisit without new evidence)

| Line | Why it is dead |
|---|---|
| Passive quoting in liquid mid-caps at any depth (D1, E1) | The touch is competitive; we lose about a tick standing in front of it and are last in queue at it. No feature set finds good fills. |
| Hawkes state as a predictor of direction or fill toxicity (D1, E1, E3) | Three nulls. It never beat time-since-last-trade, counts or volatility. Hawkes stays only where its natural object is the target: flow persistence (R2-A H3) and lead-lag (R2-B M4), always against a simple baseline. |
| SPY end-of-day momentum, any gate (E3) | Base effect faded after 2023; gate has the wrong sign. |
| Mid-price markouts as a score in wide-spread names | E2: +7 c at the mid became −28 c at a real exit. Score with explicit exits only. |

## Considered for round 2 and not chosen

| Idea | Why not now |
|---|---|
| IEX D-Limit orders (the exchange's own speed protection for resting quotes) | Good fit to D1's "loss within 0.1 s" finding, but I found no evidence IBKR offers the order type (it lists IEX D-Peg only). Needs direct access: fails the executable test. |
| E3 conditioned on a volatility or option-gamma regime | The by-year pattern (momentum in 2020 and 2022, reversal since 2024) suggests it, but that is fitting a story to eight yearly numbers on a dead line. |
| Closed-end fund discounts (price against net asset value) | Fits the "patient small capital" profile, but needs daily NAV data from outside Databento. Revisit if R2-B's anchoring idea works: same mechanics, noisier anchor. |
| Buy the close, sell the open on SPY (overnight drift) | That is equity risk premium, not an edge. R2-C reports it as a baseline. |
| Crypto market making | Maker fees on venues open to Canadians are larger than the spreads. |
| Options strategies on volatility forecasts | Options data cost and spreads. |

## Round 2 in one paragraph each

* **Task 0.** Profile and speed up Hawkes fitting (vectorised or Numba
  recursions, L-BFGS on the concave fixed-decay likelihood, warm starts, disk
  cache), then freeze `src/minihawks` (tag `engine-freeze-r2`).
* **R2-A (improvement).** E2's inventory was pinned at its cap, and its
  markout was never followed past five minutes. Test whether the spread
  exceeds the drift over the time it takes to exit without paying the spread:
  long-horizon markouts, exit-time and rival statistics from data on disk,
  then a long-only inventory simulator with auction or overnight exits and an
  empirical "rival pennies us" hazard, frozen and run on 39 names in three
  later windows.
* **R2-B (my choice).** Same pond logic, but where fair value is observable
  and the exit is a hedge: the thin class of dual-class companies.
* **R2-C (dark horse).** Closing-auction deviations of about 8 bp that reverse
  overnight (Bogousslavsky and Muravyev). Buy against sell imbalances with a
  limit-on-close order, sell market-on-open.

## Open questions I want round 2 to answer

1. Does E2's markout survive to the close and the next close? (R2-A 0a)
2. How did real participants who pennied these names fare, and how fast are
   they pennied in turn? (R2-A 0c)
3. Are there clean twin pairs that are thin enough, and do machines already
   centre the thin quotes on fair value? (R2-B Stage 0, M2, M4)
4. Is the closing-auction reversal still present in 2026, and how much of it
   can an order placed minutes early capture? (R2-C C1, C3)
5. Does Hawkes beat a count at forecasting flow persistence? (R2-A H3)

## Notes for the next design round

* If R2-A's Stage 1 gate fails, the Nasdaq inside-quote pond is closed; do not
  design another variant of it.
* If R2-B passes its measurements but there are too few pairs, the natural
  extension is other instruments with an observable anchor (closed-end funds,
  preferreds against a rate proxy, thin ETFs against a liquid twin).
* If R2-C's C1 holds but C3 fails on fills, look at imbalance-only orders and
  at the opening auction as the entry instead.
* Facts worth keeping: the FINRA pattern-day-trader rule was replaced on
  4 June 2026 (see the context file for the IBKR caveat); IBKR tick-by-tick
  data is limited to 5 instruments; thin names are often not borrowable, so
  long-only variants are primary.

## Log

* 2026-12-13: round 2 designed. Specs in `experiments/round2/specs/`, branch
  `claude/project-thread-h67dno`.
