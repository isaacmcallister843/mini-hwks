# Round 1: three directions to profitability, tested

**Bottom line. Nothing survived as a tradeable strategy.** One result is real and worth building on: in very thin, wide-spread names, a passive quote that is alone inside the spread earns a positive markout out of sample (E2, +7.2 ¢/share, t 5.4, pre-registered). As tested, though, that money can't be collected: exiting at the bid/ask or holding inventory to the close turns it negative. The other two directions are closed. E1: no quote depth or model gate works in liquid mid-caps. E3: SPY last-half-hour momentum has faded, and Hawkes reflexivity doesn't revive it. Round spend: **$8.22** (caps $10.90). With the first study, about **$9.7 of the $30** total budget is used.

| | E1 quote depth | E2 thin-name pond | E3 SPY momentum + Hawkes gate |
|---|---|---|---|
| Question | Is any quote depth or model-gated rule profitable in the 8 first-study mid-caps? | Are there names where a passive quote is rarely picked off? | Does Hawkes reflexivity sharpen end-of-day momentum? |
| Headline | best all-fills −0.48 ¢ (optimistic queue); 0 of 60 gated rules pass | +7.18 ¢ mid markout (t 5.4), 8/8 names; **−27.7 ¢** if exited by crossing; **−$50/name-day** with inventory | base effect net −0.67 bp/day; gate t = **−1.57** |
| Stop rule | 1 triggered | test passed, then failed the stress tests | 2 triggered |
| Spend / cap | $0.24 / $1.30 | $3.16 / $4.70 | $4.82 / $4.90 |
| Status | **closed** | **open, reframed** (see below) | **closed** |

Reports, with figures and finance terms defined: [E1](e1_quote_depth/report/REPORT.md) · [E2](e2_pond/report/REPORT.md) · [E3](e3_intraday_momentum/report/REPORT.md). Machine-readable numbers: [`round1_results.json`](round1_results.json).

---

## Ranked by what survived

1. **E2: positive markout in thin names (survives in part).** It survived a cheap screen of 885 names, a pre-registered confirmation on disjoint days, a check against the national best prices (+5.7 ¢ vs national mid), and 2 s of latency (+6.4 ¢). It does not survive (a) a crossing exit (−28 ¢), (b) all-day inventory with a flat close (mean −$50, median −$9 per name-day, worst −$1,780), or (c) one rival quoting ahead of us (−1.1 ¢, 3 fills a day). The open question for round 2 is a two-sided, inventory-skewed strategy that exits passively. Also needed: other months, a measure of queue competition, and real fees.
   ![E2 stress](e2_pond/report/figs/C4_stress.png)
2. **E1: one small, robust regularity.** Fills after recent trading lose 0.3 ¢ less than fills into a quiet book (t 2.8; 3.2 at 2 s lag). The quieter the book, the worse the fill. This corrects the first report's "reversed sign". It is too small to matter against a 1.5 ¢ loss.
   ![E1 depth ladder](e1_quote_depth/report/figs/L1_depth_ladder.png)
3. **E3: nothing.** Momentum was positive in stress years (2020 +5.3 bp, 2022 +3.1 bp) and is negative since 2024. The branching ratio of the 15:00–15:30 trades carries no momentum signal, and its sign is the opposite of the hypothesis.
   ![E3 cumulative](e3_intraday_momentum/report/figs/A1_cumulative.png)

## Engine lessons (useful for any next design)

* **Seasonal baseline**: fewer spurious near-critical fits (days with n > 1: 12 → 5), but no gain in next-day likelihood. Keep it as an option.
* **Online forgetting-factor EM**: tracks stationary data, but lags a regime switch by over an hour. Refitting on a discounted window overshoots (apparent criticality). A state-space or particle filter is the untried fix.
* **Hawkes "surprise" features**: no gain over raw excitation counts in either E1's markout model or E3's gate. Across two studies, Hawkes state has not beaten simple activity measures (time since last trade, event counts, volatility).
* **Mid markouts mislead in wide-spread names.** Any future passive-quoting test should score P&L with an explicit exit, as E2's `stress.py` does.

## Notes for the next design round

* All three US-equity directions used one month (March 2025) of order-book data, except E3, which used 2019–2026 bars and trades. Broader time coverage is cheap for trades and bars, and costly for full MBO.
* E2's later-month checks cost about $3 per month for a screen plus confirmation.
* Costs used everywhere: commission 0.35 ¢ + clearing 0.02 ¢ − rebate 0.20 ¢ per share (IBKR tiered ≤ 300k shares/month). The real pass-through rebate and inverted-venue fees are unconfirmed. MES round trip: 2 ticks ≈ 1.17 bp.
* Branch `claude/project-thread-p54tc1`. Data and per-run `results/` are local only (gitignored). Spend log: `data/spend_ledger.csv`.
