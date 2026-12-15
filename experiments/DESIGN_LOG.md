# Design log (the research tree)

Kept by the master design thread. Purpose: a restarted session can pick up
here without the chat. Update it at the end of every design round. Standing
constraints are in `docs/PROJECT_CONTEXT.md` (read-only); this file holds only
the state of the search.

## How the loop works

Fable (design) → Opus (implement, on Isaac's laptop) → results back to this
thread. Five implementation rounds from round 2 (rounds 2 to 6), ending with
a final design round that writes the closing report. Each design round: drop
what died, propose (1) an improvement on the best surviving path, or the
best-supported next idea when nothing survives, (2) one experiment of the
designer's choice, (3) a dark horse taken from research papers. Specs must
tell the implementer exactly what to build, what to return, and what the
designer is looking for. Every surviving strategy has to be runnable through
a retail API (IBKR Canada, US products), with no leverage, no options and a
few thousand USD.

Budget: $35 of Databento for rounds 2 to 6. Ledger total after round 4:
**$15.65** (`data/spend_ledger.csv`). Left: $19.35 for rounds 5 and 6. Round
5 cap: $3.00, which leaves at least $16 for round 6.

Working rules from Isaac (2026-12-14): everything runs on the laptop in **one**
implementation thread (no parallel threads fighting for cores; be patient);
the first task of a round is a speed-up when the last round was slow (round 4
was not); R3-C stays parked until he sets `SEC_USER_AGENT`.

## The tree after round 4

```
continuous market (the fastest quote wins) ............................ CLOSED
   D1, E1 quoting in liquid mid-caps; E2, R2-A thin "pond" names;
   R2-B twin share classes: all dead
auctions in single stocks (one price, no speed race) .................. CLOSED
   R2-C ordinary nights; R3-B gap-downs; R3-A/R4-A leveraged-ETF nights
   and tug of war (failed a pre-registered replication, t -0.92 and -0.41)
paid for bearing a risk
├─ R4-B short-volatility fund with a VIX-curve switch ................. DEAD (alpha t 0.25, drawdown -38%)
└─ event premia in single stocks (earnings days) ...................... NOT RUN: fails the account test by arithmetic
Hawkes models, any clock .............................................. CLOSED
   five nulls; R4-C: shocks cluster in time, with no direction
index timing
├─ E3 SPY last-half-hour momentum ..................................... DEAD
└─ forced flows at the index level, daily clock ....................... ROUND 5 (the only open class that needs no one's permission)
   ├─ R5-A after a sell-off: the index gives some back ................ best-supported next idea
   ├─ R5-B the last days of the month in Treasuries ................... my choice
   └─ R5-C pension and target-date funds rebalancing .................. dark horse (a 2025 paper)
trades that exist because the position is small
└─ odd-lot tender offers .............................................. PARKED (needs SEC access); first in line for round 6
slow public filings
└─ R3-C clusters of insider purchases (SEC Form 4) .................... PARKED by Isaac (needs SEC_USER_AGENT)
the floor
└─ idle cash in a Treasury-bill ETF ................................... not an edge; the number every sleeve has to beat
```

## Stepping back after 11 dead ideas: which kinds of edge are left

An edge is someone else's loss, so name the someone. Six kinds of
counterparty, and where each stands for this account:

| Kind of edge | Who pays | Status | Reason |
|---|---|---|---|
| I. Faster reaction or better information | slower traders | closed | We are the slower trader (D1, E1). |
| II. Selling immediacy over seconds to one night, single stocks | impatient traders | closed | Faster quoters take the good fills (E2, R2-A); what is left in the auctions is 5 bp against 4 bp of costs (R2-C, R3, R4-A). |
| III. Being paid to hold a risk | hedgers | volatility closed; single-stock event risk fails on arithmetic (below) | SVXY was stock-market risk in a wrapper (R4-B). |
| IV. Flows that large funds must make on a schedule or by a rule, at the index level | pension funds, index funds, forced sellers in a panic | **open: round 5** | Liquid ETFs, one order a day at the close, a century of free daily data, effects of 15 to 25 bp a trade. |
| V. Trades that only fit a small account | companies running tender offers; closed-end fund holders | parked (SEC access); closed-end funds need daily NAV data from an unofficial source | The only kind where being small is the advantage. |
| VI. Slow reaction to public filings | inattentive investors | parked (SEC access) | R3-C is specified and ready. |

**The arithmetic that sorts them.** If one trade has mean $m$ and standard
deviation $s$, and the account makes $N$ roughly independent trades a year,
the year's Sharpe ratio (mean over standard deviation) is about
$(m/s)\sqrt{N}$. "Consistent" needs that number near 1 or more. A research
book can raise $N$ by holding hundreds of names at once; a $5,000 account
holds two to four.

| Candidate | $m$ per trade | $s$ per trade | $N$ a year at this size | $(m/s)\sqrt N$ | Verdict |
|---|---|---|---|---|---|
| Earnings-day premium (published: about 20 bp over a few days) | 20 bp | 6% | 120 | 0.4 | not run; an account that cannot hold 100 names at once keeps the noise |
| Index reversal after a sell-off (R5-A) | 15 to 20 bp | 2% | 15 to 20 | 0.3 to 0.45 | a small diversifier at best; pays in bad markets |
| Month-end Treasury window (R5-B; published 25 bp in 3 days) | 25 bp | 0.7% | 12 | 1.2 if the paper still holds | highest ratio available without SEC data |
| Rebalancing front-run (R5-C; published Sharpe 1.1 long-short) | 16 bp a day per 1 s.d. of signal | 1.2% | 60 to 100 days | 0.5 to 1 | a 2025 paper, unreplicated |
| Odd-lot tender (from memory of the literature) | several % | small if the offer completes | 5 to 15 | above 1 | parked |

These are rough planning numbers, not results.

## Dead, and why (do not revisit without new evidence)

| Line | Why it is dead |
|---|---|
| Passive quoting anywhere in the continuous market (D1, E1, E2, R2-A, R2-B) | In liquid names the touch is competitive and we are last in the queue. In thin names the +7 c markout is a two-minute effect that costs 28 c to leave. |
| Any Hawkes model as a trading signal (D1, E1, E3, R2-A, R4-C) | Five nulls. It never beat time-since-last-trade, counts or volatility. At hours to days it forecasts *when* shocks come, not *which way*, and without options that cannot be traded. |
| SPY end-of-day momentum (E3) | Faded after 2023; gate has the wrong sign. |
| Close → open, open → close and gap trades in single stocks (R2-C, R3-A, R3-B, R4-A) | Published effects shrink to a few bp with true auction prices; the two best rules of 14 failed a pre-registered replication on 361 fresh nights. No variants. |
| Short-volatility fund with a curve switch (R4-B) | Beta 0.8, alpha t 0.25, drawdown −38%, about −48% on 5 February 2018; the switch acts a day late. |
| Mid-price markouts as a score; long-only numbers without a benchmark; the best of many rules read without a replication | E2, R2-C, R3-A → R4-A. |

## Considered for round 5 and not chosen

| Idea | Why not now |
|---|---|
| Earnings-announcement premium (Frazzini and Lamont 2007; Barber and others 2013; Savor and Wilson 2016) and the run-up of past winners before earnings (Aboody, Lehavy and Trueman 2010); all four cited from memory, not re-read | The panel on disk could test it and the evidence is broad, but see the arithmetic above: 20 bp against 6% of noise per event needs a hundred positions at once. Also needs earnings dates from an unofficial calendar or the SEC. |
| Turn of the month in stocks (Lakonishok and Smidt 1988; McConnell and Xu 2008; Etula and others 2020) | The window is tied to the settlement cycle, which changed in 2017 and 2024, so there is no stable rule to freeze. R5-C carries month-end as a control and a conditional signal instead. |
| Scaling stock exposure down when volatility is high (Moreira and Muir 2017) | The one use of R4-C's finding that needs no options. Later work (Cederburg and others 2020) finds no reliable out-of-sample gain. It changes risk, not return; left for the final report as sizing advice. |
| Macro announcement days (Savor and Wilson 2013), pre-FOMC drift | Disputed (Ernst, Gilbert and Hrdlicka 2019) or gone since 2015. |
| Closed-end fund discounts (Pontiff 1995; Patro, Piccotti and Wu 2017) | A real small-account candidate (kind V), but daily net asset values come only from unofficial sources (CEFConnect, Yahoo). Needs Isaac's OK on the source; raise in round 6 if SEC stays parked. |
| Merger arbitrage, SPAC redemption floors, spin-offs | Need deal terms from SEC filings; a merger-arbitrage ETF already sells the premium. |
| Trend following across asset-class ETFs | No free official long history for bonds and commodities; an allocation rule, not an edge at t ≥ 2 on any sample we can build. |
| Paper-trading mechanics test | Still the largest untested risk; needs Isaac's IBKR login. The three round 5 rules are one order a day at the close, the easiest possible thing to paper trade. |
| Unchanged from earlier lists | FINRA short-sale volume, IBKR dark-pool midpoint, IEX D-Limit, crypto market making, options, Treasury auction cycle. |

## Round 5 in one paragraph each

* **Task 0.** A small daily-data library: free official histories (Kenneth
  French's daily market return from 1926, FRED Treasury yields from 1962 and
  the Nasdaq-100 index), ETF bars from Databento for the test years, a
  synthetic 10-year Treasury return, and one shared harness for
  "hold or do not hold, decided once a day" rules. No speed-up needed.
* **R5-A (best-supported next idea; nothing survived round 4).** Since about
  1999 index returns reverse over a week (Baltussen, van Bekkum and Da 2019:
  trading against it earned a Sharpe ratio of 0.67 on the S&P 500 to 2016;
  Nagel 2012: the payment is largest when the VIX is high). Rule: hold the
  index ETF for the next day when the weighted fall over the last four days
  is at least 1%; else nothing. Development 1999 to 2018 on index data, test
  2019 to 2026 on SPY and QQQ with the signal read at 15:50. Our own rounds
  hinted at it three times (R2-C's reversal coefficient, R4-A's 65 broad
  sell-off nights, R4-C's opposite-sign peers).
* **R5-B (my choice).** Treasury notes have earned most of their excess
  return in the last three trading days of the month (Hartley and Schwarz
  2019: 0.25% on the 10-year note, 1990 to 2018), put down to index funds
  extending duration and window dressing. No signal: buy IEF or TLT at the
  close three or five days before month-end, sell at the last close. Twelve
  trades a year. One third-party check on TLT did not find it, so
  replication comes first. Development 1990 to 2018 on yields, test 2019 to
  2026 on the ETF.
* **R5-C (dark horse).** Funds that hold a fixed stock/bond mix must sell
  what went up. Harvey, Mazzoleni and Melone (NBER 2025) build two signals
  from the drift of a 60/40 portfolio; one standard deviation predicts 16 to
  17 bp in next-day stock returns, and a futures strategy earned a Sharpe
  ratio of 1.1 from 1997 to 2023. Long-only translation: hold SPY on days
  the signals say the funds must buy. Replication on their sample with free
  data; test on the 3.7 years after their sample ends.

## Open questions I want round 5 to answer

1. Is the weekly reversal of the index still there after 2018, in ETF prices
   one can actually trade at the close, and is it more than 2008 and 2020?
   (R5-A)
2. Does a signal read at 15:50 lose much against the same signal read at the
   close? (R5-A, R5-C)
3. Does the month-end Treasury window exist in an ETF, and after 2018? (R5-B)
4. Do the rebalancing signals survive outside their authors' sample, and do
   they add anything to the plain reversal of R5-A? (R5-C)
5. For each rule that survives: dollars a year on a $2,500 sleeve, the worst
   day, and how many days a year the money is in use.

## Notes for the next design round (round 6, the last implementation round)

* Round 6 has about $16. If any round 5 rule passes: round 6 is (a) the
  paper-trading design for it, which needs Isaac's IBKR login, (b) the
  combination question (the rules use the same cash on different days), and
  (c) the pass repeated on a second instrument family. Do not tune a failed
  rule.
* If nothing passes: kind IV is closed at the daily clock, and the final
  report says plainly that the search found no trading edge for this
  account; what remains is the floor (a Treasury-bill ETF), plain index
  exposure, and the parked small-account trades.
* If `SEC_USER_AGENT` is set: R3-C as specified in round 3, and a new spec
  for odd-lot tenders, which is still the best fit for an account this size.
* Facts worth keeping: official open = `XNAS.ITCH` `statistics` stat_type 1,
  official close = `EQUS.SUMMARY` `ohlcv-1d` (from 2024-07-02); `XNAS.ITCH`
  history starts May 2018; SPY 1-minute bars 2019-01 to 2026-11 cost $0.94;
  QQQ, IEF and TLT are Nasdaq-listed (their `XNAS.ITCH` close is the closing
  cross), SPY and IWM are not; `dbget.get_many` does 365 requests in 3.5
  minutes and the quote call is the slow part; Nasdaq takes LOC until 15:58;
  the panel is 400 names x 598 days (2024-07-02 to 2026-11-25) in
  `data/r3/panel/panel_all.parquet`; FRED CSVs download without a key
  (`data/r4/free/`).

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
* 2026-12-14: round 4 run on branch `claude/project-thread-vqskhy` (commits
  `e76e993` pre-registration, `fc76d54`, `329e767`): nothing passed. R4-A
  failed its replication; R4-B and R4-C stopped at their gates; Hawkes line
  closed. `experiments/ROUND4_REPORT.md`. Spend $2.46; ledger $15.65.
* 2026-12-14: round 5 designed. Specs in `experiments/round5/specs/`, branch
  `claude/project-thread-ei4f4e`.
