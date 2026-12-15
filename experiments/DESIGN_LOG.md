# Design log (the research tree)

Kept by the master design thread. Purpose: a restarted session can pick up
here without the chat. Update it at the end of every design round. Standing
constraints are in `docs/PROJECT_CONTEXT.md` (read-only); this file holds only
the state of the search.

## How the loop works

Fable (design) → Opus (implement, on Isaac's laptop) → results back to this
thread. Five implementation rounds from round 2 (rounds 2 to 6). **Round 6 is
the last implementation round; after it this thread writes the final
report.** Each design round: drop what died, propose (1) an improvement on
the best surviving path, (2) one experiment of the designer's choice, (3) a
dark horse taken from research papers. Specs must tell the implementer
exactly what to build, what to return, and what the designer is looking for.
Every surviving strategy has to be runnable through a retail API (IBKR
Canada, US products), with no leverage, no options and a few thousand USD.

Budget: $35 of Databento in total. Ledger after round 5: **$16.94**
(`data/spend_ledger.csv`). Left: $18.06. Round 6 cap: $4.00. Money not
needed stays unspent.

Working rules from Isaac (2026-12-14): everything runs on the laptop in **one**
implementation thread (no parallel threads fighting for cores; be patient);
the first task of a round is a speed-up when the last round was slow (round 5
took about two hours; no speed-up needed); R3-C stays parked until he sets
`SEC_USER_AGENT` (still not set on 2026-12-14).

## The tree after round 5

```
continuous market (the fastest quote wins) ............................ CLOSED
   D1, E1, E2, R2-A, R2-B
auctions in single stocks (one price, no speed race) .................. CLOSED
   R2-C, R3-A, R3-B, R4-A (failed a pre-registered replication)
paid for bearing a risk
├─ R4-B short-volatility fund with a VIX-curve switch ................. DEAD
└─ event premia in single stocks (earnings days) ...................... NOT RUN: fails the account test by arithmetic
Hawkes models, any clock .............................................. CLOSED (five nulls)
index timing, daily clock, flows that funds must make
├─ E3 SPY last-half-hour momentum ..................................... DEAD
├─ R5-A buy the index after a week-weighted fall ...................... CLOSED: timing real, no alpha (see "The scoring question")
├─ R5-C front-running 60/40 rebalancing ............................... CLOSED: half the paper reproduces; nothing after its sample
├─ R5-B last 5 trading days of the month in IEF ....................... **PASSED its pre-registered test** (t 2.39 on 94 months)
│   └─ R6-A: is it real outside the US, why does it exist, how to run it ... ROUND 6 (improvement on the survivor)
└─ R6-B turn of the month in stocks (last day + first three) .......... ROUND 6 (my choice; a second sleeve on other days)
trades that exist because the position is small
├─ R6-C closed-end fund discounts ..................................... ROUND 6 (dark horse; needs a NAV source)
└─ odd-lot tender offers .............................................. PARKED (needs SEC access)
slow public filings
└─ R3-C clusters of insider purchases (SEC Form 4) .................... PARKED by Isaac (needs SEC_USER_AGENT)
the floor
└─ idle cash in a Treasury-bill ETF ................................... not an edge; the number every sleeve has to beat
```

## What R5-B's pass shows, and what it does not

Shows: the paper's effect reproduces from Federal Reserve yields (0.26% in
the last 3 days, 1990 to 2018, t 4.90; nothing before 1990), and on 94
month-ends nobody had scored, in real IEF closing prices, the frozen rule
earned +19.0 bp a month over bills after costs (t 2.39), with window days
beating the same month's other days by 7 bp a day (t 3.67).

Does not show:

* **That it is large.** About $71 a year on a $2,500 sleeve.
* **That it is safe from being one sample.** t 2.39 is one test. TLT, the
  other instrument, had t 1.82. All US, all one yield curve.
* **Why.** The paper's story is index funds and insurers buying the bonds
  that enter the indexes on the last day. In the test years the gain was
  spread over five days, and quarter-ends lost (−6.7 bp against +37.5 bp in
  other months). The paper's own Table 4 also has quarter-ends weaker, so
  this is less odd than it looks, but it is not explained.
* The "19 days earlier" window that beat the real one is my design flaw,
  not a warning: a window ending 19 trading days before month-end is the
  last three days of the previous month plus the first two of this one, so
  it overlaps the previous real window. It hints that the bid runs a day or
  two into the new month. R6-A's shift test uses offsets that cannot overlap.

So round 6 does three things with it: an independent replication in other
countries' government bonds (free central-bank curves), a set of
descriptive tables on the mechanism, and the kit Isaac needs to run it by
hand or on a paper account. The first live window is the close of
2026-12-23 to the close of 2026-12-31 (by my count; the kit checks it
against the NYSE calendar).

## The scoring question from R5-A (answered)

The implementer asked how to score a rule that is in the market a few days
a year. R5-A's rule held the market 5% of days and earned 30 bp more on
those days than on others (t 2.78), yet its alpha was t 0.52.

1. **My spec made one mistake.** The scored version paid idle cash nothing,
   so the regression charged the rule the bill rate on 95% of days. From
   round 6 on, alpha is computed with idle cash earning the bill rate. On
   R5-A's development data that moves alpha to +2.3% a year, t 1.75.
2. **The yardstick itself stands.** Alpha asks: did the rule beat holding
   the same average amount of market risk all the time? R5-A's days are
   violent days. Its beta is 0.20, four times its share of days, because
   beta weights days by their variance. Stocks earn more on average when
   risk is high; that is ordinary pay for risk, available by holding a
   fifth of the sleeve in the index all year. "On minus off" and the
   placebo rank cannot tell timing skill from this pay, because both
   compare the rule with holdings that carry a quarter of its risk.
3. **R5-A stays closed.** Even with the fair cash rule it misses t 2 in
   development, and its test years have now been read (the information
   run), so a new pre-registration with a friendlier yardstick would be the
   rescue the rules forbid. Task 0 of round 6 prints two closing numbers
   for the final report (alpha with bills in both periods; whether the
   signal predicts returns once the day's risk is controlled for). No
   result there can reopen it.

## Dead, and why (do not revisit without new evidence)

| Line | Why it is dead |
|---|---|
| Passive quoting anywhere in the continuous market (D1, E1, E2, R2-A, R2-B) | In liquid names the touch is competitive and we are last in the queue. In thin names the +7 c markout is a two-minute effect that costs 28 c to leave. |
| Any Hawkes model as a trading signal (D1, E1, E3, R2-A, R4-C) | Five nulls. It never beat time-since-last-trade, counts or volatility. |
| SPY end-of-day momentum (E3) | Faded after 2023; gate has the wrong sign. |
| Close → open, open → close and gap trades in single stocks (R2-C, R3-A, R3-B, R4-A) | Published effects shrink to a few bp with true auction prices; the two best rules of 14 failed a pre-registered replication. |
| Short-volatility fund with a curve switch (R4-B) | Beta 0.8, alpha t 0.25, drawdown −38%. |
| Buying the index after a fall (R5-A) | The bounce is real and is the fall itself, not pay for risk (round 6 Task 0: 32 bp, t 2.81 with recent variance controlled; an earlier version of this row said "pay for risk" and was wrong). It still fails as a strategy: alpha t 1.75 on development with the fair cash rule, 0.72 in the test years. −$435 on a $2,500 sleeve on 19 October 1987. |
| Front-running 60/40 rebalancing (R5-C) | The threshold signal reproduces at half size (t −2.13, needed −2.5); both signals are zero in the 3.7 years after the paper's sample. |
| Mid-price markouts as a score; long-only numbers without a benchmark; the best of many rules read without a replication; idle cash scored at zero | E2, R2-C, R3-A → R4-A, R5-A. |

## Considered for round 6 and not chosen

| Idea | Why not |
|---|---|
| A new pre-registration of R5-A judged on "on minus off" | See the scoring question. A rescue, and no unread test years are left. |
| Making R5-B better: TLT instead of IEF, skipping quarter-ends, adding the first two days of the month, holding only when stocks beat bonds that month | All are choices made after seeing the test years. R6-A reports them as descriptive tables and changes nothing in the frozen rule. |
| ETF creation and redemption flows (Brown, Davies and Ringgenberg, Review of Finance 2021; 2017 draft read) | Read the paper before designing: the 1.1 to 2.0% a month comes mostly from leveraged and inverse funds and from the short side; unlevered funds show about 19 bp a month between the extreme deciles, and the effect shrank from 55 bp to 7 bp between 2007-11 and 2012-16. Nothing left for a long-only account. |
| Month-end in corporate-bond or aggregate-bond ETFs as a second sleeve | Same days and largely the same risk as R5-B, so it adds no second use of the cash. It is a breadth table inside R6-A. |
| Treasury futures as a second instrument | Leverage; and the ETF test already used real closing prices. |
| Earnings premium, volatility-managed exposure, macro days, pre-FOMC, trend following, merger arbitrage | Unchanged from the round 5 list. |
| Odd-lot tenders, insider clusters | Still parked on `SEC_USER_AGENT`. |

## Round 6 in one paragraph each

* **Task 0.** Score idle cash at the bill rate in the shared harness; fetch
  four central banks' daily government yield curves and ten bond ETFs'
  closing prices; print R5-A's closing numbers. Cap $0.30.
* **R6-A (improvement on the survivor).** The month-end bid, looked at from
  three sides without touching the frozen rule. (1) A pre-registered
  replication in UK, German, Canadian and Japanese 10-year government
  bonds, with a version that removes the US move so the evidence is
  independent. (2) Descriptive tables on why it exists: the day-by-day
  profile by era, refunding months against quarter-ends, maturities, and
  whether the window pays more when stocks have beaten bonds that month.
  (3) Breadth across ten US bond ETFs. Plus the kit: a dated calendar for
  2027, a one-page runbook, and an order script that can only print an
  order or send it to a paper account, and that the implementer does not
  run against any account. Cap $0.50. Odds that the foreign replication
  passes: about 35%.
* **R6-B (my choice).** The turn of the month in stocks: hold SPY over the
  last trading day of the month and the first three of the next, nothing
  else (Lakonishok and Smidt 1988; McConnell and Xu 2008: 0.15% a day in
  the window against about zero on other days, 1926 to 2005). One fixed
  rule, a century of free development data, the 13 years after the second
  paper as a gate before any test, then 94 unread windows in SPY, scored
  on alpha with the fair cash rule. It would use the cash on different
  days from R5-B. Cap $0.10. Odds about 10%.
* **R6-C (dark horse).** Closed-end fund discounts: buy a fund when its
  discount to the value of its holdings is unusually wide against its own
  history and its peers, sell when it normalises or after 60 trading days
  (Pontiff 1995; Patro, Piccotti and Wu 2017; Starks, Yong and Zheng 2006
  on tax-loss selling). The sellers are retail holders, the funds trade a
  few million dollars a day, and a $800 position is invisible there: the
  one testable trade where being small is the advantage. It needs a daily
  history of fund NAVs. I probed two sponsors (BlackRock has no history on
  its pages, Nuveen blocks scripts), so the spec has a ladder: sponsors'
  own sites first, and Nuveen's public CEFConnect site only if Isaac says
  yes. Cap $2.00. Odds about 8% (data about 55%, then about 15%).

## Open questions I want round 6 to answer

1. Does the month-end bid exist in other countries' government bonds, and
   is any of it local rather than an echo of the US move? (R6-A)
2. Has the US bump moved earlier in the month or into the first days of the
   next, and is it tied to refunding months, quarter-ends or to stocks
   having beaten bonds? (R6-A)
3. What does the whole $5,000 account earn a year with the R5-B sleeve and
   bills, against bills alone? (R6-A)
4. Is the turn of the month in stocks still there after 2005, and after
   2018, once the pay for market risk is taken out? (R6-B)
5. Is there a usable official history of closed-end fund NAVs, and does a
   wide discount pay a small long-only account? (R6-C)

## Notes for the final report (after round 6)

* It answers Isaac's first question (what would it take to turn the Hawkes
  project into a real trading algorithm) with the whole record: 6 rounds,
  about 20 experiments, what each kind of edge needed and why this account
  could or could not have it.
* The honest centre: one small calendar effect passed one test. State its
  dollars ($71 a year per $2,500), what round 6 added, and what a sensible
  next step with real money is (paper first; then the smallest size).
* Sizing advice left over from the search: the floor (bills), volatility
  clusters without direction (R4-C), buying after falls is pay for risk
  (R5-A), costs at this size (the $0.35 minimum is 3 bp on $2,500).
* What would reopen the search: `SEC_USER_AGENT` (insider clusters, odd-lot
  tenders), a NAV source for closed-end funds, a larger account (the
  earnings premium needs a hundred positions).
* Facts worth keeping: official open = `XNAS.ITCH` `statistics` stat_type 1;
  the Nasdaq closing cross is stat_type 11 and equals the official close
  for Nasdaq-listed names (about $0.0015 per symbol-year); official close
  for every US listing = `EQUS.SUMMARY` `ohlcv-1d` (from 2024-07-02); an
  `XNAS.ITCH` `ohlcv-1d` "close" is the last print of the UTC day and is 9
  to 13 bp off; `XNAS.ITCH` history starts May 2018; `data/r5/daily.parquet`
  has 1961 to 2026 (French market return to 2026-10-30, Fed zero-coupon
  yields, ETF closes and total returns, 15:50 prices, `eom_k`); the harness
  is `experiments/common/timing.py`; iShares product pages embed the
  distribution table; State Street publishes one spreadsheet of SPDR
  distributions; Invesco, Stooq and Nuveen pages refuse plain scripts; MOC
  cutoffs differ by source (treat 15:50 ET as the exchange cutoff for both
  NYSE Arca and Nasdaq listings and enter orders in the morning).

## Log

* 2026-12-13: round 2 designed. Specs in `experiments/round2/specs/`, branch
  `claude/project-thread-h67dno`.
* 2026-12-13: round 2 run on branch `claude/project-thread-xacrsa` (commit
  `e5aa1ae`): all three closed; engine frozen. `experiments/ROUND2_REPORT.md`.
* 2026-12-13: round 3 designed. Specs in `experiments/round3/specs/`, branch
  `claude/project-thread-f2dn4j`.
* 2026-12-13: round 3 run on branch `claude/project-thread-iczhos` (commit
  `1968dff`): nothing passed; R3-A near miss; R3-B dead; R3-C parked.
  `experiments/ROUND3_REPORT.md`. Spend $1.29.
* 2026-12-13: round 4 designed. Specs in `experiments/round4/specs/`, branch
  `claude/project-thread-pnysk9`.
* 2026-12-14: round 4 run on branch `claude/project-thread-vqskhy`: nothing
  passed. `experiments/ROUND4_REPORT.md`. Spend $2.46; ledger $15.65.
* 2026-12-14: round 5 designed. Specs in `experiments/round5/specs/`, branch
  `claude/project-thread-ei4f4e` (commit `bbfedac`).
* 2026-12-14: round 5 run on branch `claude/project-thread-qgekr1` (commits
  `572659e` R5-B pre-registration, `05f48a0` test, `ecc204c` head): **R5-B
  passed all eight pre-registered items**; R5-A stopped at A1 (alpha); R5-C
  stopped at C0 (reproduction). `experiments/ROUND5_REPORT.md`. Spend $1.29;
  ledger $16.94.
* 2026-12-14: round 6 designed. Specs in `experiments/round6/specs/`, branch
  `claude/project-thread-ei4f4e` (fast-forwarded to `ecc204c` first).
* 2026-12-14: round 6 summary page for Isaac: https://claude.ai/artifact/QrXwgf7teaepX3NNPdroou
* 2026-12-15: round 6 run on branch `claude/project-thread-rfmek7` (R6-A PREREG `d58485e`): **R6-A A1 failed**
  (pooled t 1.78, US-adjusted t −0.40: R5-B is a US-only effect; kit delivered); R6-B stopped at B1(b)
  (2006-18 t −0.04); R6-C stopped at C0 (12 funds of 30). `experiments/ROUND6_REPORT.md`. Spend $0.05; ledger
  $16.99.
* 2026-12-14: **final report** written: `experiments/FINAL_REPORT.md`, page https://claude.ai/artifact/4krNUJctfEbPMpt7sGzMtu. One pass in 19 experiments (R5-B, US only, about $41 a year over bills on $5,000); next step is the paper account from the kit, first window 2026-12-23 to 2026-12-31. Correction recorded: R5-A's bounce is the fall, not pay for risk (round 6 Task 0); it still fails on alpha.
