# Round 6: leaning on the one pass, and the last two ideas

**Bottom line. Nothing new passed, and the one pass from round 5 is now a US-only effect.** R6-A asked whether
the month-end bid in Treasuries (R5-B: hold IEF over the last five trading days of the month) also exists in
UK, German and Japanese government bonds. It does not: pooled, t **1.78** against a required 2.0, and **−0.22 bp
(t −0.40)** once each market's echo of the US move is removed. R5-B stays passed, but the final report should
call it "seen in US data only". The US effect itself looks sturdier for this round's descriptive work: it is
carried by the Treasury's refunding months in every period since 1990 and it grows with bond maturity, both of
which fit the index-extension explanation. In a whole $5,000 account it adds about **$41 a year over bills**.
The run kit is ready: **first order, buy IEF at the close of Wednesday 2026-12-23, sell at the close of Thursday
2026-12-31**. R6-B (the turn of the month in stocks) reproduced a century of history (t 7.95) and then found
**nothing in 2006 to 2018** (t −0.04), so it stopped before any test. R6-C (closed-end fund discounts) stopped at
its data gate: official sponsor sites give at most 12 usable funds where 30 are needed. Spend **$0.05** of a
$4.00 cap. Ledger over all rounds: **$16.99** of $35.

| | Task 0 | R6-A: month-end bid abroad | R6-B: turn of the month | R6-C: closed-end discounts |
|---|---|---|---|---|
| Question | Fair yardstick, foreign curves, bond ETF closes; was R5-A the fall or the risk? | Is R5-B's effect in other countries' bonds, why does it exist, how to run it? | Does SPY earn extra over the last day and first three of each month? | Does buying a fund at an unusually wide discount pay a small account? |
| Headline | UK, DE, JP curves (Canada blocked); 10 ETFs, closes exact; **R5-A was the fall** (coefficient 30 to 32 bp with risk controlled) | A1 fail: pooled t 1.78, US-adjusted t −0.40; refunding months carry it; scales with duration; +$41/yr over bills | 1926-2005 t 7.95; 2006-2018 −0.17 bp/day (t −0.04) | at most 12 funds at 3 sponsors; 30 needed |
| Decided by | | pre-registered items 1 and 4 | gate B1(b) | gate C0 |
| Spend / cap | $0.05 / $0.30 | $0 / $0.50 | $0 / $0.10 | $0 / $2.00 |
| Status | **done** | **FAIL (US only); kit delivered** | **stopped** | **stopped (data)** |

Reports: [Task 0](r6_task0/report/REPORT.md) · [R6-A](r6a_month_end/report/REPORT.md) ·
[R6-B](r6b_turn_of_month/report/REPORT.md) · [R6-C](r6c_closed_end_discounts/report/REPORT.md).
Numbers: [`round6_results.json`](round6_results.json). Kit: `r6a_month_end/kit/` (calendar, runbook, order script).
HTML version: https://claude.ai/artifact/39KHnQ5TFPtZSfyUrfD3kR

**Terms used throughout.** *Basis point (bp)*: 0.01%. *Excess return*: return minus the Treasury-bill rate.
*Alpha*: what a rule earns beyond holding the same average market exposure all year, with idle cash earning
the bill rate (this round's fairer yardstick). *t*: estimate over its standard error; about 2 means "unlikely
to be luck alone". *Pre-registration*: the rule and its pass criteria committed to git before the test data
is read. *Market-on-close (MOC)*: an order filled at the official closing price. *Window*: the days a
calendar rule holds its position.

---

## Ranked by what survived

1. **R5-B, leaned on from four sides (R6-A).** Abroad: nothing of its own (figure). At home: refunding
   months carry it in 1990-2004 (+38 bp a window, t 2.46), 2005-18 (+43, t 3.00) and the test years (+52,
   t 2.76), while quarter-ends swing from +14 to +33 to −12. It scales with maturity (5/10/20-year zeros:
   about 18/30/60 bp), and across ETFs SHY < IEI < IEF < TLT. The real window ranks first or second among
   eleven non-overlapping windows in every period. Stocks-beating-bonds adds a little (t 1.0 to 1.8), so
   pension rebalancing is at most a small part. In dollars: a $5,000 account with the sleeve and idle money
   in a bill ETF made $187 a year against $146 for bills alone; with idle money in cash, only $151.
   ![A1](r6a_month_end/report/figs/A1_markets.png)
   ![A2 months](r6a_month_end/report/figs/A2_months.png)
   ![A4](r6a_month_end/report/figs/A4_account.png)
2. **R5-A's closing numbers (Task 0).** With the recent variance in the regression, the "after a 1% weighted
   fall" coefficient stays at 32 bp (t 2.81) and variance itself predicts nothing. On the riskiest tenth of
   days, only those after a fall paid (+64 bp). So the reversal is a real fact about the US index market,
   not pay for risk. It is still not a strategy: alpha with idle cash at the bill rate is t 1.75 (1999-2018)
   and 0.72 (2019-26).
3. **R6-B: a famous effect that has died.** Fifteen to twenty bp a day before 1960, about ten in the 1990s,
   two in the 2010s, zero in 2006-18. Alpha and inside-minus-outside agree decade by decade.
   ![B decades](r6b_turn_of_month/report/figs/B_decades.png)
4. **R6-C: no data.** Calamos and Guggenheim publish full daily NAV and price histories in their pages, and
   First Trust does so one month at a time; that is 12 funds and no municipal fund. CEFConnect is the only
   free source of the rest and is not approved.

## Gates and the numbers that decided them

| Experiment | Gate | Required | Achieved |
|---|---|---|---|
| R6-A A1 | 4 pre-registered items | pooled t ≥ 2.0; US-adjusted t ≥ 1.65; markets; 2019-26 > 0 | **t 1.78; −0.22 bp (t −0.40)**; all 3 markets > 0; +1.5 bp: **fail** |
| R6-B B0 | TOM ≥ 0.12%, other within ±0.02%, t ≥ 4 | | 0.161%, 0.015%, t 7.95: pass |
| R6-B B1 | five items | (b) 2006-18 > 0 with t ≥ 1.0, alpha > 0 | **−0.17 bp, t −0.04, alpha −0.57%**: stop |
| R6-C C0 | ≥ 30 funds with 8+ years, two classes, checks | | **12 at most**, no municipal funds: stop |

Configurations examined: R6-A 1 gated (plus descriptive tables, no rule built); R6-B 1; R6-C 0.
Pre-registration: R6-A `d58485e`. Information-only run (labelled, after the stop): R6-B on SPY 2019-2026,
+2.9 bp a day (t 0.44), alpha t 0.41.

## The six context tests

| Test | R5-B from the kit | R6-B turn of the month | R6-C closed-end discounts |
|---|---|---|---|
| Latency | pass (dates known a year ahead) | pass | pass (evening decision, next close) |
| Cost | pass (about 23 bp gross a window vs about 5 bp) | **fail** in recent data (−3 bp, 2006-18) | not reached |
| Exit | pass (MOC in and out) | pass | pass |
| Robustness | US 1990-2026 every period; **not abroad** | **fail** (gone after 2005) | not testable (no data) |
| Executable | pass (2 MOC orders a month, 4 with the bill sleeve) | pass | pass |
| Account | pass (cash account, $2,500 sleeve) | pass | pass, with leverage inside the funds |

## Every experiment of the six rounds (for the final report)

| Round | Experiment | Question | Verdict | Number that decided it |
|---|---|---|---|---|
| 0 | D1 passive quoting + Hawkes filter | Does a toxicity filter make passive quoting pay? | fail | −1.1 ¢/share; filter no predictive power |
| 1 | E1 quote depth | Does any depth or gated quoting rule pay in liquid mid-caps? | closed | best −0.48 ¢; 0 of 60 rules |
| 1 | E2 thin-name pond | Are there names where a passive quote is rarely picked off? | test passed on mid markout; dead on exit | +7.2 ¢ mid (t 5.4); −27.7 ¢ crossing exit |
| 1 | E3 SPY close momentum + Hawkes gate | Does Hawkes sharpen end-of-day momentum? | closed | gate t −1.57 |
| 2 | R2-A pond inventory | Does the spread pay for holding the shares? | stopped | markout +0.6 ¢ (t 0.06) by next close |
| 2 | R2-B twin share classes | Quote the thin class, hedge with the liquid one? | stopped | 0 of 35 pairs qualify |
| 2 | R2-C closing auction | Supply at the close, sell at the open? | fail (pre-registered) | test net +5.1 bp (t 0.74) |
| 3 | R3-A night shift | Is the overnight move predictable? | stopped (near miss) | t 1.98 and 1.90 vs 2.0 |
| 3 | R3-B morning gap | Do gap-downs come back? | stopped | best t 1.24 |
| 3 | R3-C insider clusters | Do insider buying clusters still pay? | **never run** (needs SEC_USER_AGENT) | n/a |
| 4 | R4-A night shift replicated | Do round 3's near misses hold on new nights? | fail (pre-registered) | −14.7 bp/day (t −0.92) |
| 4 | R4-B volatility carry | Does SVXY with a curve switch beat its risk? | stopped | alpha t 0.25 |
| 4 | R4-C aftershocks | Do clustered big moves predict returns? | stopped; Hawkes line closed | best t 1.27; Hawkes < simple count |
| 5 | R5-A rubber band | Does buying the index after a weekly fall beat holding it? | stopped | alpha t 0.52 (1.75 with fair cash) |
| 5 | **R5-B month-end Treasuries** | Do Treasuries earn their return in the last days of the month? | **PASS (pre-registered)** | **+19.0 bp/month net, t 2.39, 94 months** |
| 5 | R5-C rebalancing | Trade ahead of 60/40 funds? | stopped | threshold signal t −2.13 vs −2.5 |
| 6 | R6-A month-end abroad | Is R5-B's effect in other countries? | fail (pre-registered) | pooled t 1.78; US-adjusted t −0.40 |
| 6 | R6-B turn of the month | Does SPY earn extra around the turn of the month? | stopped | 2006-18 t −0.04 |
| 6 | R6-C closed-end discounts | Do wide fund discounts pay a small account? | stopped (data) | 12 funds of 30 needed |

**Spend by round** (Databento; free data cost nothing): round 1 $8.22, round 2 $3.68, round 3 $1.29, round 4
$2.46, round 5 $1.29, round 6 $0.05: **$16.99** of $35 (the ledger, `data/spend_ledger.csv`). The first study
(D1) predates the ledger.

## Most surprising, per experiment

* **Task 0:** R5-A's reversal survives every control for risk; it simply does not pay enough to beat the
  bill rate as a part-time strategy.
* **R6-A:** the UK shows a month-end bump of its own size, but it is the US move arriving a day later.
* **R6-B:** one of the oldest, most-replicated calendar effects is not merely weaker after 2005; it is zero.
* **R6-C:** two sponsors put twenty years of daily NAVs in their page source; the big ones show nothing.

## What this round closes and opens

* Closed: the turn of the month in stocks; R5-A (now with a clear reading); the question of a foreign
  twin for R5-B. Closed-end discounts are closed **for lack of data**, not on evidence.
* Open, for Isaac: paper-trade R5-B from the kit (first window 2026-12-23 to 12-31; keep the idle sleeve
  in a bill ETF with one cash day before each IEF purchase). Confirm on the paper account that its id starts
  with `DU`, that MOC orders are accepted until 15:40 ET or later, and how cash settlement shows up.
* What would reopen the search: `SEC_USER_AGENT` (insider clusters, R3-C), a yes to CEFConnect (R6-C),
  or an account large enough to hold many positions at once.
* Notes for the designer: `docs/PROJECT_CONTEXT.md` section 3.6 could add the MOC-cutoff conflict found
  here (IBKR's own pages give 15:45, 15:50 and 15:55 ET); the Bank of Canada site blocks plain scripts.

**Spend.** Task 0 $0.0506 (closing cross for ten bond ETFs $0.0412, official closes $0.0095); R6-A, R6-B,
R6-C $0: **$0.05** of a $4.00 cap. R3-C did not run: `SEC_USER_AGENT` is not set. CEFConnect was not used: no
approval from Isaac.
