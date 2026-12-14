# R4-C: aftershocks. A Hawkes model of price shocks spreading between related stocks over hours and days

Slot: dark horse, and the slow-clock Hawkes test Isaac asked for. Folder:
`experiments/r4c_aftershocks/`. Needs the development panel and Task 0's
backward block (for peer lists). Data cap **$1.70** ($1.00 development,
$0.70 forward and only after `PREREG.md`). My odds: about 6% that a tradable
rule passes; high that the round ends with a clear answer to "is there
anything for a Hawkes model at a clock where speed does not matter".

## 1. The idea

The four Hawkes tests so far (D1, E1, E3, R2-A) ran at clocks of
milliseconds to minutes, where we are slower than everyone else, and in each
the fitted intensity predicted nothing a simple count did not. This test
moves the same model to a clock of hours and days and trades through the
closing auction, so reaction time is irrelevant.

The model comes from seismology. The ETAS model (epidemic-type aftershock
sequence) is a Hawkes process: every earthquake raises the rate of further
earthquakes nearby, by an amount that grows with its size and decays with
time (Omori's law). Lillo and Mantegna ("Power-law relaxation in a complex
system: Omori law after a financial market crash", *Physical Review E* 68,
2003) found the same decay in market volatility after crashes; Petersen,
Wang, Havlin and Stanley (*Physical Review E* 82, 2010) measured it around
219 shocks in 531 US stocks at one-minute resolution, with larger and more
traded stocks reacting more. Aït-Sahalia, Cacho-Diaz and Laeven ("Modeling
financial contagion using mutually exciting jump processes", *Journal of
Financial Economics* 117, 2015) use mutually exciting jumps to describe how
a jump in one market raises the jump rate in others, at a daily clock.
(Abstracts and summaries read, not the full texts.)

All of that is about *when* shocks come. Money needs *which way*. Without
options, a forecast that a stock is about to move, direction unknown, cannot
be traded. So the trading question is narrower than the modelling question:

> After a shock in stock A, are shocks in the stocks related to A more
> likely to be in the **same** direction than the opposite one, for long
> enough to buy at the next close?

The evidence on direction is mixed. Scherbina and Schlusche ("Follow the
leader", *Review of Finance* 24, 2020) find that a stock's "leaders" predict
its return the following week, an under-reaction. Thomas and Zhang
("Overreaction to intra-industry information transfers?", *Journal of
Accounting Research* 46, 2008) find that stocks over-react to peers'
earnings news and give it back at their own announcement. R3-B found no
continuation in a stock's own overnight gaps.

**Terms.** *Hawkes process*: a model of event times in which each event
raises the rate (intensity) of later events for a while. *Excitation* from
type $j$ to type $a$: how many extra $a$-events one $j$-event causes on
average. *Decay / half-life*: how fast that extra rate fades. *Shock*: here,
an hourly or overnight return more than 3 standard deviations from the
market's, for that stock and that hour of day. *Peers*: the 10 stocks whose
daily returns moved most with this one over the previous 120 days. *Excess
return*, *LOC*, *MOO*, *research book*, *retail book*: as in round 3.

**Who is on the other side, and why would they lose to us?** Holders of the
peer who have not yet repriced it after A's news. **Why it may not work:**
related stocks reprice within the same hour, which this design cannot trade
(it only counts what happens *after* the shock's own hour); what remains may
be clustering without direction; and a fitted kernel may add nothing to
"count the shocks", as it has four times.

## 2. Data and construction (development block)

**Hourly bars** (cap $1.00; expected $0.55 to $0.90): `XNAS.ITCH`
`ohlcv-1h`, the 400 universe names, each development day, window 09:00 to
15:00 ET (six bars, starting 09:00 to 14:00), through `dbget.get_many`. If
the quote is above the cap, take the top 300 names by `rank`, then the top
200; say which.

**Price grid.** For stock $i$ on day $d$: $p_0$ = official open $O$; $p_1,
\dots, p_6$ = closes of the bars ending 10:00, 11:00, ..., 15:00 (the last
Nasdaq trade before the hour; if a bar is missing, carry the previous grid
price forward); $p_7$ = official close $C$. This gives **8 slots a day**:
slot 0 overnight ($C_{d-1} \to O_d$), slot 1 (09:30 to 10:00), slots 2 to 6
(hourly), slot 7 (15:00 to the close). Name-days with a break flag are
missing in all slots, as is the following overnight slot.

**Shocks.** $r_{i,d,k}$ = log return in slot $k$; $e_{i,d,k}$ = $r$ minus the
equal-weight mean over valid names in the same slot; $\sigma_{i,d,k}$ = the
standard deviation of $e_{i,\cdot,k}$ over the previous 20 valid days for the
same slot (at least 15); $z = e/\sigma$. A **shock** is $|z| \ge 3$, with its
sign (up or down). Report the shock rate by slot and by month (expect 1 to
1.5% of slots).

**Clock.** One trading day is 1 unit. The overnight slot has length 0.30
(the overnight share of daily return variance in the panel: $173^2 /
(173^2 + 269^2) = 0.29$); the intraday slots share 0.70 in proportion to
their minutes (slot 1: 0.054; slots 2 to 7: 0.108 each). An event's time is
the **end** of its slot. Weekends add no time.

**Peers.** For each month, $P_i$ = the 10 names with the highest correlation
with $i$ of daily close-to-close excess returns over the 120 trading days
before the month's first day (at least 90 common valid days). Early
development months reach into the backward block's daily prices; that is
allowed once R4-A's `PREREG.md` is committed, and nothing else from the
backward block may be used here. Print the peers of ten well-known names
as a sanity check (NVDA's should be chip makers).

## 3. Step C0: the picture without a model

For every shock (stock $i$, day $d$, slot $k$, sign $s$):

1. **Peer path.** For each $j \in P_i$, the cumulative excess return of $j$
   over the $h$ slots *after* slot $(d,k)$, times $s$ (so positive means the
   peer followed the shock's direction); average over the 10 peers. Then
   average over shocks, standard errors clustered by the shock's day, for
   $h \in \{1, 2, 4, 8, 16, 24, 40\}$ (40 slots is five days). Split: all
   shocks; overnight-slot shocks against intraday; $|z| \ge 5$; up against
   down. Beside it, for scale only, the peers' move *in the shock's own
   slot* (not tradable), and the shocked stock's own path.
2. **Omori curve.** The rate of same-sign and of opposite-sign shocks in the
   peers at each lag after the shock, divided by the unconditional rate for
   that slot type. Plot against clock time on log-log axes; fit a power law
   and an exponential to the excess and report the exponent or half-life and
   which fits better.

C0 decides nothing alone; with C1 it gates the trading part (section 5).

## 4. Step C1: the Hawkes model (always run; this is the answer to Isaac's question)

**Model.** For each stock $i$ build one event sequence with six types:

| Type | Events | Mark $w$ |
|---|---|---|
| 0, 1 | the stock's own up and down shocks | 1 |
| 2, 3 | up and down shocks of each of its 10 peers | 1/10 |
| 4, 5 | one event per slot and sign in which any other name (not $i$, not a peer) had a shock | the share of those names that did |

For the two target types $a \in \{0, 1\}$,

$$\lambda_{i,a}(t) = \mu_a\, q_{k(t)} + \sum_{j=0}^{5} \sum_{b=1}^{3}
\alpha_{a j b}\, \beta_b \sum_{m:\ c_m = j,\ t_m < t} w_m\, e^{-\beta_b (t - t_m)},$$

with fixed decays $\beta_b = \ln 2 / h_b$ for half-lives $h = (0.25, 1, 5)$
trading days, and $q_k$ the time-of-day factor (shock rate per unit of clock
time in slot $k$ relative to the average, estimated on the fitting window).
**Parameters are shared by all stocks**: 2 values of $\mu$ and
$2 \times 6 \times 3$ values of $\alpha$. This is `MultiScaleHawkes`'s
intensity with the clock in days.

**Same-slot events must not excite each other** (related stocks jumping in
the same hour is co-movement, not prediction). All events of a slot share one
timestamp, so order ties with the stock's own events first, then peers, then
market: the engine's sums "just before" an own event then exclude the same
slot's peer and market events. Check this on a three-event toy before
fitting.

**Fitting on the frozen engine** (`minihawks.hawkes.core`, tag
`engine-freeze-r2`; do not edit `src/`). The log-likelihood is a sum over
stocks, and `core.mle_fit` accepts precomputed pieces, so: for each stock
compute `R_i = core.excitation_sums(...)` and `tail_i =
core.compensator_tail(..., T_i)`; stack the `R_i`, concatenate types, marks
and the time-of-day factor `s_ev`, sum the tails, set `s_int` for types 0
and 1 to the total observed clock time, and call `core.mle_fit(..., R=...,
tail=..., s_ev=..., s_int=...)`. Read rows 0 and 1 of `alpha` only. Confirm
that with `R` and `tail` supplied nothing is recomputed from the stacked
times (if the EM warm-up does, pass starting values and `em_warmup=0`), and
prove the recipe on a simulated two-stock example against a hand-written sum
of two log-likelihoods. If it cannot be made to work, write the pooled
likelihood in this folder (a few lines of numpy and `scipy` L-BFGS-B) on top
of the engine's `R` and `tail`, and say so.

**Ladder** (drop types to get the smaller models):

| Model | Sources | Question |
|---|---|---|
| M0 | none (time of day only) | |
| M1 | own (types 0, 1) | do a stock's shocks cluster? |
| M2 | own + market | beyond the market's? |
| M3 | own + market + peers | **do related stocks add anything?** |
| M3m | M3 with own and peer marks multiplied by $\min(\lvert z \rvert / 3,\ 3)$ | do bigger shocks excite more? |

For each: in-sample log-likelihood and AIC on the whole development block;
and **out of sample**: for each of the last 6 calendar months, fit on all
earlier development days and compute the log-likelihood of that month's own
shocks (types 0 and 1), reported per shock as the gain over M0.

**What to read off M3** (whole development block):

* **Where shocks come from.** At the maximum, expected and observed counts
  agree, so every 100 up-shocks (and down-shocks) split into: background;
  own earlier shocks; peers; market, each further split into same-sign and
  opposite-sign sources and by half-life. This table is the main result.
* **Sign asymmetry** per source group: the share triggered by same-sign
  events minus the share triggered by opposite-sign events. Positive means
  shocks spread in their own direction.
* **Stability:** refit M3 on four random quarters of the names and on the
  two halves of the dates (6 fits); show the spread of the numbers above.

**Compute guard.** If one pooled M3 fit takes more than 3 minutes, restrict
to the top 200 names and say so.

## 5. Step C2: does it predict returns, and does it beat counting?

**Gate into C2.** Run C2 only if (a) in C0 the peers' signed path from the
next slot to $h = 8$ differs from zero with $|t| \ge 2$ (for all shocks or
for $|z| \ge 5$), **or** (b) in C1, M3 beats M2 out of sample in at least 4
of the 6 months and the peer sign asymmetry has the same sign in at least 5
of the 6 stability fits. Neither: **STOP** the trading part. The finding is
then "shocks cluster, without a direction we can trade"; write up C0 and C1.

**Decision time:** 15:50 on day $d$, using events through slot 6 (15:00).
State $S_{jb}(t_0)$ at $t_0$ = 15:00 from `core.states_at`. Parameters walk
forward: fitted on development days before the month of $d$, refitted
monthly; the first scored month is the fourth.

| Signal | Definition |
|---|---|
| **G** (Hawkes) | expected up-shocks minus down-shocks during the holding window, first generation: $\sum_{j,b} (\alpha_{0jb} - \alpha_{1jb})\, S_{jb}(t_0)\, \big(e^{-\beta_b \Delta_{in}} - e^{-\beta_b \Delta_{out}}\big)$, with $\Delta_{in} = 0.108$ (15:00 to the close) and $\Delta_{out}$ = 0.408 (next open) or 1.108 (next close) |
| B1 (peer return) | mean over the 10 peers of today's excess return from yesterday's close to 15:00 |
| B2 (own return) | the stock's own excess return over the same span (a control, not traded: R3-A covered it) |
| B3 (shock count) | up minus down shocks over the last 8 slots, own plus one tenth of the peers'; no decay, nothing fitted |

**Targets:** next overnight excess return $e^N_{d+1}$; and next
close-to-close excess return $e^N_{d+1} + e^D_{d+1}$.

1. **Cross-sectional test.** Each day regress the target on the four
   signals (each standardised within the day); average the daily
   coefficients; t by day. Also each signal alone. Figure `C2_signals.png`.
2. **Rules** (long only, development block, walk-forward days only): signal
   $\in$ {G, B1, B3} x hold $\in$ {overnight: marketable LOC buy, MOO sell;
   one day: LOC buy, LOC sell at the next close} x the top 10% or top 2% of
   tradable names by signal. **12 rules.** If C0 found reversal instead of
   continuation at $h = 8$, flip the sign of B1 and B3 once, before any rule
   is scored, and say so (G carries its own sign). Costs, fill rule, books
   and statistics as in round 3; retail book = the top 2 names.
3. **Hawkes against counting.** For each hold and selection, the daily
   difference between the G rule and the B3 rule: mean and t.

**Gate.** At least one rule with research-book net excess per day > 0 and t
≥ 2, gross excess at least 2x cost, retail plain net > 0. None: **STOP**.
**Freeze** one rule (highest t). Commit `PREREG.md` (rule, model settings,
the 12 examined, pass rule).

## 6. Step C3: test on the forward block (only after `PREREG.md`)

Buy the forward block's hourly bars (cap $0.70; same request as section 2).
Monthly refits continue, each using only earlier days. **Pass rule, all
required:** research-book net excess per day > 0 with t ≥ 2.5 on the forward
block and t ≥ 3 on development (walk-forward days) and forward together;
gross excess at least 3x cost; net > 0 in each half of the forward block and
with auction fees doubled; retail book net excess > 0 and plain net > 0;
permutation placebo (signals reassigned within the day, 200 times) with the
real t above the 97.5th percentile. Fail the first two: closed in this form.

## 7. How this would run through IBKR

* Orders: LOC at the close, MOO or LOC a day later; two orders per position,
  no cancels, no day trades. Decision at 15:50 from prices through 15:00:
  fifty minutes of slack.
* Data is the constraint. The signal needs the 15:00 price of every name and
  its peers: 400 names is over IBKR's 100 streaming lines. Report the frozen
  rule (or, if none, the cross-sectional test) restricted to the top 100
  names with peers drawn from the top 100. State what the alternatives cost:
  hourly historical bars per name (pacing limit unconfirmed), a Quote Booster
  pack, snapshots.
* Account: overnight or one-day holds; a cash account at one position a
  night, an unleveraged margin account at two.

## 8. What I want back

`report/REPORT.md` (about 150 lines at most) and `report/summary.json`:

* Bottom line in two sentences: the Hawkes verdict, and the trading verdict.
* `figs/C0_peer_path.png` (signed peer path against $h$, with error bands,
  by shock kind; the same-slot move marked for scale) and
  `figs/C0_omori.png`.
* `figs/C1_sources.png`: of every 100 up-shocks and 100 down-shocks, how many
  come from background, own, peers, market, same sign and opposite sign.
* `figs/C1_kernels.png`: the fitted extra rate after one event from each
  source, against time on a log axis (half-lives marked).
* `figs/C1_ladder.png`: out-of-sample gain per shock over M0, by model and
  month.
* `figs/C1_example.png`: one real episode (a large shock in a well-known
  name): the shock, its peers' shocks over the next five days, and the
  model's intensity for one peer, so the model can be seen working.
* `figs/C2_signals.png`, `figs/C2_rules.png` (if reached);
  `figs/C3_equity.png`, `figs/C3_placebo.png` (if reached).
* Tables: shock rates; the ladder; the source table with stability spread;
  the 12 rules; gates; the six context tests; the top-100 restriction; spend.

What I am looking for, in order: (1) the source table: what share of shocks
is triggered by peers, at which half-life, and is it stable; (2) the sign
asymmetry of the peer channel, in C0 and in C1: do shocks spread in their
own direction after their own hour; (3) whether G beats B3: is a fitted
kernel worth anything over a count, at any clock; (4) whether anything
clears 12 bp gross through the closing auction; (5) if nothing does, one
sentence that closes the Hawkes line for the final report, stating what the
model does describe well at this clock.
