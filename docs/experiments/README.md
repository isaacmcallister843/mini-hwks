# Experiment specs: three directions after the first real-data test

Written 2026-12-13 as design only. Nothing here has been run. An implementer
should be able to work from these files without the conversation that
produced them.

| File | Experiment | Lever | Data spend (cap) | My odds of a net-positive result |
|---|---|---|---|---|
| [00_shared_components.md](00_shared_components.md) | Engine upgrades used by all three | | $0 | |
| [01_quote_depth_and_markout_model.md](01_quote_depth_and_markout_model.md) | E1: where and when to quote in the 8 names we have | Model | $0, then up to $1.30 | about 5% |
| [02_pick_the_pond.md](02_pick_the_pond.md) | E2: find instruments where resting orders are not run over | Universe | up to $4.70 | about 10% |
| [03_intraday_momentum_reflexivity_gate.md](03_intraday_momentum_reflexivity_gate.md) | E3: last-half-hour index momentum, gated by a Hawkes branching ratio | Market and horizon | up to $4.90 | about 15% for a tradeable rule, 5 to 8% that Hawkes is what makes it work |

The odds are judgment. No direction is more likely than not to work.

## What the first study established (read this first)

Source: `experiments/d1_markout/report/REPORT.md` and the fill-level file
`experiments/d1_markout/results/scored_fills.csv` (32,991 simulated fills,
80 out-of-sample stock-days, 8 Nasdaq mid-caps, 10 to 21 March 2025).
All numbers are cents per share. Means and t-statistics are day-clustered
except the spread table in item 2, which pools fills.

1. A quote one tick inside the spread nets **-1.07 at 30 s and -1.44 at 120 s**.
   The markout curve is flat from 120 s to 300 s, so 120 s is the honest
   horizon. Use it as the primary horizon from now on.
2. **Spread width does not help.** Gross markout at 120 s is about -1.2
   whether the spread is 3 ticks or 14, because the adverse move grows
   one-for-one with the spread captured:

   | Spread at fill (ticks) | Fills | Capture | Adverse 120 s | Gross 120 s |
   |---|---|---|---|---|
   | 3 | 6,251 | 0.50 | -1.94 | -1.45 |
   | 4 | 5,970 | 0.99 | -2.37 | -1.38 |
   | 5 to 6 | 9,053 | 1.71 | -2.95 | -1.24 |
   | 7 to 9 | 6,670 | 2.88 | -4.12 | -1.24 |
   | 10 to 14 | 3,026 | 4.66 | -5.73 | -1.07 |
   | 15+ | 1,340 | 9.79 | -11.80 | -2.01 |

   Put differently: two minutes after a fill at price p, the mid sits about
   1.2 cents beyond p, regardless of how far p was from the old mid. The trade
   price is the new fair value.
3. **The touch earns about zero and we stood one tick in front of it.** Adding
   one tick to every fill (what the same fills would have earned at Nasdaq's
   own best price) gives a gross of **-0.27 at 120 s** (t = -4.3). That is
   roughly minus the exchange rebate, which is what competition between
   market makers predicts. Quoting one tick inside a competitive touch
   therefore loses about one tick. This is the main reason E2 looks for
   less competitive instruments instead of a better filter.
4. **The "reversed sign" lead is mostly "recent trading versus none".**
   Split fills by signed market-order volume over the previous 10 s
   (decided 2 s early):

   | Group | Share of fills | Net 120 s |
   |---|---|---|
   | No trades in the last 10 s | 71% | -1.54 |
   | Aggressor continues the recent flow (a sell hits our bid after net selling) | 23% | -1.16 |
   | Aggressor flips against the recent flow (a sell hits our bid after net buying) | 6% | -1.45 |

   Fills that follow any recent trading have a smaller adverse move than
   fills out of a quiet book, by 0.7 to 0.9 (t = 3 to 5). Continue versus
   flip is not significant (t about 1). So the usable statement is: a market
   order that arrives after 10 quiet seconds is the most informed. The
   example sentence in section 6 of the report ("a sell hitting our bid after
   a burst of buying" as the good case) has the direction backwards relative
   to its own numbers; that case is the flip row. These splits were computed
   after the fact on the test days and are development evidence only.
5. No name, no time of day after the first 30 minutes, and no fill size is
   better than about -0.8.

## Rules that apply to every experiment

**Stages and gates.** Each spec has stages. A later
stage runs only if the earlier one passes its gate. Stop conditions are
binding and were written before any result.

**Pre-registration through git.** Before touching confirmation data, commit a
file `PREREG.md` in the experiment's folder holding the frozen configuration
(features, thresholds, horizons, dates, success test). The commit must
precede the download or first read of the confirmation set. Record how many
configurations were tried on development data.

**Budget.** Isaac approved under $5 for the first test and $1.45 has been
spent. Stages that cost $0 can start immediately. **Any download needs Isaac's
go-ahead for that experiment's cap** (ask once per experiment, quoting the
cap in the table above). Before every download call `metadata.get_cost` with
the exact request and abort if it exceeds the step's cap. Prices quoted in the
specs are `get_cost` results from 2026-12-13.

**Units and statistics.**
* Money per share in cents, with spread capture, adverse move, rebate and fees
  in separate columns (as `summarise_fills` does). Futures in basis points
  (1 bp = 0.01%) with gross, cost and net separate.
* The independent unit is the stock-day (or the day, for E3). t-statistic =
  mean of per-day means divided by its standard error across days.
* Primary horizon for fills: 120 s. Always also report 5, 30 and 300 s.
* Latency: quotes are set from the book as it was 0.5 s earlier (the first
  study used 0.2 s); features are read 0.5 s before the event, with a 2 s
  stress run. A result that needs less than 0.5 s is a speed result and is
  discarded.
* Report both fill conventions where they differ (pessimistic and
  optimistic, defined in E1).

**Baselines.** Every Hawkes-derived feature is compared with the cheapest
thing that could explain the result (raw exponentially weighted counts,
realised volatility, trade counts). If Hawkes does not beat it out of sample,
say so.

**Environment (Isaac's Windows ARM laptop).**
* Analysis: `.venv-arm\Scripts\python` (native, Python 3.13, `pip install -e .[viz,dev]`).
* Downloads only: `.venv-x64\Scripts\python` (the `databento` client has no
  ARM wheel). The key is in the user environment (`HKCU\Environment`,
  `DATABENTO_API_KEY`); read it from there if the process lacks it and never
  print it.
* Data lives under `data/` (gitignored). Existing: `data/mbo/XNAS.ITCH/<SYM>/<date>.mbo.csv.zst`
  for ATAT VITL ZLAB DRS WSBC SRRK CRNX FORM, 2025-03-03 to 2025-03-21, with
  `.day.pkl` caches; other venues' `mbp-1` for 2025-03-10 to 21 in `data/raw/`;
  screening files in `data/screen/`.
* Results go in `experiments/<name>/results/` (gitignored); reports in
  `experiments/<name>/report/` (committed): `REPORT.md`, `figs/*.png`,
  `summary.json`, same shape as `experiments/d1_markout/report/`. Isaac wants
  many plots and finance terms defined in plain words.
* Tests: `pytest` must stay green; every new component gets a test on
  synthetic data with a known answer before it sees real data.

## Order of work

1. Shared components (00): seasonal baseline, forgetting EM. No data needed.
2. E3 stage A (base effect on 1-minute bars, $0.94) and E1 stage 1 ($0) in
   either order. They are independent.
3. E2 stages 0 and 1 (calibration $0, screen up to $3.20).
4. Whichever confirmations have earned their gate: E1 stage 2 (up to $1.30 with its optional extras),
   E2 stage 2 (up to $1.50), E3 stage B (up to $3.90).
5. One short combined write-up ranking what survived.

Worst case, if every gate passes, total new spend is about $10.90.
