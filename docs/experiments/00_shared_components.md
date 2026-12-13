# Shared components (build these first)

Three additions to `minihawks` that the experiments reuse. None needs new
data. Follow the library's conventions (`README.md`: constructors only store
arguments, `fit` returns `self`, learned attributes end in `_`, pure functions
in `hawkes/_core.py`, estimator wrappers in `hawkes/model.py`).

Notation as in `_core.py`: D event types, K fixed decay rates `beta_k`,
`alpha[i, j, k]` (target i, source j), state
`S_jk(t) = sum_{m: c_m = j, t_m < t} w_m exp(-beta_k (t - t_m))`, intensity
`lambda_i(t) = mu_i(t) + sum_{j,k} alpha_ijk beta_k S_jk(t)`.

## A. Time-of-day baseline

**Why.** 12 of 120 stock-days fitted with a branching ratio above 1. Activity
is busy at the open and close and quiet at lunch; a constant `mu` cannot
absorb that, so the excitation term does. A branching ratio that is inflated
by seasonality is useless as a regime variable (E3) and distorts intensities
(E1).

**Model.** `mu_i(t) = mu_i * s_i(tau(t))`, where `tau` is time since the open
and `s_i` is piecewise constant on B bins (default 13 half-hour bins),
normalised so its time average over the session is 1.

**Estimation.**
1. Profile: on the training days, `s_i[b]` = (type-i events per second in bin
   b) / (type-i events per second over the session), smoothed by shrinking
   toward 1 with weight `n0 / (n0 + count)` (default `n0 = 50`).
2. EM with `s` held fixed. Only two lines of `em_fit` change:
   * background responsibility `p_bg(n) = mu_{c_n} s_{c_n}(t_n) / lambda_{c_n}(t_n)`;
   * `mu_i = sum_{n: c_n = i} p_bg(n) / integral_0^T s_i(t) dt`.
   The `alpha` update is unchanged.
3. `log_likelihood`, `simulate` (thinning bound must use `max s`), and
   `forecast_operator` (use the current bin's `s`; horizons are seconds, bins
   are 30 minutes) accept the profile.

**API.** `MultiScaleHawkes(..., baseline=None)` where `baseline` is `None`
(constant, current behaviour) or a `SeasonalBaseline(n_bins=13, session=23400.0, n0=50)`
object with `fit(t, c, day_starts)` and `factor(i, t)`. Multi-day fits pass each
day's start offset so `tau` restarts every day (`_concat_days` already puts
days on one clock with a 3600 s gap).

**Tests.**
* Simulate with a known U-shaped `s` and known `alpha`; the fit with the
  seasonal baseline recovers the branching ratio within 10%, and the
  constant-baseline fit overestimates it.
* With `s` identically 1 the results equal the current `em_fit` to 1e-10.

**Acceptance on real data (cheap, data in hand).** Refit the 120 per-day
models. Report: number of days with branching ratio > 1 (was 12; target 3 or
fewer), mean and day-to-day standard deviation of the ratio (was 0.90 and
0.09), and next-day log-likelihood per event with and without the profile.

## B. Forgetting EM (online, adaptive parameters)

**Why.** Isaac asked about adaptive parameters. A forgetting factor turns the
batch EM into a recursive estimator whose parameters track the last
`1 / gamma` seconds. It gives a real-time branching ratio at the cost of one
pass over the data, with positivity guaranteed (the updates are ratios of
non-negative sums). It is the online EM of Cappe and Moulines (2009) applied
to the discounted likelihood

```
L_gamma(t) = sum_{t_n <= t} exp(-gamma (t - t_n)) log lambda_{c_n}(t_n)
             - integral_0^t exp(-gamma (t - u)) sum_i lambda_i(u) du .
```

**Sufficient statistics.** All four decay by `exp(-gamma dt)` between events.

```
A_i(t)   = sum_{n: c_n = i} exp(-gamma (t - t_n)) p_bg(n)
Z_i(t)   = integral_0^t exp(-gamma (t - u)) s_i(u) du        (= (1 - exp(-gamma t)) / gamma when s = 1)
B_ijk(t) = sum_{n: c_n = i} exp(-gamma (t - t_n)) p_trig(n; j, k)
G_jk(t)  = integral_0^t exp(-gamma (t - u)) beta_k S_jk(u) du
```

with the usual responsibilities, computed at each event from the parameters
current just before it:
`p_bg(n) = mu_i s_i(t_n) / lambda_i(t_n)`,
`p_trig(n; j, k) = alpha_ijk beta_k S_jk(t_n) / lambda_i(t_n)`, `i = c_n`.

`G` has a closed-form update over an interval of length `d` with no events,
where `S+` is the state just after the last event:

```
G_jk(t_n + d) = exp(-gamma d) G_jk(t_n)
                + beta_k S+_jk (exp(-gamma d) - exp(-beta_k d)) / (beta_k - gamma)
```

(require `gamma` different from every `beta_k`; in practice `gamma` is far
smaller).

**Parameter update** (every event, or every `update_every` events):
`mu_i = A_i / Z_i`, `alpha_ijk = B_ijk / G_jk` (0 where `G_jk = 0`).

**Initialisation.** Start from a batch fit on earlier data and seed the
statistics so that the first update reproduces it:
`A = mu0 * Z`, `B = alpha0 * G`, with `Z` and `G` set to their steady values for
an effective window `1 / gamma` at the training event rates. Do not update
parameters during the first `burn_in` seconds.

**API.** `OnlineHawkes(n_types, betas, half_life, baseline=None, update_every=1, burn_in=300.0)`
with `partial_fit(t, c, marks=None)` (process a chunk, keep state),
`params_at(times)` (trajectory of `mu`, `alpha`), `branching_ratio_path(times)`,
and the same read methods as `MultiScaleHawkes` for the current parameters.
A pure function `forgetting_em_pass(...)` in `_core.py` does the work.
Cost is O(D^2 K) per event; a plain loop is fine at 15,000 to 100,000 events
a day. If it is too slow, vectorise per type or use numba where a wheel exists.

**Tests.**
* Constant parameters, long sample, `half_life` = a quarter of the sample:
  the final estimate is within 15% of the batch EM on entries of the
  branching matrix above 0.1.
* Regime switch: simulate 4 hours, double the self-excitation at hour 2. With
  a 20-minute half-life the estimated branching ratio is within 15% of the
  new value one hour after the switch, and the batch fit on the whole sample
  sits in between.
* An event type that never occurs produces zeros, not NaN.

**What it is for.** E3 uses the branching ratio at the decision time. E1
compares a walk-forward batch model with the online model as the source of
intensities. A model that adapts is only better if that comparison says so;
the first study found the batch parameters already stable (large entries
vary about 30% from day to day), so do not expect adaptivity alone to rescue
a signal.

**Not in scope.** A state-space filter on log-parameters (Eden, Frank,
Barbieri, Solo and Brown 2004, "Dynamic analysis of neural encoding by point
process adaptive filtering") is the natural next step if the forgetting EM
tracks too slowly or too noisily in the regime-switch test. Build it only if
that test fails.

## C. Surprise features

**Why.** The one pattern in the first study's fills is that a market order
arriving out of a quiet book moves the price more than one arriving during a
run of trading. That is the standard "impact is proportional to surprise"
result: prices respond to the part of order flow that was not predicted
(Madhavan, Richardson and Roomans 1997). A Hawkes intensity is exactly a
predictor of the next order, so the natural Hawkes feature is how
*unexpected* the filling order was. The first study instead scored the
predicted buy/sell ratio and assumed its sign.

**Definition.** For a fill at time t on side sigma (+1 we bought, so a market
sell hit us), with decision lag `l`, let `a` be the aggressor's type
(`MO_SELL` if sigma = +1, else `MO_BUY`) and `b` the opposite market-order
type. From the state at `t - l` (`states_at`, strictly causal):

| Feature | Formula | Reading |
|---|---|---|
| `exc_same` | `log(lambda_a / (mu_a s_a))` | how much the model was expecting an order like the one that hit us; 0 in a quiet book |
| `exc_opp` | `log(lambda_b / (mu_b s_b))` | same for the other side |
| `exc_total` | `log(sum_i lambda_i / sum_i mu_i s_i)` | overall activity (a volatility proxy) |
| `refill_same` | `log(lambda_LO / (mu_LO s_LO))` for the limit-add type on our side | are others adding liquidity next to us |
| `flee_same` | same for the cancel type on our side | are others leaving |
| `E_same`, `E_opp` | `expected_counts` over the next 5 s for types a and b | cascade-inclusive forecast |

**Baseline features (must be reported alongside).** The raw state itself:
`S_jk(t - l)` for the two market-order types at each decay rate (six numbers
with three rates), with no fitted parameters. The intensities are fixed
linear combinations of the full state, so the Hawkes features earn their
place only if they predict better out of sample than a regression on the raw
`S`.

**API.** `minihawks.features.surprise_features(model, events, times, sides, lag, marks=None) -> DataFrame`,
plus `raw_state_features(...)` for the baseline.

**Test.** On the toy market in `minihawks.synthetic` add an impact rule in
which a market order's price move is larger when `exc_same` is low; check
that a regression of the simulated markout on `exc_same` recovers the sign.
