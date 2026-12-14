# Task 0: make Hawkes fitting fast, cache it, freeze the engine

Mandatory, first, alone. $0. Folder for scripts and the short report:
`experiments/r2_task0_engine/`. Library changes go in `src/minihawks/hawkes/`.
Time-box: if you are past about three hours of work, ship what passes its
tests, write down what is left, and move on to the experiments.

## Why

Isaac's complaint: the fits take forever. In E3-B, 1,641 thirty-minute windows
(about 3,800 events each, 2 types, 4 time scales) needed a 10-process pool, and
25% of the fits stopped at the 3,000-iteration EM cap, so they were both slow
and not fully converged. Round 2 uses the engine twice (R2-A flow filter, R2-B
lead-lag), on many small problems, so per-fit overhead and repeated work matter
more than raw throughput.

## Where the time goes (what I expect; verify by profiling)

`src/minihawks/hawkes/_core.py`:
* `excitation_sums`, `states_at`, `forgetting_em_pass`: Python loops over
  events. For N events this is N interpreter steps with small numpy calls.
* `em_fit`: each iteration is vectorised, but EM converges linearly and needs a
  tight tolerance (1e-9), hence thousands of iterations.
* Nothing is cached: the excitation sums depend only on (events, betas), yet
  they are rebuilt for every fit, score and feature call on the same day.

## Steps

**1. Benchmark harness** `experiments/r2_task0_engine/bench.py`. Three fixed
workloads, each timed cold (best of 3) with the current code first:
* W1 "E3-like": 50 days sampled with a fixed seed from `data/e3/trades/`,
  2 types (buy/sell aggressor), betas as in `experiments/e3_intraday_momentum/stage_b.py`.
* W2 "D1-like": 10 stock-days from `data/e1cache/` (2 names x 5 days), the
  6-type event table and betas used by `experiments/e1_quote_depth/prepare_days.py`.
* W3 "5-D synthetic": `minihawks.synthetic` / `_core.simulate`, 5 types,
  3 scales, 50,000 events, branching ratio about 0.7, fixed seed.

Record per workload: wall time, iterations, final log-likelihood, branching
ratio. This table is the "before" column.

**2. Faster state recursions.** Replace the per-event Python loops.
* First try Numba: `pip install numba` into `.venv-arm` (Python 3.13, Windows
  ARM). Give it ten minutes. If it installs and JIT-compiles, decorate the
  three loops (`@njit(cache=True)`), keeping pure-numpy fallbacks behind a
  try/except import so the package still works without Numba.
* If Numba is not available, vectorise by blocks. For a source type j and
  scale k, the sum just before event n is
  $S_n = e^{-\beta (t_n - t_b)}\big(S_b + \sum_{b \le m < n} a_m e^{\beta (t_m - t_b)}\big)$
  with $a_m = w_m 1[c_m = j]$, where $t_b$ is the start of the block. Cut the
  day into blocks with $\beta\,(t_{\text{end}} - t_b) \le 500$ (no overflow), use
  one `cumsum` per block, and carry $S_b$ between blocks. The loop is then over
  blocks, not events.
* Either way the new functions must match the old ones to 1e-10 relative on W1
  to W3 (new test).

**3. A real optimiser for the fixed-decay likelihood.** With the decays fixed,
the log-likelihood is concave in $(\mu, \alpha)$ on $\mu > 0, \alpha \ge 0$:
$$\ell = \sum_n \log \lambda_{c_n}(t_n) - \sum_i \mu_i \bar s_i - \sum_{ijk} \alpha_{ijk}\,\text{tail}_{jk},\qquad
\lambda_{c_n}(t_n) = \mu_{c_n} s_n + \sum_{jk} \alpha_{c_n jk}\,\beta_k R_{njk}.$$
Gradients: $\partial\ell/\partial\mu_i = \sum_{n: c_n = i} s_n/\lambda_n - \bar s_i$ and
$\partial\ell/\partial\alpha_{ijk} = \sum_{n: c_n = i} \beta_k R_{njk}/\lambda_n - \text{tail}_{jk}$.
Add `mle_fit(...)` next to `em_fit` using `scipy.optimize.minimize(method="L-BFGS-B")`
with bounds ($\mu \ge 10^{-12}$, $\alpha \ge 0$), the analytic gradient, and the
same signature and return values as `em_fit` (seasonal baseline included).
Start from a few EM iterations (say 20) or from a warm start. Make it the
default in `MultiScaleHawkes.fit` through a new argument
`solver="lbfgs" | "em"`; keep `em` available.
Acceptance: on W1 to W3 the L-BFGS log-likelihood is at least the EM
log-likelihood minus $10^{-8}|\ell|$ on every fit; on simulated data the
parameters are recovered as well as the existing tests require.

**4. Warm starts.** `fit(..., init=(mu0, alpha0))` already exists in `em_fit`
as `mu0, alpha0`; expose it on the estimator and use the previous day's
parameters when fitting days in sequence. Fall back to the default start if
the warm start gives a lower likelihood after the first evaluation.

**5. Caching** in a new module `src/minihawks/hawkes/cache.py`:
* Key = SHA-1 of the raw bytes of `(t, c, w)`, the betas, `n_types`, plus for
  fits the solver settings and baseline option. Store under
  `data/cache/hawkes/<key>.npz` (gitignored).
* `cached_excitation(t, c, w, betas, n_types)` returns `(R, tail)`;
  `cached_fit(model, t, c, ...)` returns fitted parameters, log-likelihood and
  iteration count. A second call with the same inputs must not recompute
  (test with a counter).
* One helper `fit_many(days, n_workers)` that maps fits over days with a
  process pool, chunking, warm starts within a chunk, and BLAS threads pinned
  to 1.

**6. Re-run the benchmark** ("after" column: cold, and warm with the cache
populated). Also report, for the E3 sample, how many fits previously stopped at
the EM cap and how much their log-likelihood and branching ratio change under
L-BFGS. If the branching ratios move noticeably, say so in the report. Do not
re-open E3 on that basis: its gate failed with the wrong sign.

**7. Freeze.** All existing tests pass (`pytest`, except the known strict
xfail). Bump the package version, commit, tag `engine-freeze-r2`, push the tag.

## What I want back (`experiments/r2_task0_engine/REPORT.md`, half a page)

* Table: workload x {before, after cold, after warm}: seconds, iterations (or
  function evaluations), log-likelihood, largest parameter difference.
* One bar chart of the speed-ups (`figs/T0_speedup.png`).
* Whether Numba works on this machine.
* The count and size of branching-ratio changes on the previously capped E3 fits.
* Targets: at least 10x on W1 cold end-to-end, at least 100x warm. If cold is
  under 3x after steps 2 to 4, say where the remaining time goes.
