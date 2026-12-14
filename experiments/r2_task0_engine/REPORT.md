# Task 0: faster Hawkes fitting, a disk cache, engine frozen

**Bottom line.** Fitting is now 27x to 105x faster from cold and 75x to 48,000x faster when
the fit is already cached. The new solver never ends below the old one's
log-likelihood. All 1,641 E3 days refit in 39 seconds on 3 processes, where round 1
needed a 10-process pool. The engine is frozen at version 0.4.0, tag `engine-freeze-r2`.

![speed-ups](figs/T0_speedup.png)

| Workload | Fits | Before (EM) | After, cold | After, warm (disk cache) | After, warm (same process) | EM iterations before → L-BFGS evaluations after | Largest parameter change | Largest branching-ratio change |
|---|---|---|---|---|---|---|---|---|
| W1 E3-like (50 SPY 30-min windows, 2 types, 4 decays) | 50 | 64.9 s | 2.43 s (27x) | 0.87 s (75x) | 0.020 s (3,200x) | 109,405 (16 fits hit the 3,000 cap) → 4,463 | 0.012 | 0.0025 |
| W2 D1-like (ATAT, VITL x 5 days, 6 types, log-size marks) | 10 | 82.3 s | 2.69 s (31x) | 0.19 s (442x) | 0.015 s (5,500x) | 9,949 → 1,799 | 0.005 | 0.0004 |
| W3 synthetic (47,133 events, 5 types, 3 decays, n = 0.7) | 1 | 94.6 s | 0.90 s (105x) | 0.020 s (4,700x) | 0.002 s (48,000x) | 3,000 (capped) → 301 | 0.026 | 0.0007 |

Times are the best of 3 runs, with event loading excluded. The summed log-likelihood
went up on every workload (W1 +0.12, W2 +0.06, W3 +0.19). No single fit ended lower than
EM's: the worst relative change is 0 against an acceptance limit of −1e-8.

## What changed in `src/minihawks/hawkes`

1. **Numba works on this machine.** It installed into `.venv-arm` (numba 0.68.1,
   llvmlite 0.50.0) in under a minute. Note that `.venv-arm` is an x64 Python running
   under emulation (`sysconfig` reports `win-amd64`), which is why the wheel exists. The
   three per-event loops are compiled (`_kernels.py`): excitation sums, states at query
   times, and the online forgetting-EM pass. Each has a pure-Python reference that the
   tests compare it against (1e-10 relative). A numpy block-`cumsum` version stands in
   if Numba is missing.
2. **`mle_fit`: L-BFGS-B on the concave fixed-decay likelihood**, now the default
   (`MultiScaleHawkes(..., solver="lbfgs")`). EM stays available as `solver="em"`. The
   likelihood separates by target type, so each type is solved on its own with the
   analytic gradient. The starting point is 20 EM iterations or a warm start. One fix
   was needed: plain L-BFGS stopped early on 24 of 1,641 E3 days, because the decays
   span 10 to 0.01 per second and the parameters differ in scale by orders of
   magnitude. A diagonal preconditioner (the square root of the Hessian diagonal) plus
   restarts fixed all 24.
3. **Warm starts:** `fit(..., init=(mu0, alpha0))`. If the warm start has a lower
   likelihood than the default start, the default is used instead (`warm_used_`).
4. **`cache.py`**: `cached_excitation`, `cached_fit` and `fit_many`. Results are keyed
   by the SHA-1 of the event bytes, decays, number of types, `T`, solver settings and
   baseline, and stored under `data/cache/hawkes/` (gitignored), with an in-process
   layer on top. `fit_many` fits days in contiguous chunks over a process pool, warm
   starts within each chunk, and pins BLAS threads to 1. Warm starts are not part of
   the key: the optimum is unique, so the start does not change the answer.
5. Tests: `tests/test_hawkes_speed.py` has 10 new tests (kernels against the Python
   loops, L-BFGS ≥ EM, parameter recovery, seasonal baseline, warm start and bad-start
   fallback, the cache counter, `fit_many`). The full suite passes: 62 passed, 1 known
   strict xfail.

## E3 fits that had stopped at the EM cap

404 of the 1,641 E3-B windows (25%) had stopped at 3,000 EM iterations. Refitted with
L-BFGS, their log-likelihood rose by a median of 0.003 (at most 0.10). Their branching
ratios barely moved: mean change −0.0001, 90th percentile of |change| 0.0008, largest
0.005. None moved by more than 0.02. The correlation between old and new branching
ratios over all days is 0.99998. **E3's conclusion is not affected.**

## Where the remaining time goes

Cold W1 now takes about 48 ms a fit: L-BFGS makes about 90 likelihood evaluations,
each a pass over the events. The excitation sums take about 1 ms. A warm read from the
disk cache is limited by Windows itself: each file open costs about 8 to 17 ms, most
likely from antivirus scanning. That is why W1 warm-from-disk reaches only 75x against
the 100x target. In the same process, the memory layer gives 3,200x.
