# Code review of the phase 1 code (December 2026)

Each finding has a test in `tests/test_bbo_review.py`. Tests named
`test_legacy_*` reproduce the bug in `minihawks.bbo.legacy` (the unchanged
original); the other tests check the rewrite in `minihawks.bbo`.

## Bugs

| # | Where | What | Effect |
|---|---|---|---|
| 1 | `hawkes_system` intensities, forecasts, compensator | Infectivity matrix used transposed. hawkeslib fits `A[source, target]`; the intensity of type k needs column k (`sum_j A[j,k] R_j`), the code used row k. | Every Hawkes feature measured "what this state causes" instead of "what causes this state". Example: MU's intensity got weight 0.003 from an ADNM event instead of 0.077. |
| 2 | `update_residuals_delta` | Once the window was full, the residual and a fresh 0.0 were appended twice. | Half the window was zeros, so delta (and every `_comp` feature) was about 2x and noisier. |
| 3 | `update_features` | Seconds with no event reused the intensity from the last event. | Intensities never decayed between events. |
| 4 | `get_feature_frames` | Timestamps attached by position from the end; rows dropped at the end (future targets) were treated as if dropped at the start. Invalid rows added a further shift. | `time_stamp` was 10 rows (seconds) late. Affects day/hour columns only, so small impact on the models. |
| 5 | `BBO_1_preproccess` | `.loc[1:len(df)]` on a filtered index; intended `.iloc[1:]`. | Dropped the end of each day from the parameter survey (how much depended on how many pre-market rows the filter removed). |
| 6 | `BBO_1_preproccess` vs `hawkes_system` | Different priority when both sides' sizes changed (bid won when fitting, ask won when streaming). | Parameters fitted on slightly different event definitions from the ones used for features. |
| 7 | OFI | Ask side used current and previous sizes the wrong way round, and size changes at an unchanged price were ignored. | Not the Cont, Kukanov and Stoikov measure; noisier. |

## Weak spots (changed)

* hawkeslib's fixed-theta EM stops at `reltol=1e-5`. EM converges slowly, so
  this stops early: baseline too low, branching ratio too high. The new EM
  is vectorised (decay sums computed once) and runs to `1e-9`.
* Permutation importance was measured on training data, which rewards
  memorised features. Now measured on held-out days.
* The final classifiers were trained without the undersampling used in CV.
* One pandas row at a time made a day take minutes. The rewrite is
  vectorised (about 200x faster on the test day).
* Expected arrivals ignored the cascade (events triggered by triggered
  events). Now exact, via a matrix exponential.

## Not changed

* The six-state definition itself, and the feature list.
* The notebook still uses `bbo.legacy`, so its outputs match the write-up.
