# mini-hwks

Hawkes-process tools for limit order book research, packaged as the `minihawks`
Python library.

The first phase of the project (6-state exponential Hawkes on Databento BBO-1s
data, residual compensator, XGBoost on top) is written up in
[docs/Project_Hawkes.pdf](docs/Project_Hawkes.pdf) and lives on in
`notebooks/` and `minihawks.bbo`. The current phase is direction 1 of the plan
"From Hawkes project to trading algo": passive quoting in wide-spread stocks,
with an event-level Hawkes model as a toxicity filter. See
[experiments/d1_markout/README.md](experiments/d1_markout/README.md).

## Install

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate elsewhere)
pip install -e ".[dev]"           # library + sklearn/xgboost + pytest
pip install -e ".[notebooks]"     # add this to run the old notebooks
pytest                            # about 20 seconds
```

`-e` (editable) means edits under `src/` take effect without reinstalling.
Nothing needs a compiler: the one piece of `hawkeslib` the project used is
pure Python and is vendored in `src/minihawks/_vendor/hawkeslib`.

## Layout

```
pyproject.toml          package metadata, dependencies and extras
src/minihawks/          (low level first; each layer imports only from those above it)
  base.py               sklearn-style conventions: get_params / set_params / clone / fitted checks
  hawkes/               the engine: _core (pure functions), MultiScaleHawkes estimator, marks
  data/                 Databento loaders (BBO-1s, MBO) -> DataFrames
  book/                 MBO -> top of book, book timeline
  events/               event types and encoders (6 MBO types, 6 BBO states)
  features/             book features (OFI, slopes...) and Hawkes features (intensities, forecasts)
  bbo/                  phase 1 pipeline; bbo/legacy.py is the original code, unchanged
  toxicity/             direction 1: quoter, markouts, scorers, walk-forward study
  synthetic.py          toy market with built-in adverse selection, for testing
  ml.py, analysis.py    phase 1 modelling and exploration helpers
  _vendor/hawkeslib/    pure-Python multivariate exponential Hawkes (MIT, C. Turkmen)
tests/                  42 tests; test_bbo_review.py documents the code review
notebooks/              phase 1 notebooks, trained models and parameter-survey CSVs
experiments/d1_markout/ direction 1 scripts and plan
third_party/            the original hawkeslib-master folder, kept for reference
docs/                   write-up and code review notes
```

### Conventions (borrowed from scikit-learn)

* Constructors only store their arguments. `fit` learns, stores results in
  attributes ending in `_` (`mu_`, `alpha_`), and returns `self`.
* `get_params` / `set_params` / `clone` work on every estimator, including
  nested ones (`scorer.set_params(model__betas=(1.0, 0.1))`).
* Interchangeable parts share method names: encoders `transform`, quoters
  `simulate_fills`, scorers `fit(train_days)` / `score(day, fills)`. Swap one
  for another without touching the rest of the pipeline.

Why a `src/` layout: tests import the *installed* package rather than
whatever is in the working directory, so a missing file or dependency shows
up in tests instead of on someone else's machine.

## Notes

* Raw market data is not in the repo. The phase 1 notebooks expect their
  `dataset_*` folders next to them inside `notebooks/`.
* The phase 1 price-direction models reached about 70% accuracy on short
  horizons out of sample; the write-up explains why that is not tradeable
  after costs.
