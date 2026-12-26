# mini-hwks

Multivariate Hawkes processes in Python: simulate, fit, check and forecast. The package is called
`minihawks`.

A Hawkes process models events that trigger more events, such as orders in a market or aftershocks
of an earthquake. Each event raises the rate of later events for a while, and the extra rate then
fades away.

![Fitted intensity, excitation kernels and residual check](docs/img/simulate_and_fit.png)

*Output of [`examples/simulate_and_fit.py`](examples/simulate_and_fit.py): a simulated two-type
process, the fitted model against the true one, and a goodness-of-fit check.*

## The model

There are $D$ event types. The rate of type $i$ at time $t$ is

$$
\lambda_i(t) = \mu_i\, s_i(t) + \sum_{j=1}^{D}\sum_{k=1}^{K} \alpha_{ijk}\,\beta_k
\sum_{m:\ c_m = j,\ t_m < t} w_m\, e^{-\beta_k (t - t_m)}
$$

| Symbol | Meaning |
|---|---|
| $\mu_i$ | background rate of type $i$ |
| $s_i(t)$ | optional time-of-day profile with mean 1 |
| $\beta_k$ | decay rates, chosen by you. Several of them give the model several memory lengths |
| $\alpha_{ijk}$ | expected number of type-$i$ events directly triggered by one type-$j$ event with mark 1, through scale $k$ |
| $w_m$ | optional mark of event $m$, for example its size |

The first index of $\alpha$ is the event being triggered, and the second is the event that triggers it.
The **branching ratio** is the largest eigenvalue modulus of
$n_{ij} = \bar w \sum_k \alpha_{ijk}$, where $\bar w$ is the mean mark. Below 1, the process is
stationary.

## Install

```bash
git clone https://github.com/isaacmcallister843/mini-hwks.git
cd mini-hwks
pip install -e ".[speed]"     # "speed" adds Numba; without it everything still works, more slowly
```

Python 3.10 or later. No compiler is needed.

## Quick start

```python
import numpy as np
from minihawks import MultiScaleHawkes

# alpha[target, source, scale]
alpha = np.zeros((2, 2, 2))
alpha[0, 0] = [0.30, 0.20]
alpha[1, 0] = [0.05, 0.25]
alpha[1, 1] = [0.20, 0.10]
true = MultiScaleHawkes.from_params(mu=[0.10, 0.08], alpha=alpha, betas=(2.0, 0.1))
t, c, _ = true.simulate(T=20_000, random_state=1)      # event times and types

model = MultiScaleHawkes(n_types=2, betas=(2.0, 0.1)).fit(t, c, T=20_000)
model.mu_, model.alpha_          # fitted parameters
model.branching_ratio()          # about 0.51 (true value 0.50)
model.score(t, c, T=20_000)      # log-likelihood

S = model.states_at(t, c, [500.0, 501.0])     # uses only events before each time
model.intensity(S)                            # rate of each type at those times
model.expected_counts(S, horizon=5.0)         # expected events in the next 5 seconds
```

## What is included

| Tool | What it does |
|---|---|
| `MultiScaleHawkes` | The model. `fit` maximises the exact likelihood with L-BFGS (`solver="em"` for EM). `simulate` uses Ogata thinning. `expected_counts` includes events triggered by triggered events |
| `MultiScaleHawkes.fit_sequences` | One set of parameters from several independent sequences, such as many stocks or many days |
| `SeasonalBaseline` | A time-of-day profile for the background rate. Without it, busy periods look like self-excitation and inflate the branching ratio |
| `OnlineHawkes` | Parameters that follow recent data, updated event by event with a forgetting factor |
| `LogSizeMarks`, `UnitMarks` | Turn event sizes into marks |
| `rescaled_intervals`, `residual_deltas` | Goodness of fit from the time-rescaling theorem |
| `HawkesFeatures` | A table of intensities and forecasts at chosen times |
| `hawkes.cache` | Stores fits on disk, and fits many days in parallel (`fit_many`) |
| `hawkes.core` | The functions underneath, on plain numpy arrays |
| `orderbook` | Turns [Databento](https://databento.com) order book files into typed events |

Models follow scikit-learn conventions: constructors only store settings, `fit` returns `self`, and
fitted values end in an underscore.

### Order book events

```python
from minihawks import LogSizeMarks, MultiScaleHawkes
from minihawks.orderbook import MBOEventEncoder, load_mbo_csv, reconstruct_top_of_book

book = reconstruct_top_of_book(load_mbo_csv("day.mbo.csv.zst"))
events = MBOEventEncoder().fit_transform(book)       # market orders, limit orders, cancels; both sides
t = (events["ts"] - events["ts"].iloc[0]).to_numpy() / 1e9
marks = LogSizeMarks().fit_transform(events["size"])
model = MultiScaleHawkes(n_types=6).fit(t, events["etype"].to_numpy(), marks=marks)
```

`bbo1s_events` does the same for one-second top-of-book snapshots. No market data is included here.

## How it works

* **Fitting.** With the decays fixed, the log-likelihood is concave in $(\mu, \alpha)$ and splits by
  target type, so each type is a small convex problem with an analytic gradient. EM reaches the same
  optimum but slowly. On 47,000 simulated events with 5 types and 3 decays, L-BFGS took 0.9 s with
  Numba, and EM took 95 s without it.
* **Speed.** Exponential kernels need one pass over the events, not a sum over all pairs.
* **Forecasts.** Expected counts solve a linear ODE through a matrix exponential, so there is no
  simulation noise.

## Limits

* The decays `betas` are not estimated. Choose them to cover the time scales you care about, and
  compare choices by log-likelihood on held-out data.
* All excitation is positive. Events cannot make other events less likely.
* `OnlineHawkes` lags sudden changes. In one test the true branching ratio jumped from 0.3 to 0.6,
  and an hour later the estimate had reached about 0.5. The test suite records this as an expected
  failure.
* `fit_sequences` and `rescaled_intervals` support a constant background rate only.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests check the code against brute-force formulas, numerical integration, simulation, and a
separate implementation (hawkeslib). They take under a minute.

## Background

This began as a project on predicting short-term price moves, written up in
[docs/Project_Hawkes.pdf](docs/Project_Hawkes.pdf) (November 2025). The write-up is good background on
the theory, but its results came from earlier code with errors that are fixed here. The main one was
that the excitation matrix was used transposed, so features measured what an event causes instead
of what causes it. Treat the numbers in the write-up with caution.

Later trading experiments built on these models did not find a usable edge, and that code is not part
of this package.

## Credits

`tests/reference/hawkeslib` contains two files adapted from
[hawkeslib](https://github.com/canerturkmen/hawkeslib) by Caner Turkmen, under the MIT licence
included in that folder.
