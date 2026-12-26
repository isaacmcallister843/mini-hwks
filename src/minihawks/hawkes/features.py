"""Features from a fitted Hawkes model, evaluated at arbitrary times.

Works with any model exposing ``n_types, betas, mu_, alpha_`` and the
``states_at / intensity / expected_counts`` methods (``MultiScaleHawkes``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import BaseEstimator, check_is_fitted
from . import _core as core

__all__ = ["rescaled_intervals", "residual_deltas", "HawkesFeatures"]


def rescaled_intervals(model, t, c, marks=None):
    r"""Goodness-of-fit residuals: for each type, :math:`\int \lambda_k` between
    consecutive type-``k`` events (a list of D arrays).

    By the time-rescaling theorem these are independent Exp(1) draws if the model
    is right, so compare them with an exponential (a Q-Q plot, say). Constant
    baseline only.
    """
    if getattr(model, "baseline_", None) is not None:
        raise ValueError("rescaled_intervals supports a constant baseline only")
    t, c, w = core.validate_events(t, c, marks, model.n_types)
    D, b = model.n_types, np.asarray(model.betas, float)
    if not len(t):
        return [np.zeros(0) for _ in range(D)]
    R_post = core.excitation_sums(t, c, w, b, D)[:-1]          # just before event n-1 ...
    R_post[np.arange(len(R_post)), c[:-1]] += w[:-1, None]     # ... and just after it
    dt = np.diff(t)
    decay = 1 - np.exp(-np.outer(dt, b))                       # (N-1, K)
    inc = model.mu_[None] * dt[:, None] + np.einsum("ijk,njk,nk->ni", model.alpha_, R_post, decay)
    cum = np.vstack([np.zeros(D), np.cumsum(inc, axis=0)])     # Lambda(t_n) - Lambda(t_0)
    return [np.diff(cum[c == k, k]) for k in range(D)]


def residual_deltas(model, t, c, window=15, marks=None):
    """Residual compensator after each event: array (N, D).

    ``delta_k = 1 / mean(last window values of rescaled_intervals)`` for type k.
    It is near 1 when the model fits, above 1 when events come faster than the
    model expects, and rescales the intensity to what has actually been
    happening. NaN until a type has ``window`` completed intervals; then carried
    forward.
    """
    c = np.asarray(c, dtype=np.int64)
    delta = np.full((len(c), model.n_types), np.nan)
    for k, gaps in enumerate(rescaled_intervals(model, t, c, marks)):
        if len(gaps) < window:
            continue
        mean = pd.Series(gaps).rolling(window).mean().to_numpy()
        delta[np.flatnonzero(c == k)[1:], k] = np.where(mean > 0, 1.0 / mean, np.nan)
    return pd.DataFrame(delta).ffill().to_numpy()


class HawkesFeatures(BaseEstimator):
    """Intensities, forecasts and residual-compensated versions at query times.

    ``fit`` only checks the model; it is not refitted. ``transform(t, c,
    query_times)`` returns a frame with, per type name ``s``:
    ``lam_s, lam_comp_s, exp_arrivals_h_s, exp_arrivals_h_comp_s``.

    ``include_equal=True`` counts events at exactly the query time (the state
    right after them). Use False for anything that must be decided *before* an event.
    """

    def __init__(self, model=None, type_names=None, horizon: float = 5.0,
                 residual_window: int = 15, include_equal: bool = True):
        self.model = model
        self.type_names = type_names
        self.horizon = horizon
        self.residual_window = residual_window
        self.include_equal = include_equal

    def fit(self, *args, **kwargs):
        check_is_fitted(self.model, ["mu_", "alpha_"])
        self.type_names_ = list(self.type_names or range(self.model.n_types))
        return self

    def transform(self, t, c, query_times, marks=None):
        check_is_fitted(self, ["type_names_"])
        m = self.model
        q = np.asarray(query_times, float)
        D = m.n_types
        if len(t) >= 2:
            S = m.states_at(t, c, q, marks=marks, include_equal=self.include_equal)
            lam = m.intensity(S)
            exp_h = m.expected_counts(S, self.horizon)
            d_ev = residual_deltas(m, t, c, self.residual_window, marks)
            pos = np.searchsorted(t, q, side="right" if self.include_equal else "left") - 1
            delta = np.where(pos[:, None] >= 0, d_ev[np.maximum(pos, 0)], np.nan)
        else:
            lam = exp_h = delta = np.full((len(q), D), np.nan)
        out = {}
        for name, arr in [("lam", lam), ("lam_comp", lam * delta), ("exp_arrivals_h", exp_h),
                          ("exp_arrivals_h_comp", exp_h * delta)]:
            for k, s in enumerate(self.type_names_):
                out[f"{name}_{s}"] = arr[:, k]
        return pd.DataFrame(out)
