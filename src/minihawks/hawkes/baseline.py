"""Time-of-day baseline: ``mu_i(t) = mu_i * s_i(tau(t))``.

``tau`` is seconds since the session open and ``s_i`` is piecewise constant on
``n_bins`` equal bins, normalised so that its average over the session is 1.
Activity is busy at the open and close and quiet at lunch; with a constant
baseline that seasonality is absorbed by the excitation term and inflates the
branching ratio. See ``docs/experiments/00_shared_components.md`` section A.
"""
from __future__ import annotations

import numpy as np

from ..base import BaseEstimator, check_is_fitted

__all__ = ["SeasonalBaseline", "tau_of", "day_lengths"]


def tau_of(t, day_starts):
    """Seconds since the start of each event's own day (days on one clock)."""
    t = np.asarray(t, float)
    starts = np.atleast_1d(np.asarray(day_starts, float))
    k = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, len(starts) - 1)
    return t - starts[k]


def day_lengths(day_starts, T, session):
    """Observed length of each day: up to the next day's start or ``T``, capped at ``session``."""
    starts = np.atleast_1d(np.asarray(day_starts, float))
    ends = np.append(starts[1:], float(T))
    return np.clip(ends - starts, 0.0, session)


class SeasonalBaseline(BaseEstimator):
    """Piecewise-constant intraday profile per event type.

    ``fit``: ``s_i[b]`` = (type-i rate in bin b) / (type-i rate over the
    session), shrunk toward 1 with weight ``n0 / (n0 + count)``, then
    normalised to mean 1 over the bins.
    """

    def __init__(self, n_bins: int = 13, session: float = 23400.0, n0: float = 50.0):
        self.n_bins = n_bins
        self.session = session
        self.n0 = n0

    @property
    def width(self):
        return self.session / self.n_bins

    def bin_of(self, tau):
        return np.clip((np.asarray(tau, float) // self.width).astype(np.int64), 0, self.n_bins - 1)

    def exposure(self, lengths):
        """Seconds observed in each bin, summed over days of the given lengths: (B,)."""
        edges = np.arange(self.n_bins + 1) * self.width
        L = np.atleast_1d(np.asarray(lengths, float))[:, None]
        return np.clip(np.minimum(L, edges[1:]) - edges[:-1], 0.0, None).sum(axis=0)

    def fit(self, t, c, day_starts=None, n_types=None, T=None):
        t = np.asarray(t, float)
        c = np.asarray(c, np.int64)
        D = int(n_types if n_types is not None else c.max() + 1)
        starts = np.array([0.0]) if day_starts is None else np.atleast_1d(np.asarray(day_starts, float))
        T = float(t[-1]) if T is None else float(T)
        expo = self.exposure(day_lengths(starts, T, self.session))
        b = self.bin_of(tau_of(t, starts))
        counts = np.zeros((D, self.n_bins))
        np.add.at(counts, (c, b), 1.0)
        rate_b = counts / np.maximum(expo, 1e-12)
        rate = counts.sum(axis=1, keepdims=True) / max(expo.sum(), 1e-12)
        raw = np.where(rate > 0, rate_b / np.maximum(rate, 1e-300), 1.0)
        wt = self.n0 / (self.n0 + counts)
        s = (1 - wt) * raw + wt
        s = np.where(expo[None] > 0, s, 1.0)
        self.s_ = s / s.mean(axis=1, keepdims=True)
        self.counts_ = counts
        return self

    def factors(self, tau):
        """s for every type at each tau: (Q, D)."""
        check_is_fitted(self, ["s_"])
        return self.s_[:, self.bin_of(tau)].T

    def factor(self, i, tau):
        """s_i(tau) (``i`` and ``tau`` broadcast)."""
        check_is_fitted(self, ["s_"])
        return self.s_[np.asarray(i, np.int64), self.bin_of(tau)]

    def integral(self, lengths):
        """Integral of s_i over days of the given lengths (each from tau = 0): (D,)."""
        check_is_fitted(self, ["s_"])
        return self.s_ @ self.exposure(lengths)

    def max(self):
        check_is_fitted(self, ["s_"])
        return self.s_.max(axis=1)
