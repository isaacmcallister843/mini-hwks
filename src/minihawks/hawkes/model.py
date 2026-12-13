"""``MultiScaleHawkes``: the estimator wrapper around the engine in ``_core``."""
from __future__ import annotations

import numpy as np

from ..base import BaseEstimator, check_is_fitted
from . import _core

__all__ = ["MultiScaleHawkes"]


class MultiScaleHawkes(BaseEstimator):
    r"""Multivariate, marked Hawkes process with a sum-of-exponentials kernel.

    .. math::
        \lambda_i(t) = \mu_i + \sum_{j,k} \alpha_{ijk}\beta_k
                       \sum_{m: c_m = j, t_m < t} w_m e^{-\beta_k (t - t_m)}

    The decay rates ``betas`` are fixed (default: 1 s, 10 s and 100 s
    memories); ``fit`` learns ``mu_`` (D,) and ``alpha_`` (D, D, K) by EM.
    With one beta and unit marks this is the phase 1 fixed-theta model.

    Parameters
    ----------
    n_types : number of event types D.
    betas : decay rates in 1/second.
    max_iter, tol : EM stopping rule (relative log-likelihood change).
    """

    def __init__(self, n_types: int = 6, betas=(1.0, 0.1, 0.01), max_iter: int = 3000,
                 tol: float = 1e-9):
        self.n_types = n_types
        self.betas = betas
        self.max_iter = max_iter
        self.tol = tol

    # ------------------------------------------------------------- fitting
    def fit(self, t, c, T=None, marks=None, verbose=False):
        """Fit on events at times ``t`` (seconds, sorted) of types ``c``.
        ``T`` is the window length (default: last event time). Returns self."""
        t, c, w = _core.validate_events(t, c, marks, self.n_types)
        T = float(t[-1]) if T is None else float(T)
        self.mu_, self.alpha_, self.loglik_, self.n_iter_ = _core.em_fit(
            t, c, w, self.betas, self.n_types, T, max_iter=self.max_iter, tol=self.tol,
            verbose=verbose)
        self.mean_mark_ = float(w.mean())
        self._M_cache = {}
        return self

    @classmethod
    def from_params(cls, mu, alpha, betas, mean_mark=1.0, **kwargs):
        """A 'fitted' model with given parameters (for simulation or known models)."""
        alpha = np.asarray(alpha, float)
        m = cls(n_types=alpha.shape[0], betas=tuple(np.atleast_1d(betas)), **kwargs)
        m.mu_, m.alpha_ = np.asarray(mu, float), alpha
        m.mean_mark_, m.loglik_, m.n_iter_ = float(mean_mark), None, 0
        m._M_cache = {}
        return m

    @property
    def _b(self):
        return np.asarray(self.betas, float)

    # ---------------------------------------------------------- inference
    def score(self, t, c, T=None, marks=None):
        """Log-likelihood of the events under the fitted parameters."""
        check_is_fitted(self, ["mu_", "alpha_"])
        t, c, w = _core.validate_events(t, c, marks, self.n_types)
        T = float(t[-1]) if T is None else float(T)
        return _core.log_likelihood(self.mu_, self.alpha_, self._b, t, c, w, T)

    def states_at(self, t, c, query_times, marks=None, include_equal=False):
        """Excitation state at each query time; strictly causal by default."""
        t, c, w = _core.validate_events(t, c, marks, self.n_types)
        return _core.states_at(t, c, w, self._b, self.n_types, query_times, include_equal)

    def intensity(self, S):
        check_is_fitted(self, ["mu_", "alpha_"])
        return _core.intensity(self.mu_, self.alpha_, self._b, S)

    def expected_counts(self, S, horizon):
        """Expected events per type in the next ``horizon`` seconds, cascade included."""
        check_is_fitted(self, ["mu_", "alpha_"])
        key = float(horizon)
        if key not in self._M_cache:
            self._M_cache[key] = _core.forecast_operator(self.mu_, self.alpha_, self._b,
                                                         self.mean_mark_, key)
        return _core.expected_counts(self.mu_, self.alpha_, self._b, S, self._M_cache[key])

    def branching_matrix(self):
        """n[i, j]: expected direct type-i children of one type-j event (mean mark)."""
        check_is_fitted(self, ["alpha_"])
        return self.alpha_.sum(axis=2) * self.mean_mark_

    def branching_ratio(self):
        """Spectral radius of the branching matrix; below 1 means stationary."""
        return float(np.max(np.abs(np.linalg.eigvals(self.branching_matrix()))))

    def stationary_rates(self):
        """Long-run event rate per type: (I - n)^-1 mu."""
        return np.linalg.solve(np.eye(self.n_types) - self.branching_matrix(), self.mu_)

    def simulate(self, T, marks_sampler=None, random_state=None):
        """Simulate on [0, T]. Returns (t, c, marks)."""
        check_is_fitted(self, ["mu_", "alpha_"])
        return _core.simulate(self.mu_, self.alpha_, self._b, T, marks_sampler, random_state)
