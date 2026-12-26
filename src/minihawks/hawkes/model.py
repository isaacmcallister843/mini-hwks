"""``MultiScaleHawkes``: the estimator wrapper around the engine in ``_core``."""
from __future__ import annotations

import numpy as np

from ..base import BaseEstimator, check_is_fitted, clone
from . import _core
from .baseline import day_lengths, tau_of

__all__ = ["MultiScaleHawkes"]


class MultiScaleHawkes(BaseEstimator):
    r"""Multivariate, marked Hawkes process with a sum-of-exponentials kernel.

    .. math::
        \lambda_i(t) = \mu_i s_i(\tau(t)) + \sum_{j,k} \alpha_{ijk}\beta_k
                       \sum_{m: c_m = j, t_m < t} w_m e^{-\beta_k (t - t_m)}

    The decay rates ``betas`` are fixed (default: 1 s, 10 s and 100 s
    memories); ``fit`` learns ``mu_`` (D,) and ``alpha_`` (D, D, K) by maximum
    likelihood: L-BFGS-B on the concave fixed-decay likelihood (default) or EM.
    With one beta and unit marks this is the classical exponential Hawkes process.

    Parameters
    ----------
    n_types : number of event types D.
    betas : decay rates in 1/second.
    max_iter, tol : stopping rule. EM: iteration cap and relative log-likelihood
        change. L-BFGS: iteration cap per type and relative function tolerance.
    solver : ``"lbfgs"`` (default) or ``"em"``.
    baseline : ``None`` (constant ``mu``, ``s = 1``) or a
        :class:`~minihawks.hawkes.SeasonalBaseline`, fitted on the same data
        before EM and then held fixed. Methods that need the time of day take
        ``tau`` (seconds since the open); with a constant baseline it is ignored.
    """

    def __init__(self, n_types: int = 6, betas=(1.0, 0.1, 0.01), max_iter: int = 3000,
                 tol: float = 1e-9, baseline=None, solver: str = "lbfgs"):
        self.n_types = n_types
        self.betas = betas
        self.max_iter = max_iter
        self.tol = tol
        self.baseline = baseline
        self.solver = solver

    # ------------------------------------------------------------- fitting
    def _season_terms(self, t, c, T, day_starts):
        if self.baseline_ is None:
            return None, None
        starts = np.array([0.0]) if day_starts is None else np.atleast_1d(np.asarray(day_starts, float))
        s_ev = self.baseline_.factor(c, tau_of(t, starts))
        s_int = self.baseline_.integral(day_lengths(starts, T, self.baseline_.session))
        return s_ev, s_int

    def fit(self, t, c, T=None, marks=None, verbose=False, day_starts=None, init=None,
            R=None, tail=None):
        """Fit on events at times ``t`` (seconds, sorted) of types ``c``.

        ``T`` is the window length (default: last event time). ``day_starts``
        (only used with a seasonal baseline) gives each day's open on the same
        clock, so ``tau`` restarts every day.

        ``init=(mu0, alpha0)``: warm start (e.g. the previous day's fit). If the
        warm start's log-likelihood is below that of the default start, the
        default start is used instead (``warm_used_`` records which).
        ``R`` / ``tail``: precomputed excitation sums and compensator tails
        (see :mod:`minihawks.hawkes.cache`). Returns self."""
        t, c, w = _core.validate_events(t, c, marks, self.n_types)
        T = float(t[-1]) if T is None else float(T)
        self.baseline_ = None
        if self.baseline is not None:
            self.baseline_ = clone(self.baseline).fit(t, c, day_starts=day_starts,
                                                      n_types=self.n_types, T=T)
        s_ev, s_int = self._season_terms(t, c, T, day_starts)
        betas = np.asarray(self.betas, float)
        R = _core.excitation_sums(t, c, w, betas, self.n_types) if R is None else R
        tail = _core.compensator_tail(t, c, w, betas, self.n_types, T) if tail is None else tail
        mu0 = alpha0 = None
        self.warm_used_ = False
        if init is not None:
            mu0, alpha0 = np.maximum(np.asarray(init[0], float), 1e-12), np.maximum(np.asarray(init[1], float), 0)
            ll_warm = _core.log_likelihood(mu0, alpha0, betas, t, c, w, T, R=R, s_ev=s_ev, s_int=s_int, tail=tail)
            D, K = self.n_types, len(betas)
            s_e, s_i = _core._baseline_terms(c, T, D, s_ev, s_int)
            counts = np.bincount(c, minlength=D).astype(float)
            mu_d = np.maximum(counts / s_i * 0.5, 1e-10)
            al_d = np.full((D, D, K), 0.5 / (D * K))
            ll_def = _core.log_likelihood(mu_d, al_d, betas, t, c, w, T, R=R, s_ev=s_ev, s_int=s_int, tail=tail)
            if ll_warm >= ll_def:
                self.warm_used_ = True
            else:
                mu0 = alpha0 = None
        self.mu_, self.alpha_, self.loglik_, self.n_iter_ = self._fitter()(
            t, c, w, betas, self.n_types, T, mu0=mu0, alpha0=alpha0, max_iter=self.max_iter,
            tol=self.tol, verbose=verbose, s_ev=s_ev, s_int=s_int, R=R, tail=tail)
        self.mean_mark_ = float(w.mean())
        if self.baseline_ is None:
            exposure = T
        else:
            starts = np.array([0.0]) if day_starts is None else np.atleast_1d(np.asarray(day_starts, float))
            exposure = float(day_lengths(starts, T, self.baseline_.session).sum())
        self.mark_rates_ = np.bincount(c, weights=w, minlength=self.n_types) / max(exposure, 1e-12)
        self._M_cache = {}
        return self

    def _fitter(self):
        solvers = {"lbfgs": _core.mle_fit, "em": _core.em_fit}
        if self.solver not in solvers:
            raise ValueError(f"unknown solver {self.solver!r}")
        return solvers[self.solver]

    def fit_sequences(self, sequences, verbose=False):
        """Fit one set of parameters to several independent sequences.

        ``sequences`` is a list of dicts with ``t``, ``c`` and optionally ``T``
        and ``marks`` (as in :func:`~minihawks.hawkes.cache.fit_many`), each on
        its own clock starting at 0. Excitation never carries over from one
        sequence to the next. The pooled log-likelihood is the sum of the
        separate ones, so the excitation sums are stacked and the compensator
        terms added. Constant baseline only. Returns self."""
        if self.baseline is not None:
            raise ValueError("fit_sequences supports a constant baseline only")
        if not len(sequences):
            raise ValueError("no sequences given")
        betas, D = self._b, self.n_types
        ts, cs, ws, Rs, tail, exposure = [], [], [], [], 0.0, 0.0
        for seq in sequences:
            t, c, w = _core.validate_events(seq["t"], seq["c"], seq.get("marks"), D)
            T = seq.get("T")
            if T is None:
                if not len(t):
                    raise ValueError("a sequence without events needs an explicit T")
                T = t[-1]
            ts.append(t); cs.append(c); ws.append(w)
            Rs.append(_core.excitation_sums(t, c, w, betas, D))
            tail = tail + _core.compensator_tail(t, c, w, betas, D, float(T))
            exposure += float(T)
        t, c, w = np.concatenate(ts), np.concatenate(cs), np.concatenate(ws)
        if not len(t):
            raise ValueError("the sequences contain no events")
        self.baseline_, self.warm_used_ = None, False
        # R, tail and the total exposure carry all timing information; t itself is not used.
        self.mu_, self.alpha_, self.loglik_, self.n_iter_ = self._fitter()(
            t, c, w, betas, D, exposure, max_iter=self.max_iter, tol=self.tol, verbose=verbose,
            R=np.concatenate(Rs), tail=tail)
        self.mean_mark_ = float(w.mean())
        self.mark_rates_ = np.bincount(c, weights=w, minlength=D) / max(exposure, 1e-12)
        self._M_cache = {}
        return self

    @classmethod
    def from_params(cls, mu, alpha, betas, mean_mark=1.0, baseline_=None, **kwargs):
        """A 'fitted' model with given parameters (for simulation or known models).
        ``baseline_`` is an already-fitted SeasonalBaseline (or None)."""
        alpha = np.asarray(alpha, float)
        m = cls(n_types=alpha.shape[0], betas=tuple(np.atleast_1d(betas)), **kwargs)
        m.mu_, m.alpha_ = np.asarray(mu, float), alpha
        m.mean_mark_, m.loglik_, m.n_iter_ = float(mean_mark), None, 0
        m.baseline_ = baseline_
        m._M_cache = {}
        return m

    @property
    def _b(self):
        return np.asarray(self.betas, float)

    def _bl(self):
        return getattr(self, "baseline_", None)

    def baseline_factors(self, tau, n):
        """s(tau) per query, shape (n, D); ones with a constant baseline or tau=None."""
        bl = self._bl()
        if bl is None or tau is None:
            return np.ones((n, self.n_types))
        return bl.factors(np.broadcast_to(np.asarray(tau, float), (n,)))

    # ---------------------------------------------------------- inference
    def score(self, t, c, T=None, marks=None, day_starts=None):
        """Log-likelihood of the events under the fitted parameters."""
        check_is_fitted(self, ["mu_", "alpha_"])
        t, c, w = _core.validate_events(t, c, marks, self.n_types)
        T = float(t[-1]) if T is None else float(T)
        s_ev, s_int = self._season_terms(t, c, T, day_starts) if self._bl() is not None else (None, None)
        return _core.log_likelihood(self.mu_, self.alpha_, self._b, t, c, w, T,
                                    s_ev=s_ev, s_int=s_int)

    def states_at(self, t, c, query_times, marks=None, include_equal=False):
        """Excitation state at each query time; strictly causal by default."""
        t, c, w = _core.validate_events(t, c, marks, self.n_types)
        return _core.states_at(t, c, w, self._b, self.n_types, query_times, include_equal)

    def background(self, tau=None, n=None):
        """``mu * s(tau)``: (D,) or (n, D)."""
        check_is_fitted(self, ["mu_"])
        if tau is None:
            return self.mu_ if n is None else np.broadcast_to(self.mu_, (n, self.n_types))
        tau = np.atleast_1d(np.asarray(tau, float))
        return self.mu_ * self.baseline_factors(tau, len(tau))

    def intensity(self, S, tau=None):
        """lambda from state(s) S (..., D, K). ``tau`` (seconds since the open,
        scalar or one per state) selects the seasonal factor."""
        check_is_fitted(self, ["mu_", "alpha_"])
        S = np.asarray(S, float)
        exc = np.einsum("ijk,...jk->...i", self.alpha_ * self._b, S)
        if tau is None or self._bl() is None:
            return self.mu_ + exc
        n = 1 if S.ndim == 2 else S.shape[0]
        mu = self.mu_ * self.baseline_factors(tau, n)
        return exc + (mu[0] if S.ndim == 2 else mu)

    def _operator(self, horizon, b=None):
        key = (float(horizon), b)
        if key not in self._M_cache:
            mu = self.mu_ if b is None else self.mu_ * self._bl().s_[:, b]
            self._M_cache[key] = _core.forecast_operator(mu, self.alpha_, self._b,
                                                         self.mean_mark_, float(horizon))
        return self._M_cache[key]

    def expected_counts(self, S, horizon, tau=None):
        """Expected events per type in the next ``horizon`` seconds, cascade included.
        With a seasonal baseline and ``tau`` given, uses the current bin's ``s``."""
        check_is_fitted(self, ["mu_", "alpha_"])
        if tau is None or self._bl() is None:
            return _core.expected_counts(self.mu_, self.alpha_, self._b, S, self._operator(horizon))
        S = np.asarray(S, float)
        single = S.ndim == 2
        S3 = S[None] if single else S
        bins = self._bl().bin_of(np.broadcast_to(np.asarray(tau, float), (len(S3),)))
        out = np.zeros((len(S3), self.n_types))
        for b in np.unique(bins):
            ix = bins == b
            out[ix] = _core.expected_counts(self.mu_, self.alpha_, self._b, S3[ix],
                                            self._operator(horizon, int(b)))
        return out[0] if single else out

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
        """Simulate on [0, T] (one session from the open if seasonal). Returns (t, c, marks)."""
        check_is_fitted(self, ["mu_", "alpha_"])
        bl = self._bl()
        if bl is None:
            return _core.simulate(self.mu_, self.alpha_, self._b, T, marks_sampler, random_state)
        return _core.simulate(self.mu_, self.alpha_, self._b, T, marks_sampler, random_state,
                              baseline_fn=lambda x: bl.factors([x])[0], s_max=bl.max())
