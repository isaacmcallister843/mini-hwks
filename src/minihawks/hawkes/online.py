"""``OnlineHawkes``: parameters that track the last ``1 / gamma`` seconds.

A forgetting factor turns the batch EM into a recursive estimator (online EM
of Cappe and Moulines 2009 on the discounted likelihood). One pass over the
data gives a real-time branching ratio with positivity guaranteed. See
:func:`minihawks.hawkes.core.forgetting_em_pass`.
"""
from __future__ import annotations

import numpy as np

from ..base import BaseEstimator, check_is_fitted
from . import _core
from .model import MultiScaleHawkes

__all__ = ["OnlineHawkes"]


class OnlineHawkes(BaseEstimator):
    """Forgetting-factor EM for the multi-scale Hawkes model.

    Parameters
    ----------
    n_types, betas : as :class:`MultiScaleHawkes`.
    half_life : seconds; ``gamma = log 2 / half_life``.
    baseline : a fitted :class:`SeasonalBaseline` (used as is), or None.
    update_every : update parameters every this many events.
    burn_in : seconds after the first event with no parameter updates.
    init_model : a fitted :class:`MultiScaleHawkes` to start from. The
        statistics are seeded at their steady values for a ``1 / gamma``
        window at that model's training rates, so the first update
        reproduces it. Without it the estimator starts cold.
    record_every : seconds between stored parameter snapshots (for
        :meth:`params_at`); ``partial_fit`` can also take explicit times.
    refit_every, n_iter : if ``refit_every`` is set (seconds), the parameters
        are instead re-estimated every ``refit_every`` seconds by
        ``n_iter`` warm-started EM iterations on the same discounted
        likelihood (:func:`~minihawks.hawkes.core.discounted_em_fit`), using
        events from the last ``window_half_lives`` half-lives. The purely
        recursive update does about one EM iteration per ``1 / gamma``
        seconds, and EM for Hawkes needs many, so it lags a regime change
        (see ``tests/test_baseline_and_online.py``). This mode reacts faster but can
        overshoot, because it reads a jump in the event rate as self-excitation.

    Use ``partial_fit`` chunk by chunk; ``t_start`` begins a new session
    (excitation reset, no exposure for the closed market, statistics kept).
    """

    def __init__(self, n_types: int = 6, betas=(1.0, 0.1, 0.01), half_life: float = 7200.0,
                 baseline=None, update_every: int = 1, burn_in: float = 300.0,
                 init_model=None, record_every: float = 60.0, refit_every=None,
                 n_iter: int = 10, window_half_lives: float = 6.0):
        self.n_types = n_types
        self.betas = betas
        self.half_life = half_life
        self.baseline = baseline
        self.update_every = update_every
        self.burn_in = burn_in
        self.init_model = init_model
        self.record_every = record_every
        self.refit_every = refit_every
        self.n_iter = n_iter
        self.window_half_lives = window_half_lives

    @property
    def gamma(self):
        return np.log(2.0) / self.half_life

    def _init_state(self, t0):
        D, K = self.n_types, len(self.betas)
        g = self.gamma
        m = self.init_model
        st = {"S": np.zeros((D, K)), "t_last": float(t0), "s_last": np.ones(D), "count": 0}
        if m is None:
            st.update(mu=np.full(D, 0.01), alpha=np.full((D, D, K), 0.1 / (D * K)),
                      A=np.zeros(D), Z=np.zeros(D), B=np.zeros((D, D, K)), G=np.zeros((D, K)))
            self.mean_mark_ = 1.0
        else:
            check_is_fitted(m, ["mu_", "alpha_"])
            rates = getattr(m, "mark_rates_", None)
            if rates is None:
                rates = np.maximum(m.stationary_rates(), 0) * m.mean_mark_
            Z = np.full(D, 1.0 / g)
            G = np.repeat(np.asarray(rates, float)[:, None] / g, K, axis=1)
            st.update(mu=np.array(m.mu_, float), alpha=np.array(m.alpha_, float),
                      A=m.mu_ * Z, Z=Z, B=m.alpha_ * G[None], G=G)
            self.mean_mark_ = float(m.mean_mark_)
        self.state_ = st
        self._hist = (np.zeros(0), np.zeros(0, np.int64), np.zeros(0), np.zeros((0, D)))
        self._sessions = [[float(t0), float(t0)]]          # observed [start, end] intervals
        self._next_refit = float(t0) + self.burn_in
        self.burn_until_ = float(t0) + self.burn_in
        self.records_ = []
        self._next_record = float(t0)
        self._session_start = float(t0)

    def partial_fit(self, t, c, marks=None, t_start=None, record_times=None):
        """Process a chunk of events (on one clock, after earlier chunks). Returns self."""
        t, c, w = _core.validate_events(t, c, marks, self.n_types)
        first = not hasattr(self, "state_")
        if first:
            self._init_state(t_start if t_start is not None else (t[0] if len(t) else 0.0))
        elif t_start is not None:
            st = self.state_
            st["S"][:] = 0.0
            st["t_last"] = float(t_start)
            self._session_start = float(t_start)
            self._sessions.append([float(t_start), float(t_start)])
        if not len(t):
            return self
        s_ev = None
        if self.baseline is not None:
            s_ev = self.baseline.factors(t - self._session_start)
            if first or t_start is not None:
                self.state_["s_last"] = self.baseline.factors([0.0])[0]
        if record_times is None:
            rec = np.arange(self._next_record, t[-1] + 1e-9, self.record_every)
            self._next_record = (rec[-1] + self.record_every) if len(rec) else self._next_record
        else:
            rec = np.asarray(record_times, float)
        if self.refit_every is None:
            self.records_ += _core.forgetting_em_pass(
                t, c, w, self.betas, self.gamma, self.state_, s_ev, self.update_every,
                self.burn_until_, rec)
        else:
            self._refit_chunk(t, c, w, s_ev, rec)
        self._n_seen = getattr(self, "_n_seen", 0) + len(t)
        self._w_sum = getattr(self, "_w_sum", 0.0) + float(w.sum())
        self.mean_mark_ = self._w_sum / self._n_seen      # running mean mark of events seen
        return self

    def _Z(self, t_now):
        """Discounted exposure: integral of exp(-gamma (t_now - u)) s_i(u) over observed time."""
        g, D = self.gamma, self.n_types
        Z = np.zeros(D)
        for a, b in self._sessions:
            b = min(b, t_now)
            if b <= a:
                continue
            if self.baseline is None:
                Z += (np.exp(-g * (t_now - b)) - np.exp(-g * (t_now - a))) / g
            else:
                edges = np.unique(np.concatenate([[a, b], a + np.arange(1, self.baseline.n_bins)
                                                  * self.baseline.width]))
                edges = edges[(edges >= a) & (edges <= b)]
                for lo, hi in zip(edges[:-1], edges[1:]):
                    sv = self.baseline.factors([(lo + hi) / 2 - a])[0]
                    Z += sv * (np.exp(-g * (t_now - hi)) - np.exp(-g * (t_now - lo))) / g
        return Z

    def _refit_chunk(self, t, c, w, s_ev, rec):
        D = self.n_types
        s_ev = np.ones((len(t), D)) if s_ev is None else s_ev
        ht, hc, hw, hs = self._hist
        ht, hc = np.concatenate([ht, t]), np.concatenate([hc, c])
        hw, hs = np.concatenate([hw, w]), np.concatenate([hs, s_ev])
        st = self.state_
        W = self.window_half_lives * self.half_life
        refits = np.arange(self._next_refit, t[-1] + 1e-9, self.refit_every)
        events = sorted([(x, 1) for x in refits] + [(x, 0) for x in rec])
        for x, kind in events:
            if kind == 0:
                self.records_.append((x, st["mu"].copy(), st["alpha"].copy()))
                continue
            self._sessions[-1][1] = x
            m = (ht < x) & (ht >= x - W)
            if m.sum() < 2:
                continue
            mu, al = _core.discounted_em_fit(ht[m], hc[m], hw[m], self.betas, D, x, self.gamma,
                                             self._Z(x), st["mu"], st["alpha"], self.n_iter,
                                             s_ev=hs[m][np.arange(m.sum()), hc[m]])
            st["mu"], st["alpha"] = mu, al
        if len(refits):
            self._next_refit = refits[-1] + self.refit_every
        self._sessions[-1][1] = float(t[-1])
        keep = ht >= t[-1] - W
        self._hist = (ht[keep], hc[keep], hw[keep], hs[keep])

    # ---------------------------------------------------------- reading
    @property
    def mu_(self):
        return self.state_["mu"].copy()

    @property
    def alpha_(self):
        return self.state_["alpha"].copy()

    def as_model(self, mu=None, alpha=None) -> MultiScaleHawkes:
        """Current (or given) parameters as a fitted :class:`MultiScaleHawkes`, for
        ``states_at / intensity / expected_counts``."""
        check_is_fitted(self, ["state_"])
        return MultiScaleHawkes.from_params(self.mu_ if mu is None else mu,
                                            self.alpha_ if alpha is None else alpha,
                                            self.betas, mean_mark=self.mean_mark_,
                                            baseline_=self.baseline)

    def branching_matrix(self):
        return self.as_model().branching_matrix()

    def branching_ratio(self):
        return self.as_model().branching_ratio()

    def params_at(self, times):
        """(mu, alpha) in force at each time, from the stored snapshots:
        arrays (Q, D) and (Q, D, D, K)."""
        rt = np.array([r[0] for r in self.records_])
        idx = np.clip(np.searchsorted(rt, np.asarray(times, float), side="right") - 1, 0, len(rt) - 1)
        mus = np.stack([self.records_[i][1] for i in idx])
        als = np.stack([self.records_[i][2] for i in idx])
        return mus, als

    def branching_ratio_path(self, times):
        _, als = self.params_at(times)
        n = als.sum(axis=3) * self.mean_mark_
        return np.array([np.max(np.abs(np.linalg.eigvals(x))) for x in n])
