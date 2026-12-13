r"""Low-level Hawkes engine: pure functions on numpy arrays.

Everything here is stateless and parameter-explicit, so it can be tested
against brute-force formulas and reused by any estimator. Conventions:

* ``D`` event types, ``K`` exponential time scales with fixed rates ``betas``.
* ``alpha[i, j, k]``: expected number of type-``i`` events triggered by one
  unit-mark type-``j`` event through scale ``k`` (target first, source second).
  hawkeslib's ``A[source, target]`` is ``alpha[:, :, 0].T``.
* ``S[..., j, k] = sum_{m: c_m=j} w_m exp(-beta_k (t - t_m))``: the decayed
  excitation sums ("state"). Intensity is
  ``lambda_i = mu_i + sum_{j,k} alpha_ijk beta_k S_jk``.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

__all__ = ["validate_events", "excitation_sums", "states_at", "intensity",
           "compensator_tail", "log_likelihood", "em_fit", "forecast_operator",
           "expected_counts", "simulate"]

TINY = 1e-300


def validate_events(t, c, marks=None, n_types=None):
    """Return float times, int types and float marks; check sorting and ranges."""
    t = np.asarray(t, dtype=float)
    c = np.asarray(c, dtype=np.int64)
    if t.ndim != 1 or t.shape != c.shape:
        raise ValueError("t and c must be 1-d arrays of the same length")
    if len(t) and np.any(np.diff(t) < 0):
        raise ValueError("event times must be sorted")
    if len(c) and (c.min() < 0 or (n_types is not None and c.max() >= n_types)):
        raise ValueError("event types must lie in 0..n_types-1")
    w = np.ones_like(t) if marks is None else np.asarray(marks, dtype=float)
    if w.shape != t.shape:
        raise ValueError("marks must have the same length as t")
    return t, c, w


def excitation_sums(t, c, w, betas, n_types):
    """S just *before* each event: array (N, D, K). One linear pass (the recursion
    S(t_n-) = exp(-beta dt) (S(t_{n-1}-) + w_{n-1} e_{c_{n-1}}))."""
    betas = np.asarray(betas, float)
    N, K = len(t), len(betas)
    R = np.zeros((N, n_types, K))
    state = np.zeros((n_types, K))
    prev = t[0] if N else 0.0
    for n in range(N):
        state *= np.exp(-betas * (t[n] - prev))
        R[n] = state
        state[c[n]] += w[n]
        prev = t[n]
    return R


def states_at(t, c, w, betas, n_types, query_times, include_equal=False):
    """S at arbitrary query times, shape (Q, D, K).

    By default only events strictly before each query count (causal: what you
    knew just before ``q``). ``include_equal=True`` also counts events at
    exactly ``q`` (the state just after them).
    """
    betas = np.asarray(betas, float)
    q = np.asarray(query_times, float)
    order = np.argsort(q, kind="stable")
    out = np.zeros((len(q), n_types, len(betas)))
    state = np.zeros((n_types, len(betas)))
    last = t[0] if len(t) else 0.0
    n = 0
    for qi in order:
        while n < len(t) and (t[n] < q[qi] or (include_equal and t[n] == q[qi])):
            state *= np.exp(-betas * (t[n] - last))
            state[c[n]] += w[n]
            last = t[n]
            n += 1
        out[qi] = state * np.exp(-betas * max(q[qi] - last, 0.0))
    return out


def intensity(mu, alpha, betas, S):
    """lambda(t) from state(s) S of shape (..., D, K). Returns (..., D)."""
    return mu + np.einsum("ijk,...jk->...i", alpha * np.asarray(betas, float), S)


def compensator_tail(t, c, w, betas, n_types, T):
    """sum_m w_m (1 - exp(-beta_k (T - t_m))) per source type and scale: (D, K).
    Multiply by alpha and sum to get the excitation part of the compensator on [0, T]."""
    tail = 1.0 - np.exp(-np.outer(T - t, np.asarray(betas, float)))
    out = np.zeros((n_types, len(betas)))
    np.add.at(out, c, w[:, None] * tail)
    return out


def log_likelihood(mu, alpha, betas, t, c, w, T, R=None):
    """Exact log-likelihood on [0, T]: sum log lambda_{c_n}(t_n) - integral of total intensity."""
    D = len(mu)
    R = excitation_sums(t, c, w, betas, D) if R is None else R
    lam = mu[c] + np.einsum("njk,njk->n", alpha[c], R * betas)
    tail = compensator_tail(t, c, w, betas, D, T)
    return float(np.log(np.maximum(lam, TINY)).sum() - mu.sum() * T
                 - np.einsum("ijk,jk->", alpha, tail))


def em_fit(t, c, w, betas, n_types, T, mu0=None, alpha0=None, max_iter=3000, tol=1e-9,
           verbose=False):
    """Maximum-likelihood mu and alpha by EM with the decays fixed.

    The excitation sums do not depend on parameters, so they are computed once;
    each iteration is then vectorised. Returns (mu, alpha, loglik, n_iter).

    EM converges slowly near the optimum, so ``tol`` (relative change in
    log-likelihood) must be tight: at 1e-6 the baseline comes out too low and
    the branching ratio too high.
    """
    betas = np.asarray(betas, float)
    D, K = n_types, len(betas)
    Rb = excitation_sums(t, c, w, betas, D) * betas
    tail = compensator_tail(t, c, w, betas, D, T)
    type_idx = [np.flatnonzero(c == i) for i in range(D)]
    counts = np.array([len(ix) for ix in type_idx], float)
    mu = np.maximum(counts / T * 0.5, 1e-10) if mu0 is None else np.array(mu0, float)
    alpha = np.full((D, D, K), 0.5 / (D * K)) if alpha0 is None else np.array(alpha0, float)
    ll_old, ll = -np.inf, -np.inf
    it = 0
    for it in range(1, max_iter + 1):
        lam = np.maximum(mu[c] + np.einsum("njk,njk->n", alpha[c], Rb), TINY)
        ll = np.log(lam).sum() - mu.sum() * T - np.einsum("ijk,jk->", alpha, tail)
        p_bg = mu[c] / lam                               # P(event n is background)
        p_trig = alpha[c] * Rb / lam[:, None, None]      # P(event n triggered by type j, scale k)
        mu = np.maximum(np.bincount(c, weights=p_bg, minlength=D) / T, 1e-12)
        S = np.stack([p_trig[ix].sum(axis=0) for ix in type_idx])
        alpha = np.where(tail[None] > 0, S / np.maximum(tail[None], TINY), 0.0)
        if verbose and it % 100 == 0:
            print(f"iter {it}: loglik {ll:.4f}")
        if np.isfinite(ll_old) and abs(ll - ll_old) <= tol * abs(ll_old):
            break
        ll_old = ll
    return mu, alpha, float(ll), it


def forecast_operator(mu, alpha, betas, mean_mark, horizon):
    r"""Matrix exponential that maps the excitation now to expected counts over ``horizon``.

    In expectation, the part of :math:`\lambda_i` due to scale :math:`k`,
    :math:`E_{ik}`, obeys the linear ODE
    :math:`\dot E_{ik} = -\beta_k E_{ik} + \beta_k \bar w \sum_j \alpha_{ijk}\lambda_j`.
    Stacking ``[vec(E), cumulative counts, 1]`` turns it into
    :math:`\dot y = A y`, solved by :math:`y(h) = e^{Ah} y(0)`. Computing
    :math:`e^{Ah}` once lets :func:`expected_counts` handle any number of states.
    """
    D, K = alpha.shape[0], alpha.shape[2]
    B = np.asarray(betas, float)
    n = D * K
    A = np.zeros((n + D + 1, n + D + 1))
    for i in range(D):
        for k in range(K):
            r = i * K + k
            A[r, r] -= B[k]
            for j in range(D):
                coeff = B[k] * mean_mark * alpha[i, j, k]
                A[r, j * K:(j + 1) * K] += coeff
                A[r, -1] += coeff * mu[j]
        A[n + i, i * K:(i + 1) * K] = 1.0
        A[n + i, -1] = mu[i]
    return expm(A * horizon)


def expected_counts(mu, alpha, betas, S, M):
    """Expected events per type over the operator's horizon, from state(s) S.
    ``M`` comes from :func:`forecast_operator`. S is (D, K) or (Q, D, K)."""
    D, K = alpha.shape[0], alpha.shape[2]
    S = np.asarray(S, float)
    single = S.ndim == 2
    S = S[None] if single else S
    E0 = np.einsum("ijk,qjk->qik", alpha * np.asarray(betas, float), S)
    y0 = np.concatenate([E0.reshape(len(S), D * K), np.zeros((len(S), D)),
                         np.ones((len(S), 1))], axis=1)
    out = (y0 @ M.T)[:, D * K:D * K + D]
    return out[0] if single else out


def simulate(mu, alpha, betas, T, marks_sampler=None, rng=None):
    """Ogata thinning on [0, T]. Between events the intensity only decays, so
    the intensity just after the last event is a valid upper bound."""
    rng = np.random.default_rng(rng)
    betas = np.asarray(betas, float)
    D = len(mu)
    ab = alpha * betas
    state = np.zeros((D, len(betas)))
    t, ts, cs, ws = 0.0, [], [], []
    while True:
        lam_bar = (mu + np.einsum("ijk,jk->i", ab, state)).sum()
        dt = rng.exponential(1.0 / lam_bar)
        t += dt
        if t > T:
            break
        state *= np.exp(-betas * dt)
        lam = mu + np.einsum("ijk,jk->i", ab, state)
        if rng.random() * lam_bar <= lam.sum():
            ci = rng.choice(D, p=lam / lam.sum())
            wi = 1.0 if marks_sampler is None else float(marks_sampler(rng))
            state[ci] += wi
            ts.append(t); cs.append(ci); ws.append(wi)
    return np.array(ts), np.array(cs, dtype=np.int64), np.array(ws)
