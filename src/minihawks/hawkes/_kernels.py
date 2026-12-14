r"""Compiled per-event recursions for the Hawkes engine.

The three loops of :mod:`minihawks.hawkes._core` that step through events one at
a time (excitation sums before each event, states at query times, the online
forgetting EM pass) are compiled with Numba when it is importable. Without
Numba, :func:`excitation_sums_blocked` replaces the first loop by one
``cumsum`` per block of events; the other two fall back to the original Python
loops in ``_core``.

``HAVE_NUMBA`` says which path is in use.
"""
from __future__ import annotations

import numpy as np

try:  # pragma: no cover - depends on the machine
    from numba import njit
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False

TINY = 1e-300

if HAVE_NUMBA:
    @njit(cache=True, fastmath=False)
    def excitation_sums_nb(t, c, w, betas, n_types):
        N, K = t.shape[0], betas.shape[0]
        R = np.zeros((N, n_types, K))
        state = np.zeros((n_types, K))
        prev = t[0] if N > 0 else 0.0
        for n in range(N):
            dt = t[n] - prev
            for k in range(K):
                e = np.exp(-betas[k] * dt)
                for j in range(n_types):
                    state[j, k] *= e
                    R[n, j, k] = state[j, k]
            for k in range(K):
                state[c[n], k] += w[n]
            prev = t[n]
        return R

    @njit(cache=True, fastmath=False)
    def states_at_nb(t, c, w, betas, n_types, q, order, include_equal):
        N, K = t.shape[0], betas.shape[0]
        out = np.zeros((q.shape[0], n_types, K))
        state = np.zeros((n_types, K))
        last = t[0] if N > 0 else 0.0
        n = 0
        for ii in range(order.shape[0]):
            qi = order[ii]
            while n < N and (t[n] < q[qi] or (include_equal and t[n] == q[qi])):
                dt = t[n] - last
                for k in range(K):
                    e = np.exp(-betas[k] * dt)
                    for j in range(n_types):
                        state[j, k] *= e
                for k in range(K):
                    state[c[n], k] += w[n]
                last = t[n]
                n += 1
            gap = q[qi] - last
            if gap < 0.0:
                gap = 0.0
            for k in range(K):
                e = np.exp(-betas[k] * gap)
                for j in range(n_types):
                    out[qi, j, k] = state[j, k] * e
        return out

    @njit(cache=True, fastmath=False)
    def forgetting_pass_nb(t, c, w, betas, gamma, mu, alpha, S, A, Z, B, G, t_last, s_last,
                           count, s_ev, has_s, update_every, burn_until, rec,
                           rec_mu, rec_alpha):
        """In-place online EM over events; returns (t_last, count, n_records)."""
        D, K = mu.shape[0], betas.shape[0]
        r = 0
        n_rec = rec.shape[0]
        bmg = betas - gamma
        eb = np.empty(K)
        trig = np.empty((D, K))
        for n in range(t.shape[0]):
            tn = t[n]
            while r < n_rec and rec[r] <= tn:
                rec_mu[r] = mu
                rec_alpha[r] = alpha
                r += 1
            d = tn - t_last
            if d > 0:
                eg = np.exp(-gamma * d)
                for k in range(K):
                    eb[k] = np.exp(-betas[k] * d)
                for j in range(D):
                    for k in range(K):
                        G[j, k] = G[j, k] * eg + betas[k] * S[j, k] * ((eg - eb[k]) / bmg[k])
                for i in range(D):
                    Z[i] = Z[i] * eg + s_last[i] * ((1.0 - eg) / gamma)
                    A[i] *= eg
                for i in range(D):
                    for j in range(D):
                        for k in range(K):
                            B[i, j, k] *= eg
                for j in range(D):
                    for k in range(K):
                        S[j, k] *= eb[k]
            i = c[n]
            tot = 0.0
            for j in range(D):
                for k in range(K):
                    trig[j, k] = alpha[i, j, k] * betas[k] * S[j, k]
                    tot += trig[j, k]
            s_ni = s_ev[n, i] if has_s else 1.0
            bg = mu[i] * s_ni
            lam = bg + tot
            if lam < TINY:
                lam = TINY
            A[i] += bg / lam
            for j in range(D):
                for k in range(K):
                    B[i, j, k] += trig[j, k] / lam
            for k in range(K):
                S[i, k] += w[n]
            t_last = tn
            if has_s:
                for j in range(D):
                    s_last[j] = s_ev[n, j]
            else:
                for j in range(D):
                    s_last[j] = 1.0
            count += 1
            if tn >= burn_until and count % update_every == 0:
                for j in range(D):
                    mu[j] = A[j] / Z[j] if Z[j] > TINY else 0.0
                for j in range(D):
                    for k in range(K):
                        pos = G[j, k] > TINY
                        for ii in range(D):
                            alpha[ii, j, k] = B[ii, j, k] / G[j, k] if pos else 0.0
        while r < n_rec:
            rec_mu[r] = mu
            rec_alpha[r] = alpha
            r += 1
        return t_last, count, r


def excitation_sums_blocked(t, c, w, betas, n_types, max_exponent=500.0):
    r"""Numpy-only excitation sums just before each event, (N, D, K).

    For source type ``j`` and scale ``k`` within a block starting at event ``b``:
    :math:`S_n = e^{-\beta (t_n - t_b)}\big(S_b + \sum_{b\le m<n} a_m e^{\beta (t_m - t_b)}\big)`,
    with :math:`a_m = w_m 1[c_m = j]`. Blocks are cut so that
    :math:`\beta (t_{end} - t_b) \le` ``max_exponent`` (no overflow); the loop
    runs over blocks and scales, not events.
    """
    t = np.asarray(t, float)
    betas = np.asarray(betas, float)
    N, K = len(t), len(betas)
    R = np.zeros((N, n_types, K))
    if N == 0:
        return R
    A = np.zeros((N, n_types))
    A[np.arange(N), c] = w
    for k, b in enumerate(betas):
        state = np.zeros(n_types)               # S just before event `start`
        start = 0
        while start < N:
            tb = t[start]
            end = int(np.searchsorted(t, tb + max_exponent / b, side="right"))
            end = max(end, start + 1)
            x = t[start:end] - tb
            grow = np.exp(b * x)                 # <= e^500
            # S_n (before n) = e^{-b x_n} (state + sum_{m<n} a_m e^{b x_m})
            cs = np.cumsum(A[start:end] * grow[:, None], axis=0)
            excl = np.vstack([np.zeros((1, n_types)), cs[:-1]])
            R[start:end, :, k] = np.exp(-b * x)[:, None] * (state[None, :] + excl)
            # state just before the next block's first event
            if end < N:
                state = np.exp(-b * (t[end] - tb)) * (state + cs[-1])
            start = end
    return R
