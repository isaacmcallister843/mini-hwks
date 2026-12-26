"""The Hawkes engine against brute-force formulas and simulation."""
import numpy as np
import pytest
from scipy.integrate import quad

from minihawks import MultiScaleHawkes
from minihawks.hawkes import core
from reference.hawkeslib.p_mv_exp import mv_exp_fit_em_fix_theta, mv_exp_ll

BETAS = np.array([1.0, 0.05])


def _model():
    a = np.zeros((2, 2, 2))
    a[0, 0] = [0.3, 0.1]
    a[1, 1] = [0.3, 0.1]
    a[0, 1] = [0.05, 0.05]          # type 1 excites type 0
    return MultiScaleHawkes.from_params([0.2, 0.3], a, betas=tuple(BETAS))


def _brute_intensity(m, t, c, w, x):
    """lambda(x) summing over every past event directly: O(N)."""
    lam = m.mu_.copy()
    for tm, cm, wm in zip(t, c, w):
        if tm < x:
            lam += (m.alpha_[:, cm, :] * BETAS * wm * np.exp(-BETAS * (x - tm))).sum(axis=1)
    return lam


@pytest.fixture(scope="module")
def sample():
    m = _model()
    t, c, _ = m.simulate(300, random_state=0)
    w = np.random.default_rng(1).uniform(0.5, 1.5, len(t))
    return m, t, c, w


def test_intensity_matches_brute_force(sample):
    m, t, c, w = sample
    q = np.array([5.0, 50.3, t[10], 150.0, 299.0])
    S = m.states_at(t, c, q, marks=w)
    for qi, lam in zip(q, m.intensity(S)):
        assert np.allclose(lam, _brute_intensity(m, t, c, w, qi))


def test_states_are_causal_by_default(sample):
    m, t, c, w = sample
    before = m.states_at(t, c, [t[10]], marks=w)[0]
    after = m.states_at(t, c, [t[10]], marks=w, include_equal=True)[0]
    jump = after - before
    assert np.allclose(jump[c[10]], w[10]) and np.allclose(np.delete(jump, c[10], 0), 0)


def test_loglik_matches_numerical_integral(sample):
    m, t, c, w = sample
    T = 300.0
    integral = sum(quad(lambda x: _brute_intensity(m, t, c, w, x).sum(), a, b, limit=200)[0]
                   for a, b in zip(np.r_[0, t], np.r_[t, T]))
    log_terms = sum(np.log(_brute_intensity(m, t, c, w, x)[k]) for x, k in zip(t, c))
    assert np.isclose(m.score(t, c, T=T, marks=w), log_terms - integral, rtol=1e-6)


def test_single_scale_loglik_equals_hawkeslib(sample):
    _, t, c, _ = sample
    mu = np.array([0.2, 0.3])
    A = np.array([[0.3, 0.02], [0.07, 0.25]])          # hawkeslib A[source, target]
    m = MultiScaleHawkes.from_params(mu, A.T[:, :, None], betas=(0.5,))
    T = t[-1] + 1
    assert np.isclose(m.score(t, c, T=T), mv_exp_ll(t, c, mu, A, 0.5, T), rtol=1e-9)


def test_fit_is_at_least_as_good_as_hawkeslib(bbo_model):
    """Same objective, judged by hawkeslib's own likelihood function."""
    t, c, _ = bbo_model.simulate(3000, random_state=4)
    T = t[-1] + 1
    m = MultiScaleHawkes(n_types=6, betas=(0.1,)).fit(t, c, T=T)
    ll_ref = mv_exp_fit_em_fix_theta(t, c, T, 0.1, seed=0)[0]
    assert np.isclose(mv_exp_ll(t, c, m.mu_, m.alpha_[:, :, 0].T, 0.1, T), m.loglik_, rtol=1e-9)
    assert m.loglik_ >= ll_ref - 1e-6


def test_fit_recovers_parameters():
    true = _model()
    t, c, _ = true.simulate(100000, random_state=3)
    fit = MultiScaleHawkes(n_types=2, betas=tuple(BETAS)).fit(t, c, T=100000)
    assert np.allclose(fit.mu_, true.mu_, rtol=0.15)
    assert abs(fit.branching_ratio() - true.branching_ratio()) < 0.06
    assert fit.loglik_ >= true.score(t, c, T=100000) - 1e-6     # it is the MLE


def test_expected_counts_limits():
    m = _model()
    ec = m.expected_counts(np.zeros((2, 2)), 5000.0)
    assert np.allclose(ec / 5000.0, m.stationary_rates(), rtol=0.02)
    S = np.random.default_rng(0).random((2, 2))
    assert np.allclose(m.expected_counts(S, 1e-4), m.intensity(S) * 1e-4, rtol=1e-3)


def test_expected_counts_match_monte_carlo():
    """The cascade forecast equals the average count over simulated futures."""
    m = _model()
    S0 = np.array([[3.0, 1.0], [0.0, 0.5]])    # an excited starting state
    h, reps = 10.0, 4000
    rng = np.random.default_rng(5)
    counts = np.zeros(2)
    ab = m.alpha_ * BETAS
    for _ in range(reps):
        state, x = S0.copy(), 0.0
        while True:
            lam_bar = (m.mu_ + np.einsum("ijk,jk->i", ab, state)).sum()
            dt = rng.exponential(1 / lam_bar)
            x += dt
            if x > h:
                break
            state *= np.exp(-BETAS * dt)
            lam = m.mu_ + np.einsum("ijk,jk->i", ab, state)
            if rng.random() * lam_bar <= lam.sum():
                k = rng.choice(2, p=lam / lam.sum())
                state[k] += 1
                counts[k] += 1
    assert np.allclose(counts / reps, m.expected_counts(S0, h), rtol=0.05)


def test_validation_errors():
    with pytest.raises(ValueError):
        core.validate_events([1.0, 0.5], [0, 0])
    with pytest.raises(ValueError):
        core.validate_events([0.5, 1.0], [0, 3], n_types=2)
