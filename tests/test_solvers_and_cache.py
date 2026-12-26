"""Compiled recursions, the L-BFGS solver, warm starts and the disk cache."""
import numpy as np
import pytest

from minihawks import MultiScaleHawkes
from minihawks.hawkes import _core, _kernels, core


def _sim(D=3, K=2, T=2000.0, seed=0):
    rng = np.random.default_rng(seed)
    betas = np.array([2.0, 0.05])[:K]
    a = rng.uniform(0, 1, (D, D, K))
    a *= 0.6 / np.max(np.abs(np.linalg.eigvals(a.sum(axis=2))))
    mu = np.full(D, 0.2)
    t, c, _ = core.simulate(mu, a, betas, T, rng=seed)
    w = rng.uniform(0.5, 2.0, len(t))
    return mu, a, betas, t, c, w, T


def _rel(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


@pytest.fixture(scope="module")
def data():
    return _sim()


def test_excitation_sums_match_python_loop(data):
    _, _, betas, t, c, w, _ = data
    ref = _core._excitation_sums_py(t, c, w, betas, 3)
    assert _rel(core.excitation_sums(t, c, w, betas, 3), ref) < 1e-10
    # block-cumsum fallback: compare in absolute terms scaled by the largest state
    blk = _kernels.excitation_sums_blocked(t, c, w, betas, 3)
    assert np.max(np.abs(blk - ref)) < 1e-10 * max(1.0, np.abs(ref).max())


def test_blocked_handles_long_blocks():
    """Many events within one 500/beta horizon and gaps longer than it."""
    rng = np.random.default_rng(3)
    t = np.sort(np.r_[rng.uniform(0, 5, 300), rng.uniform(4000, 4001, 50)])
    c = rng.integers(0, 2, len(t))
    w = np.ones(len(t))
    betas = np.array([200.0, 0.001])
    ref = _core._excitation_sums_py(t, c, w, betas, 2)
    blk = _kernels.excitation_sums_blocked(t, c, w, betas, 2)
    assert np.max(np.abs(blk - ref)) < 1e-10 * max(1.0, np.abs(ref).max())


def test_states_at_matches_python_loop(data):
    _, _, betas, t, c, w, T = data
    q = np.r_[np.random.default_rng(1).uniform(0, T, 200), t[5], t[50]]
    for inc in (False, True):
        ref = _core._states_at_py(t, c, w, betas, 3, q, inc)
        assert _rel(core.states_at(t, c, w, betas, 3, q, inc) + 1e-300, ref + 1e-300) < 1e-10


def test_forgetting_pass_matches_python_loop(data):
    mu, a, betas, t, c, w, _ = data
    D, K = 3, 2

    def state():
        return {"S": np.zeros((D, K)), "t_last": 0.0, "s_last": np.ones(D), "count": 0,
                "mu": mu.copy(), "alpha": a.copy(), "A": mu * 100.0, "Z": np.full(D, 100.0),
                "B": a * 10.0, "G": np.full((D, K), 10.0)}
    rec = np.linspace(10, t[-1] - 1, 7)
    s_ev = np.random.default_rng(2).uniform(0.5, 1.5, (len(t), D))
    for sev in (None, s_ev):
        s1, s2 = state(), state()
        r1 = core.forgetting_em_pass(t, c, w, betas, 0.001, s1, sev, 3, 50.0, rec)
        r2 = _core._forgetting_em_pass_py(t, c, w, betas, 0.001, s2, sev, 3, 50.0, rec)
        for key in ("mu", "alpha", "S", "A", "Z", "B", "G"):
            assert _rel(s1[key] + 1e-300, s2[key] + 1e-300) < 1e-10, key
        assert s1["count"] == s2["count"] and s1["t_last"] == s2["t_last"]
        assert np.allclose(s1["s_last"], s2["s_last"])
        for (q1, m1, al1), (q2, m2, al2) in zip(r1, r2):
            assert q1 == q2 and np.allclose(m1, m2, rtol=1e-10) and np.allclose(al1, al2, rtol=1e-10)


def test_lbfgs_at_least_as_good_as_em(data):
    _, _, betas, t, c, w, T = data
    em = MultiScaleHawkes(3, tuple(betas), solver="em").fit(t, c, T=T, marks=w)
    lb = MultiScaleHawkes(3, tuple(betas), solver="lbfgs").fit(t, c, T=T, marks=w)
    assert lb.loglik_ >= em.loglik_ - 1e-8 * abs(em.loglik_)
    assert np.isclose(lb.score(t, c, T=T, marks=w), lb.loglik_)
    assert abs(lb.branching_ratio() - em.branching_ratio()) < 0.02


def test_lbfgs_recovers_parameters():
    mu, a, betas, t, c, w, T = _sim(D=2, K=2, T=20000.0, seed=5)
    m = MultiScaleHawkes(2, tuple(betas)).fit(t, c, T=T)
    assert np.allclose(m.mu_, mu, rtol=0.25)
    assert np.allclose(m.alpha_.sum(axis=2), a.sum(axis=2), atol=0.08)


def test_lbfgs_with_seasonal_baseline(data):
    from minihawks.hawkes import SeasonalBaseline
    _, _, betas, t, c, w, T = data
    em = MultiScaleHawkes(3, tuple(betas), solver="em", baseline=SeasonalBaseline()).fit(t, c, T=T)
    lb = MultiScaleHawkes(3, tuple(betas), baseline=SeasonalBaseline()).fit(t, c, T=T)
    assert lb.loglik_ >= em.loglik_ - 1e-8 * abs(em.loglik_)


def test_warm_start_used_and_bad_start_rejected(data):
    _, _, betas, t, c, w, T = data
    m0 = MultiScaleHawkes(3, tuple(betas)).fit(t, c, T=T)
    m1 = MultiScaleHawkes(3, tuple(betas)).fit(t, c, T=T, init=(m0.mu_, m0.alpha_))
    assert m1.warm_used_ and m1.loglik_ >= m0.loglik_ - 1e-8 * abs(m0.loglik_)
    assert m1.n_iter_ <= m0.n_iter_
    bad = (np.full(3, 1e-9), np.full((3, 3, 2), 1e-9))
    m2 = MultiScaleHawkes(3, tuple(betas)).fit(t, c, T=T, init=bad)
    assert not m2.warm_used_ and np.isclose(m2.loglik_, m0.loglik_, rtol=1e-8)


def test_cache_does_not_recompute(tmp_path, monkeypatch, data):
    from minihawks.hawkes import cache
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    _, _, betas, t, c, w, T = data
    before = dict(cache.STATS)
    R1, tail1 = cache.cached_excitation(t, c, w, betas, 3, T)
    R2, tail2 = cache.cached_excitation(t, c, w, betas, 3, T)
    assert cache.STATS["excitation_computed"] - before["excitation_computed"] == 1
    assert np.array_equal(R1, R2) and np.array_equal(tail1, tail2)
    m = MultiScaleHawkes(3, tuple(betas))
    r1 = cache.cached_fit(m, t, c, T=T, marks=w)
    m2 = MultiScaleHawkes(3, tuple(betas))
    r2 = cache.cached_fit(m2, t, c, T=T, marks=w)
    assert cache.STATS["fit_computed"] - before["fit_computed"] == 1
    assert not r1["cached"] and r2["cached"]
    assert np.array_equal(m.alpha_, m2.alpha_) and m2.branching_ratio() == m.branching_ratio()
    # a different solver is a different key
    cache.cached_fit(MultiScaleHawkes(3, tuple(betas), solver="em"), t, c, T=T, marks=w)
    assert cache.STATS["fit_computed"] - before["fit_computed"] == 2


def test_fit_many_matches_single_fits(tmp_path, monkeypatch):
    from minihawks.hawkes import cache
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    days = []
    for s in range(3):
        _, _, betas, t, c, w, T = _sim(D=2, K=2, T=800.0, seed=10 + s)
        days.append({"t": t, "c": c, "T": T})
    out = cache.fit_many(days, n_workers=1, n_types=2, betas=tuple(betas))
    for d, r in zip(days, out):
        m = MultiScaleHawkes(2, tuple(betas)).fit(d["t"], d["c"], T=d["T"])
        assert np.isclose(r["loglik"], m.loglik_, rtol=1e-8)


@pytest.mark.parametrize("solver", ["lbfgs", "em"])
def test_fit_sequences_pools_independent_sequences(solver):
    mu, a, betas, *_ = _sim(D=2, K=2, T=10.0, seed=5)
    seqs = []
    for s in range(4):
        t, c, _ = core.simulate(mu, a, betas, 3000.0, rng=s)
        w = np.random.default_rng(s).uniform(0.5, 1.5, len(t))
        seqs.append({"t": t, "c": c, "T": 3000.0, "marks": w})
    m = MultiScaleHawkes(2, tuple(betas), solver=solver).fit_sequences(seqs)
    # the reported log-likelihood is the sum of the separate ones
    total = sum(m.score(q["t"], q["c"], T=q["T"], marks=q["marks"]) for q in seqs)
    assert np.isclose(m.loglik_, total, rtol=1e-8)
    # and no single-sequence fit does better on all of them together
    one = MultiScaleHawkes(2, tuple(betas)).fit(seqs[0]["t"], seqs[0]["c"], T=3000.0, marks=seqs[0]["marks"])
    assert total > sum(one.score(q["t"], q["c"], T=q["T"], marks=q["marks"]) for q in seqs)


def test_fit_sequences_with_one_sequence_equals_fit(data):
    _, _, betas, t, c, w, T = data
    a = MultiScaleHawkes(3, tuple(betas)).fit(t, c, T=T, marks=w)
    b = MultiScaleHawkes(3, tuple(betas)).fit_sequences([{"t": t, "c": c, "T": T, "marks": w}])
    assert np.isclose(a.loglik_, b.loglik_, rtol=1e-10) and np.allclose(a.alpha_, b.alpha_, atol=1e-8)
