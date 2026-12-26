"""Hawkes features at query times and the residual compensator."""
import numpy as np

from minihawks import HawkesFeatures, rescaled_intervals, residual_deltas


def test_features_match_brute_force(bbo_model):
    """Intensity orientation (alpha is target first) and decay between events."""
    m = bbo_model
    t, c, _ = m.simulate(600, random_state=0)
    q = np.array([t[40], t[40] + 0.3, 300.0, 599.0])
    names = ["MU", "MD", "ADNM", "AUNM", "BDNM", "BUNM"]
    f = HawkesFeatures(m, names, horizon=5.0).fit().transform(t, c, q)
    for r, tq in enumerate(q):
        lam = m.mu_.copy()
        for tm, cm in zip(t, c):
            if tm <= tq:                                  # include_equal=True is the default
                lam += 0.1 * m.alpha_[:, cm, 0] * np.exp(-0.1 * (tq - tm))
        assert np.allclose(f.loc[r, [f"lam_{s}" for s in names]].to_numpy(float), lam)


def test_residual_delta_near_one_under_true_model(bbo_model):
    """Time-rescaling theorem: under the true model the compensator between
    same-type events is Exp(1), so delta should hover around 1."""
    t, c, _ = bbo_model.simulate(40000, random_state=2)
    last = residual_deltas(bbo_model, t, c, window=200)[-1]
    assert np.all(np.abs(last - 1) < 0.25), last


def test_rescaled_intervals_are_exponential_under_the_true_model(bbo_model):
    from scipy.stats import kstest
    t, c, _ = bbo_model.simulate(20000, random_state=3)
    gaps = rescaled_intervals(bbo_model, t, c)
    assert [len(g) for g in gaps] == [np.sum(c == k) - 1 for k in range(6)]
    assert min(kstest(g, "expon").pvalue for g in gaps) > 0.001
    # a Poisson model with the same rates misses the clustering
    from minihawks import MultiScaleHawkes
    poisson = MultiScaleHawkes.from_params(np.bincount(c) / 20000, np.zeros((6, 6, 1)), betas=(0.1,))
    assert max(kstest(g, "expon").pvalue for g in rescaled_intervals(poisson, t, c)) < 0.001
