import pytest

from minihawks import MultiScaleHawkes, NotFittedError, SeasonalBaseline, clone


def test_params_roundtrip_and_nested():
    m = MultiScaleHawkes(n_types=6, betas=(1.0,), baseline=SeasonalBaseline(n_bins=4))
    assert m.get_params()["baseline__n_bins"] == 4
    m.set_params(baseline__n_bins=8, tol=1e-6)
    assert m.baseline.n_bins == 8 and m.tol == 1e-6
    with pytest.raises(ValueError):
        m.set_params(nonsense=1)


def test_clone_is_unfitted_copy():
    m = MultiScaleHawkes(n_types=2, betas=(1.0,)).fit([0.1, 0.5, 0.9, 1.4], [0, 1, 0, 1], T=2.0)
    c = clone(m)
    assert c.get_params() == m.get_params()
    assert not hasattr(c, "mu_")
    with pytest.raises(NotFittedError):
        c.branching_ratio()
