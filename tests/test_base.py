import pytest

from minihawks import MultiScaleHawkes, NotFittedError, clone
from minihawks.toxicity import HawkesFlowScorer


def test_params_roundtrip_and_nested():
    sc = HawkesFlowScorer(model=MultiScaleHawkes(n_types=6, betas=(1.0,)), horizon=5.0)
    assert sc.get_params()["model__betas"] == (1.0,)
    sc.set_params(model__betas=(1.0, 0.1), decision_lag=0.2)
    assert sc.model.betas == (1.0, 0.1) and sc.decision_lag == 0.2
    with pytest.raises(ValueError):
        sc.set_params(nonsense=1)


def test_clone_is_unfitted_copy():
    m = MultiScaleHawkes(n_types=2, betas=(1.0,)).fit([0.1, 0.5, 0.9, 1.4], [0, 1, 0, 1], T=2.0)
    c = clone(m)
    assert c.get_params() == m.get_params()
    assert not hasattr(c, "mu_")
    with pytest.raises(NotFittedError):
        c.branching_ratio()
