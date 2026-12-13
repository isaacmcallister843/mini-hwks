import numpy as np

from minihawks.hawkes import LogSizeMarks


def test_log_size_marks_use_training_scale():
    train = np.array([100, 100, 200, 500, 1000])
    m = LogSizeMarks().fit(train)
    assert np.isclose(m.transform(train).mean(), 1.0)
    # test data is scaled with the training reference, not renormalised
    big = m.transform(np.array([1000, 1000]))
    assert big.mean() > 1.0
    assert np.all(m.transform(np.array([1])) >= 0.1 / m.scale_ - 1e-12)
