import numpy as np
import pytest

from minihawks import MultiScaleHawkes

# A six-type model fitted to one-second top-of-book data, as A[source, target] (decay 0.1/s).
BBO_MU = np.array([0.162854, 0.167923, 0.010609, 0.010018, 0.029403, 0.030933])
BBO_A = np.array([
    [0.232029, 0.196443, 0.003183, 0.002989, 0.010576, 0.014131],
    [0.246073, 0.238171, 0.007875, 0.005970, 0.008947, 0.007436],
    [0.076636, 0.050834, 0.123685, 0.237787, 0.063663, 0.099735],
    [0.044117, 0.055406, 0.261568, 0.169705, 0.050023, 0.095065],
    [0.046572, 0.043708, 0.033750, 0.022529, 0.162810, 0.315138],
    [0.047246, 0.033829, 0.029265, 0.023071, 0.408157, 0.229749],
])


@pytest.fixture(scope="session")
def bbo_model():
    return MultiScaleHawkes.from_params(BBO_MU, BBO_A.T[:, :, None], betas=(0.1,))
