"""minihawks: multivariate Hawkes processes with sum-of-exponentials kernels.

    hawkes      the models: ``MultiScaleHawkes``, ``OnlineHawkes``, seasonal baseline,
                marks, features, disk cache, and ``hawkes.core`` (pure functions)
    orderbook   turns Databento order book files into typed events
    base        scikit-learn style estimator conventions

Typical use::

    from minihawks import MultiScaleHawkes
    model = MultiScaleHawkes(n_types=2, betas=(1.0, 0.1)).fit(t, c, T=T)
    model.branching_ratio()
"""
from . import base, hawkes, orderbook
from .base import NotFittedError, clone
from .hawkes import (HawkesFeatures, LogSizeMarks, MultiScaleHawkes, OnlineHawkes,
                     SeasonalBaseline, UnitMarks, rescaled_intervals, residual_deltas)

__version__ = "0.5.0"

__all__ = ["base", "hawkes", "orderbook", "clone", "NotFittedError", "MultiScaleHawkes",
           "OnlineHawkes", "SeasonalBaseline", "LogSizeMarks", "UnitMarks", "HawkesFeatures",
           "rescaled_intervals",
           "residual_deltas"]
