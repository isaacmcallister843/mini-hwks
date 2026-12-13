"""Hawkes processes.

``_core`` is the engine (pure functions: excitation sums, intensities, EM,
forecasts, simulation). ``MultiScaleHawkes`` wraps it as an estimator.
Mark functions turn event sizes into excitation weights.
"""
from . import _core as core
from .marks import LogSizeMarks, UnitMarks
from .baseline import SeasonalBaseline, tau_of
from .model import MultiScaleHawkes
from .online import OnlineHawkes

__all__ = ["MultiScaleHawkes", "OnlineHawkes", "SeasonalBaseline", "tau_of", "LogSizeMarks",
           "UnitMarks", "core"]
