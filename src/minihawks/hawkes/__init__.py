"""Hawkes processes.

``_core`` is the engine (pure functions: excitation sums, intensities, EM,
forecasts, simulation). ``MultiScaleHawkes`` wraps it as an estimator.
Mark functions turn event sizes into excitation weights.
"""
from . import _core as core
from .marks import LogSizeMarks, UnitMarks
from .model import MultiScaleHawkes

__all__ = ["MultiScaleHawkes", "LogSizeMarks", "UnitMarks", "core"]
