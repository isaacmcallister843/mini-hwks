"""Mark functions: how much an event's size scales its excitation."""
from __future__ import annotations

import numpy as np

from ..base import BaseEstimator, TransformerMixin, check_is_fitted

__all__ = ["LogSizeMarks", "UnitMarks"]


class UnitMarks(BaseEstimator, TransformerMixin):
    """Every event counts 1 (an unmarked Hawkes process)."""

    def fit(self, sizes, y=None):
        self.fitted_ = True
        return self

    def transform(self, sizes):
        return np.ones(len(sizes))


class LogSizeMarks(BaseEstimator, TransformerMixin):
    """``w = max(1 + log(size / ref), floor) / scale``.

    ``fit`` learns ``ref_`` (median size) and ``scale_`` (mean raw mark) on
    training data, so marks have mean 1 there and test data is put on the
    same scale without peeking at its own sizes.
    """

    def __init__(self, floor: float = 0.1):
        self.floor = floor

    def _raw(self, sizes, ref):
        s = np.maximum(np.asarray(sizes, float), 1.0)
        return np.maximum(1.0 + np.log(s / ref), self.floor)

    def fit(self, sizes, y=None):
        self.ref_ = float(np.median(np.asarray(sizes, float)))
        self.scale_ = float(self._raw(sizes, self.ref_).mean())
        return self

    def transform(self, sizes):
        check_is_fitted(self, ["ref_", "scale_"])
        return self._raw(sizes, self.ref_) / self.scale_
