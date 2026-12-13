"""Markouts, split into where the money comes from and where it goes.

For a fill at price ``px`` on ``side`` (+1 bought, -1 sold), per share:

    spread_capture = side * (mid_at_fill - px)        what quoting inside earned
    adverse_h      = side * (mid(t+h) - mid_at_fill)  price move after the fill
    gross_h        = spread_capture + adverse_h       = side * (mid(t+h) - px)
    fees           = -(commission + clearing + other)
    rebate         = maker rebate
    net_h          = gross_h + rebate + fees

Adverse selection shows up as a negative ``adverse_h``. A toxicity filter
works if it makes ``adverse_h`` less negative without losing too many fills.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .costs import CostModel

__all__ = ["add_markouts"]


def _mid_at(timeline, times):
    t = timeline["t"].to_numpy(float)
    mid = timeline["mid"].to_numpy(float)
    idx = np.searchsorted(t, times, side="right") - 1
    return np.where((idx >= 0) & (times <= t[-1]), mid[np.clip(idx, 0, len(mid) - 1)], np.nan)


def add_markouts(fills: pd.DataFrame, timeline: pd.DataFrame, horizons=(5, 30, 120),
                 costs: CostModel = CostModel()) -> pd.DataFrame:
    """Add the columns described in the module docstring (dollars per share).

    ``mid_at_fill`` is the mid just before the fill's trade. Horizons that run
    past the end of the data give NaN.
    """
    out = fills.copy()
    t = fills["t"].to_numpy(float)
    side, px = fills["side"].to_numpy(), fills["px"].to_numpy(float)
    tl_t = timeline["t"].to_numpy(float)
    idx = np.searchsorted(tl_t, t, side="left") - 1          # strictly before the trade
    mid0 = np.where(idx >= 0, timeline["mid"].to_numpy(float)[np.maximum(idx, 0)], np.nan)
    out["mid_at_fill"] = mid0
    out["spread_at_fill"] = np.where(idx >= 0, timeline["spread"].to_numpy(float)[np.maximum(idx, 0)], np.nan)
    out["spread_capture"] = side * (mid0 - px)
    out["rebate"] = costs.maker_rebate_per_share
    out["fees"] = -costs.fees_per_share
    for h in horizons:
        out[f"adverse_{h}"] = side * (_mid_at(timeline, t + h) - mid0)
        out[f"gross_{h}"] = out["spread_capture"] + out[f"adverse_{h}"]
        out[f"net_{h}"] = out[f"gross_{h}"] + out["rebate"] + out["fees"]
    return out
