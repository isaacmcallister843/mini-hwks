"""Glue: raw MBO day -> DayData. Each step is a swappable part."""
from __future__ import annotations

import pandas as pd

from ..book import book_timeline, reconstruct_top_of_book
from ..events import MBOEventEncoder
from .costs import CostModel
from .markout import add_markouts
from .quoting import InsideSpreadQuoter
from .study import DayData

__all__ = ["prepare_day"]


def prepare_day(mbo: pd.DataFrame, quoter=None, encoder=None, costs: CostModel = CostModel(),
                horizons=(5, 30, 120)) -> DayData:
    """Book -> events -> timeline -> simulated fills -> markouts.

    ``mbo`` is a frame from :func:`minihawks.data.load_mbo_csv`. The clock
    ``t`` is seconds since the day's first record.
    """
    book = reconstruct_top_of_book(mbo)
    events = (encoder or MBOEventEncoder()).fit(book).transform(book)
    timeline = book_timeline(book)
    t0 = book["ts"].iloc[0]
    events["t"] = (events["ts"] - t0) / 1e9
    timeline["t"] = (timeline["ts"] - t0) / 1e9
    fills = (quoter or InsideSpreadQuoter()).simulate_fills(events, timeline)
    return DayData(events, timeline, add_markouts(fills, timeline, horizons, costs))
