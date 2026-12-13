"""minihawks: Hawkes-process tools for limit order book research.

Layout (low level to high level; each layer only imports from layers above it):

    base        estimator conventions (get_params / set_params / clone / fitted checks)
    hawkes      the Hawkes engine: ``hawkes.core`` pure functions, ``MultiScaleHawkes``
                estimator, mark functions
    data        Databento loaders (BBO-1s, MBO) -> plain DataFrames
    book        MBO -> top-of-book reconstruction and timeline
    events      event definitions and encoders (6 MBO event types, 6 BBO states)
    features    book features (OFI, slopes, ...) and Hawkes features (intensities, forecasts)
    bbo         phase 1 pipeline (plus ``bbo.legacy``, the original code)
    toxicity    direction 1: quoting simulator, markouts, scorers, walk-forward study
    synthetic   toy market for testing pipelines
    ml          phase 1 modelling helpers (needs the ``ml`` extra: scikit-learn, xgboost)
    analysis    phase 1 exploratory helpers

Typical use::

    from minihawks import MultiScaleHawkes
    model = MultiScaleHawkes(n_types=6, betas=(1.0, 0.1, 0.01)).fit(t, c)
    model.branching_ratio()
"""
from . import base, bbo, book, data, events, features, hawkes, synthetic, toxicity
from .base import NotFittedError, clone
from .book import book_timeline, reconstruct_top_of_book
from .data import load_bbo1s_day, load_mbo_csv
from .events import EventType, MBOEventEncoder, classify_states
from .features import HawkesFeatures, book_features, ofi_increments
from .hawkes import LogSizeMarks, MultiScaleHawkes, UnitMarks
from .toxicity import (CostModel, DayData, HawkesFlowScorer, InsideSpreadQuoter,
                       TradeImbalanceScorer, WalkForwardStudy, add_markouts, prepare_day)

__version__ = "0.3.0"

__all__ = [
    # modules
    "base", "hawkes", "data", "book", "events", "features", "bbo", "toxicity", "synthetic",
    # core
    "clone", "NotFittedError", "MultiScaleHawkes", "LogSizeMarks", "UnitMarks",
    # data and events
    "load_bbo1s_day", "load_mbo_csv", "reconstruct_top_of_book", "book_timeline",
    "EventType", "MBOEventEncoder", "classify_states",
    # features
    "HawkesFeatures", "book_features", "ofi_increments",
    # direction 1
    "CostModel", "InsideSpreadQuoter", "add_markouts", "prepare_day", "DayData",
    "HawkesFlowScorer", "TradeImbalanceScorer", "WalkForwardStudy",
]
