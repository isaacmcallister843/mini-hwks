"""Phase 1 feature pipeline, rewritten from the original ``hawkes_system``.

``compute_day_features`` is now composition of swappable parts:

    quotes --classify_states--> events --HawkesFeatures(model)--> Hawkes columns
    quotes --book_features--------------------------------------> book columns

Fixes relative to ``bbo/legacy.py`` (each has a test in tests/test_bbo_review.py):
the infectivity matrix is used the right way round; intensities decay to each
row's own time; the residual window no longer fills with zeros; OFI follows
Cont, Kukanov and Stoikov; arrival forecasts include the cascade; every row
keeps its own timestamp. It is also vectorised (about 200x faster).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.bbo import QUOTE_COLS
from ..events.bbo_states import IDLE, STATES, classify_states
from ..features import HawkesFeatures, book_features
from ..hawkes import MultiScaleHawkes

__all__ = ["DEFAULT_MU", "DEFAULT_A", "default_bbo_model", "BBOFeatureConfig",
           "compute_day_features", "add_targets"]

# Fitted in the phase 1 parameter survey (theta = 0.1); hawkeslib convention A[source, target].
DEFAULT_MU = np.array([0.162854, 0.167923, 0.010609, 0.010018, 0.029403, 0.030933])
DEFAULT_A = np.array([
    [0.232029, 0.196443, 0.003183, 0.002989, 0.010576, 0.014131],
    [0.246073, 0.238171, 0.007875, 0.005970, 0.008947, 0.007436],
    [0.076636, 0.050834, 0.123685, 0.237787, 0.063663, 0.099735],
    [0.044117, 0.055406, 0.261568, 0.169705, 0.050023, 0.095065],
    [0.046572, 0.043708, 0.033750, 0.022529, 0.162810, 0.315138],
    [0.047246, 0.033829, 0.029265, 0.023071, 0.408157, 0.229749],
])


def default_bbo_model(mu=DEFAULT_MU, A=DEFAULT_A, theta=0.1) -> MultiScaleHawkes:
    """The phase 1 single-theta model as a MultiScaleHawkes (alpha = A transposed)."""
    return MultiScaleHawkes.from_params(mu, np.asarray(A).T[:, :, None], betas=(theta,))


@dataclass
class BBOFeatureConfig:
    model: MultiScaleHawkes = field(default_factory=default_bbo_model)
    h: float = 5.0                    # forecast horizon for exp_arrivals_h, seconds
    residual_window: int = 15
    window_short: int = 10            # rows (seconds) for slope / vol / momentum
    window_long: int = 30
    ofi_short: int = 10
    ofi_long: int = 25
    start: str = "08:00"              # rows kept, local time (the original kept hours 8 to 17)
    end: str = "18:00"
    tz: str = "America/New_York"


def compute_day_features(raw_day_df: pd.DataFrame, cfg: BBOFeatureConfig | None = None) -> pd.DataFrame:
    """One row per valid second: Hawkes columns, book columns, and row info.

    ``raw_day_df`` comes from :func:`minihawks.data.load_bbo1s_day`. Rows with
    a missing quote are dropped. ``t_cur`` is seconds since local midnight and
    ``c_cur`` this row's state (-1 idle).
    """
    cfg = cfg or BBOFeatureConfig()
    df = raw_day_df.dropna(subset=QUOTE_COLS)
    ts = df["ts_recv"]
    ts = (ts.dt.tz_localize("UTC") if ts.dt.tz is None else ts).dt.tz_convert(cfg.tz)
    df = (df.assign(ts_recv=ts).set_index("ts_recv")
            .between_time(cfg.start, cfg.end, inclusive="left"))
    ts = df.index
    bid, ask, bsz, asz = (df[c].to_numpy(float) for c in QUOTE_COLS)
    t = (ts - ts.normalize()).total_seconds().to_numpy()
    state = classify_states(bid, ask, bsz, asz)
    ev = state != IDLE

    hf = HawkesFeatures(cfg.model, STATES, cfg.h, cfg.residual_window, include_equal=True).fit()
    hawkes = hf.transform(t[ev], state[ev], t)
    hawkes.insert(len(STATES) * 4, "intensity_spread", hawkes["lam_MU"] - hawkes["lam_MD"])
    hawkes.insert(len(STATES) * 4 + 1, "intensity_spread_compensated",
                  hawkes["lam_comp_MU"] - hawkes["lam_comp_MD"])
    book = book_features(bid, ask, bsz, asz, cfg.window_short, cfg.window_long,
                         cfg.ofi_short, cfg.ofi_long)
    info = pd.DataFrame({"t_cur": t, "c_cur": state, "mid_price": (bid + ask) / 2,
                         "bid_sz": bsz, "bid_px": bid, "ask_sz": asz, "ask_px": ask,
                         "time_stamp": ts.astype(str)})
    return pd.concat([hawkes, book, info], axis=1)


def add_targets(feats: pd.DataFrame, dropna: bool = True) -> pd.DataFrame:
    """Phase 1 targets on consecutive rows (seconds).

    avg_5_ticks / avg_10_ticks: mean mid over the next 5 / 10 rows.
    rv_5_ticks: sum of the next 5 squared log returns.
    5s_price_delta / 10s_price_delta: those averages minus the current mid.
    """
    f = feats.copy()
    mid = f["mid_price"]
    f["avg_5_ticks"] = mid.shift(-1)[::-1].rolling(5).mean()[::-1]
    f["avg_10_ticks"] = mid.shift(-1)[::-1].rolling(10).mean()[::-1]
    f["log_ret"] = np.log(mid).diff()
    f["rv_5_ticks"] = (f["log_ret"].shift(-1) ** 2)[::-1].rolling(5).sum()[::-1]
    f["5s_price_delta"] = f["avg_5_ticks"] - mid
    f["10s_price_delta"] = f["avg_10_ticks"] - mid
    return f.dropna().reset_index(drop=True) if dropna else f
