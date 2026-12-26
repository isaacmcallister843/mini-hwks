"""Loaders for Databento CSV files. They return plain DataFrames.

* BBO-1s: top of book sampled every second.
* MBO (market by order): every add, cancel, modify, trade and fill.

MBO field conventions (https://databento.com/docs/schemas/mbo):

* ``action``: A add, C cancel, M modify, R clear book, T trade, F fill, N none.
* ``side``: for adds and cancels, the side of the resting order (B bid, A ask);
  for trades, the side of the *aggressor* (B = buy market order, A = sell).
* ``price`` is fixed point (1e-9 dollars) unless the CSV was exported with
  pretty prices, in which case it is dollars. Both are handled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["load_bbo1s_day", "load_mbo_csv", "normalise_mbo", "QUOTE_COLS"]

QUOTE_COLS = ["bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00"]

_PX_SCALE = 1e-9
_COLS = ["ts_recv", "ts_event", "action", "side", "price", "size", "order_id", "flags", "sequence"]


def load_bbo1s_day(path, tz="America/New_York") -> pd.DataFrame:
    """Read one BBO-1s day (``.csv`` or ``.csv.zst``); ``ts_recv`` becomes tz-aware ``tz``."""
    df = pd.read_csv(path, compression="zstd" if str(path).endswith(".zst") else "infer")
    df["ts_recv"] = pd.to_datetime(df["ts_recv"], utc=True).dt.tz_convert(tz)
    return df


def load_mbo_csv(path, tz: str = "America/New_York", start: str | None = "09:30",
                 end: str | None = "16:00") -> pd.DataFrame:
    """Load one MBO day exported as CSV; keep regular hours by default.

    Returns columns ``ts`` (int64 ns since epoch), ``action, side, price
    (dollars), size, order_id`` in file order (Databento sorts by ts_recv).
    """
    compression = "zstd" if str(path).endswith(".zst") else "infer"
    df = normalise_mbo(pd.read_csv(path, usecols=lambda c: c in _COLS, compression=compression))
    if start is not None or end is not None:
        local = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(tz)
        mins = local.dt.hour * 60 + local.dt.minute
        lo = _minutes(start) if start else 0
        hi = _minutes(end) if end else 24 * 60
        df = df[(mins >= lo) & (mins < hi)]
    return df.reset_index(drop=True)


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def normalise_mbo(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise column types from either a CSV export or ``DBNStore.to_df()``."""
    out = pd.DataFrame(index=df.index)
    ts = df["ts_recv"] if "ts_recv" in df else df.index.to_series()
    out["ts"] = (ts.astype("int64") if np.issubdtype(ts.dtype, np.integer)
                 else pd.to_datetime(ts, utc=True).astype("int64"))
    out["action"] = df["action"].astype(str).str[0]
    out["side"] = df["side"].astype(str).str[0]
    px = df["price"].astype("float64")
    if px.abs().max() > 1e6:          # fixed-point integers, not dollars
        px = px * _PX_SCALE
    out["price"] = px
    out["size"] = df["size"].astype("int64")
    out["order_id"] = df["order_id"].astype("uint64")
    return out.reset_index(drop=True)
