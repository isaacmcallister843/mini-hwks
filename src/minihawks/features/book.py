"""Features computed from top-of-book snapshots (no Hawkes)."""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["ofi_increments", "rolling_slope", "book_features"]


def ofi_increments(bid_px, ask_px, bid_sz, ask_sz):
    """Order flow imbalance per snapshot (Cont, Kukanov and Stoikov 2014).

    e_n = q_b(n) 1{P_b(n) >= P_b(n-1)} - q_b(n-1) 1{P_b(n) <= P_b(n-1)}
        - q_a(n) 1{P_a(n) <= P_a(n-1)} + q_a(n-1) 1{P_a(n) >= P_a(n-1)}

    Positive means buying pressure. Row 0 is 0.
    """
    pb, pa = np.asarray(bid_px, float), np.asarray(ask_px, float)
    qb, qa = np.asarray(bid_sz, float), np.asarray(ask_sz, float)
    e = np.zeros(len(pb))
    e[1:] = (qb[1:] * (pb[1:] >= pb[:-1]) - qb[:-1] * (pb[1:] <= pb[:-1])
             - qa[1:] * (pa[1:] <= pa[:-1]) + qa[:-1] * (pa[1:] >= pa[:-1]))
    return e


def rolling_slope(y, n):
    """OLS slope of the last ``n`` values against 0..n-1 (``np.polyfit(x, y, 1)[0]``),
    as one convolution instead of a fit per row. NaN until ``n`` values exist."""
    y = np.asarray(y, float)
    x = np.arange(n) - (n - 1) / 2
    w = x / (x ** 2).sum()
    out = np.full(len(y), np.nan)
    if len(y) >= n:
        out[n - 1:] = np.convolve(y, w[::-1], mode="valid")
    return out


def book_features(bid, ask, bid_sz, ask_sz, window_short=10, window_long=30,
                  ofi_short=10, ofi_long=25) -> pd.DataFrame:
    """Phase 1's non-Hawkes features, one row per snapshot.

    Windows count rows (seconds for BBO-1s). Rolling features are NaN until
    their window is full, like the original buffers.
    """
    bid, ask = np.asarray(bid, float), np.asarray(ask, float)
    bsz, asz = np.asarray(bid_sz, float), np.asarray(ask_sz, float)
    mid = (bid + ask) / 2
    dmid = pd.Series(np.diff(mid, prepend=np.nan))
    ofi = ofi_increments(bid, ask, bsz, asz)
    rows = np.arange(len(mid))
    out = {
        "spread": ask - bid,
        "liq_ratio": np.clip(bsz / np.maximum(asz, 1e-9), 0, 100),
        "OFI_inc": ofi,
        "OFI_cum_short": pd.Series(ofi).rolling(ofi_short).sum().to_numpy(),
        "OFI_cum_long": pd.Series(ofi).rolling(ofi_long).sum().to_numpy(),
        "QI": np.where(bsz + asz > 0, bsz / np.maximum(bsz + asz, 1e-12), 0.5),
        "price_off_open": mid - mid[0] if len(mid) else mid,
        "price_mov_derivative_s": rolling_slope(mid, window_short),
        "vol_s": dmid.rolling(window_short - 1).std(ddof=0).to_numpy(),
        "momentum_s": pd.Series(mid).diff(min(5, window_short - 1))
                        .where(rows >= window_short - 1).to_numpy(),
        "price_mov_derivative_l": rolling_slope(mid, window_long),
        "vol_l": dmid.rolling(window_long - 1).std(ddof=0).to_numpy(),
        "momentum_l": pd.Series(mid).diff(window_long - 1).to_numpy(),
    }
    return pd.DataFrame(out)
