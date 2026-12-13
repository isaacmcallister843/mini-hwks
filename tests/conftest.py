import numpy as np
import pandas as pd
import pytest


def make_bbo1s_day(n=1500, seed=0, date="2024-01-02"):
    """Synthetic Databento-like BBO-1s day: random-walk mid, 1 cent ticks, random sizes."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(f"{date} 14:00:00", tz="UTC")  # 09:00 New York
    ts = start + pd.to_timedelta(np.arange(n), unit="s")
    mid_ticks = 18500 + np.cumsum(rng.choice([-1, 0, 0, 0, 1], size=n))
    spread = rng.choice([1, 1, 1, 2], size=n)
    bid = (mid_ticks - spread // 2 - (spread % 2) * 0) / 100.0
    ask = bid + spread / 100.0
    bid_sz = rng.integers(1, 6, size=n) * 100
    ask_sz = rng.integers(1, 6, size=n) * 100
    # Leave some rows unchanged so IDLE states occur.
    same = rng.random(n) < 0.1
    for arr in (bid, ask, bid_sz, ask_sz):
        arr[1:][same[1:]] = arr[:-1][same[1:]]
    iso = ts.strftime("%Y-%m-%dT%H:%M:%S.000000000Z")
    return pd.DataFrame({
        "ts_recv": iso, "ts_event": iso, "rtype": 195, "publisher_id": 1,
        "instrument_id": 1, "side": "N", "price": (bid + ask) / 2, "size": 100,
        "flags": 0, "sequence": np.arange(n), "bid_px_00": bid, "ask_px_00": ask,
        "bid_sz_00": bid_sz, "ask_sz_00": ask_sz, "bid_ct_00": 1, "ask_ct_00": 1,
        "symbol": "TEST",
    })


@pytest.fixture
def bbo_day():
    return make_bbo1s_day()
