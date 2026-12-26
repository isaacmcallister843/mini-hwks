import numpy as np
import pandas as pd

from minihawks.orderbook import IDLE, bbo1s_events, classify_states


def test_states_priority_and_idle():
    bid = [10.00, 10.01, 10.01, 10.01, 10.01, 10.01, 10.01]
    ask = [10.02, 10.03, 10.03, 10.03, 10.03, 10.03, 10.03]
    bsz = [100, 100, 200, 100, 100, 50, 50]
    asz = [100, 100, 50, 100, 100, 100, 100]
    # MU; both sizes change -> ask wins (ADNM); AUNM (+ BDNM, ask wins); idle; BDNM; idle
    assert list(classify_states(bid, ask, bsz, asz)) == [IDLE, 0, 2, 3, IDLE, 4, IDLE]


def test_bbo1s_events_from_file(tmp_path):
    """Regular hours only, idle seconds dropped, times in seconds."""
    n = 1200
    ts = pd.Timestamp("2024-01-02 14:20", tz="UTC") + pd.to_timedelta(np.arange(n), unit="s")
    size = np.where(np.arange(n) % 2 == 0, 100, 200)          # the bid size flips every second ...
    size[900:] = size[900]                                    # ... until second 900, then nothing
    df = pd.DataFrame({"ts_recv": ts.strftime("%Y-%m-%dT%H:%M:%S.000000000Z"), "bid_px_00": 10.0,
                       "ask_px_00": 10.02, "bid_sz_00": size, "ask_sz_00": 100})
    path = tmp_path / "day.csv.zst"
    df.to_csv(path, index=False, compression="zstd")
    ev = bbo1s_events(path)
    assert set(ev["state"]) == {"BDNM", "BUNM"}
    # the open (09:30) is second 600; its first row has no predecessor
    assert ev["ts_recv"].iloc[0] == ts[601] and len(ev) == 300
    assert ev["time_s"].iloc[0] == 0 and ev["time_s"].iloc[-1] == 299
