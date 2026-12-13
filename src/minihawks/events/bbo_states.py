"""The six top-of-book event states used in phase 1.

MU / MD: mid price moved up / down.
ADNM / AUNM: mid unchanged, best ask size went down / up.
BDNM / BUNM: mid unchanged, best bid size went down / up.
IDLE (-1): nothing at the top changed.

When the mid is unchanged and both sides' sizes changed, one label has to
win. The original code was inconsistent (the fitting code let the bid win,
the streaming code let the ask win). Here the ask wins everywhere, matching
the streaming code whose output fed the models.
"""
import numpy as np

STATES = ["MU", "MD", "ADNM", "AUNM", "BDNM", "BUNM"]
IDLE = -1

__all__ = ["STATES", "IDLE", "classify_states"]


def classify_states(bid_px, ask_px, bid_sz, ask_sz):
    """Vectorised state labels for consecutive quote snapshots.

    Row ``i`` is labelled by comparing it with row ``i - 1``; row 0 is IDLE.
    Returns an int array with values 0..5 (index into ``STATES``) or -1.
    """
    bid_px, ask_px = np.asarray(bid_px, float), np.asarray(ask_px, float)
    bid_sz, ask_sz = np.asarray(bid_sz, float), np.asarray(ask_sz, float)
    mid = (bid_px + ask_px) / 2
    out = np.full(len(mid), IDLE, dtype=np.int64)
    if len(mid) < 2:
        return out
    dm = mid[1:] - mid[:-1]
    da = ask_sz[1:] - ask_sz[:-1]
    db = bid_sz[1:] - bid_sz[:-1]
    # np.select takes the first matching condition: this is the priority order.
    out[1:] = np.select(
        [dm > 0, dm < 0, da < 0, da > 0, db < 0, db > 0],
        [0, 1, 2, 3, 4, 5],
        default=IDLE,
    )
    return out
