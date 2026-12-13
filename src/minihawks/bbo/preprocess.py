"""Phase 1 fitting data: the non-idle seconds of a BBO-1s day, and the fixed-theta fit."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.bbo import QUOTE_COLS, load_bbo1s_day
from ..events.bbo_states import IDLE, STATES, classify_states
from ..hawkes import MultiScaleHawkes

__all__ = ["preprocess_bbo1s", "params_to_entry", "fit_fixed_theta"]


def preprocess_bbo1s(day, start="09:30", end="16:00", tz="America/New_York"):
    """Event list for fitting: one row per non-idle second.

    ``day`` is a path or a frame from :func:`load_bbo1s_day`. Returns columns
    ``ts_recv, state (name), state_id (0..5), mid, time_s`` where ``time_s`` is
    seconds since the first kept row.

    Differences from the original ``BBO_1_preproccess`` (see bbo/legacy.py):
    uses regular hours instead of "hour > 8, skip 100 rows", keeps the whole
    day (the original's ``.loc[1:len]`` dropped its end), and uses the same
    state priority as the feature engine.
    """
    df = load_bbo1s_day(day, tz) if not isinstance(day, pd.DataFrame) else day.copy()
    df = df.dropna(subset=QUOTE_COLS)
    if df["ts_recv"].dt.tz is None:
        df["ts_recv"] = df["ts_recv"].dt.tz_localize("UTC").dt.tz_convert(tz)
    df = df.set_index("ts_recv").between_time(start, end, inclusive="left").reset_index()
    sid = classify_states(*(df[c].to_numpy() for c in QUOTE_COLS))
    out = pd.DataFrame({
        "ts_recv": df["ts_recv"],
        "state_id": sid,
        "mid": (df["bid_px_00"] + df["ask_px_00"]).to_numpy() / 2,
    })
    out = out[out["state_id"] != IDLE].reset_index(drop=True)
    out.insert(1, "state", np.array(STATES)[out["state_id"]])
    out["time_s"] = (out["ts_recv"] - out["ts_recv"].iloc[0]).dt.total_seconds()
    return out


def params_to_entry(params):
    """Flatten (mu, A, theta) into a dict, as the parameter survey stored them."""
    mu_base, alpha, theta = params[0], params[1], params[2]
    record = {f"{i}{j}": alpha[i, j]
              for i in range(alpha.shape[0]) for j in range(alpha.shape[1])}
    for i in range(len(mu_base)):
        record['mu_' + str(i)] = mu_base[i]
    record['theta'] = theta
    return record


def fit_fixed_theta(t, c, theta, T=None, n_types=None, **fit_kwargs):
    """Fixed-theta EM for the single-exponential model, in hawkeslib's convention.

    Returns ``(loglik, (mu, A, theta))`` with ``A[source, target]``, the same
    as ``MultivariateExpHawkesProcess.fit_const_theta`` + ``get_params``. It
    uses the vectorised EM in :class:`MultiScaleHawkes` with one time scale,
    which is much faster than hawkeslib's per-event Python loop and runs to
    a tighter tolerance (hawkeslib's ``reltol=1e-5`` stops EM early, which
    biases the baseline down and the branching ratio up).
    """
    t = np.asarray(t, float)
    c = np.asarray(c, np.int64)
    D = int(n_types or c.max() + 1)
    T = float(t[-1] + 1.0) if T is None else float(T)
    m = MultiScaleHawkes(n_types=D, betas=(theta,), **fit_kwargs).fit(t, c, T=T)
    A = m.alpha_[:, :, 0].T          # alpha[target, source] -> A[source, target]
    return m.loglik_, (m.mu_.copy(), A, float(theta))
