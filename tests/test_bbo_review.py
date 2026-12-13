"""Code review of the phase 1 pipeline.

``test_legacy_*`` tests reproduce each bug found in the original code (they
pass because the bug is there). The others check the rewrite is correct.
"""
import numpy as np
import pandas as pd
import pytest

from conftest import make_bbo1s_day
from minihawks._vendor.hawkeslib.model.python.p_mv_exp import mv_exp_fit_em_fix_theta, mv_exp_ll
from minihawks.bbo import (DEFAULT_A, DEFAULT_MU, BBOFeatureConfig, add_targets,
                           compute_day_features, default_bbo_model, fit_fixed_theta,
                           preprocess_bbo1s)
from minihawks.bbo import legacy as L
from minihawks.events import IDLE, classify_states
from minihawks.features import ofi_increments, residual_deltas, rolling_slope

NY = "America/New_York"


@pytest.fixture(scope="module")
def day():
    d = make_bbo1s_day(n=3000)
    d["ts_recv"] = pd.to_datetime(d["ts_recv"], utc=True).dt.tz_convert(NY)
    return d


@pytest.fixture(scope="module")
def legacy_run(day):
    return L.run_hawkes_on_day(day.copy())


# ------------------------------------------------------------------ legacy bugs
def test_legacy_uses_A_transposed(legacy_run):
    h = legacy_run
    R = h.current_state[0]                       # decayed sums per source type
    legacy_lam = np.sum(h.current_state * h.theta * h.a, axis=1) + h.mu
    hawkeslib_lam = h.mu + h.theta * (h.a.T @ R)  # lambda_k = mu_k + theta sum_j A[j,k] R_j
    assert np.allclose(legacy_lam, h.mu + h.theta * (h.a @ R))
    assert not np.allclose(legacy_lam, hawkeslib_lam)


def test_legacy_residual_window_half_zeros(legacy_run):
    buf = list(legacy_run.residual_buffer[0])
    assert len(buf) == legacy_run.residual_window
    assert sum(x == 0.0 for x in buf) >= len(buf) // 2 - 1


def test_legacy_time_stamps_are_shifted(day, legacy_run):
    f = L.get_feature_frames(legacy_run)
    mid = pd.Series(((day.bid_px_00 + day.ask_px_00) / 2).values, index=day.ts_recv.astype(str))
    assert not np.allclose(mid.reindex(f.time_stamp.values).values, f.mid_price.values)


def test_legacy_preprocess_drops_end_of_day(tmp_path):
    d = make_bbo1s_day(n=6000)
    ts = pd.Timestamp("2024-01-02 13:30", tz="UTC") + pd.to_timedelta(np.arange(6000), unit="s")
    d["ts_recv"] = ts.strftime("%Y-%m-%dT%H:%M:%S.000000000Z")
    p = tmp_path / "d.csv.zst"
    d.to_csv(p, index=False, compression="zstd")
    states, kept = L.BBO_1_preproccess(str(p))
    assert states.ts_recv_curr.iloc[-1] < kept.ts_recv.iloc[-1] - pd.Timedelta(minutes=10)
    new = preprocess_bbo1s(str(p), start="09:00", end="20:00")
    assert new.ts_recv.iloc[-1] >= kept.ts_recv.iloc[-1] - pd.Timedelta(seconds=5)


# ------------------------------------------------------------------ rewrite
def test_states_priority_and_idle():
    bid = [10.00, 10.01, 10.01, 10.01, 10.01, 10.01, 10.01]
    ask = [10.02, 10.03, 10.03, 10.03, 10.03, 10.03, 10.03]
    bsz = [100, 100, 200, 100, 100, 50, 50]
    asz = [100, 100, 50, 100, 100, 100, 100]
    # MU; both sizes change -> ask wins (ADNM); AUNM (+ BDNM, ask wins); idle; BDNM; idle
    assert list(classify_states(bid, ask, bsz, asz)) == [IDLE, 0, 2, 3, IDLE, 4, IDLE]


def test_ofi_matches_cont_kukanov_stoikov():
    #             bid up       ask down       both same, sizes change
    bid_px = [10.00, 10.01, 10.01, 10.01]
    ask_px = [10.03, 10.03, 10.02, 10.02]
    bid_sz = [100, 300, 300, 400]
    ask_sz = [200, 200, 500, 100]
    e = ofi_increments(bid_px, ask_px, bid_sz, ask_sz)
    # row 1: bid up -> +q_b(n) = 300; ask unchanged -> -200 + 200
    # row 2: bid unchanged -> 300 - 300; ask down -> -q_a(n) = -500
    # row 3: bid unchanged -> 400 - 300; ask unchanged -> -100 + 500
    assert list(e) == [0, 300, -500, 500]


def test_rolling_slope_equals_polyfit():
    y = np.random.default_rng(0).normal(size=50).cumsum()
    s = rolling_slope(y, 10)
    assert np.isnan(s[:9]).all()
    for i in [9, 20, 49]:
        assert np.isclose(s[i], np.polyfit(np.arange(10), y[i - 9:i + 1], 1)[0])


def test_engine_intensity_orientation_and_decay(day):
    f = compute_day_features(day)
    m = default_bbo_model()
    t = f.t_cur.to_numpy()
    ev = f.c_cur.to_numpy() != IDLE
    tq = t[200]
    # brute force with hawkeslib's convention, including an event at tq
    lam = DEFAULT_MU.copy()
    for tm, cm in zip(t[ev], f.c_cur.to_numpy()[ev]):
        if tm <= tq:
            lam += 0.1 * DEFAULT_A[cm] * np.exp(-0.1 * (tq - tm))
    got = f.loc[200, [f"lam_{s}" for s in ["MU", "MD", "ADNM", "AUNM", "BDNM", "BUNM"]]]
    assert np.allclose(got.to_numpy(float), lam)
    # idle rows decay: intensity on an idle row is below the previous row's
    idle = np.flatnonzero(~ev)
    i = idle[idle > 50][0]
    assert (f.loc[i, "lam_MU"] - DEFAULT_MU[0]) < (f.loc[i - 1, "lam_MU"] - DEFAULT_MU[0])


def test_residual_delta_near_one_under_true_model():
    """Time-rescaling theorem: simulate from the model, the compensator between
    same-type events is Exp(1), so delta should hover around 1."""
    m = default_bbo_model()
    t, c, _ = m.simulate(40000, random_state=2)
    d = residual_deltas(m, t, c, window=200)
    last = d[-1]
    assert np.all(np.abs(last - 1) < 0.25), last


def test_engine_rows_keep_their_timestamps(day):
    d = day.copy()
    d.loc[1000, "bid_px_00"] = np.nan
    f = compute_day_features(d)
    assert len(f) == len(d) - 1
    mid = pd.Series(((d.bid_px_00 + d.ask_px_00) / 2).values, index=d.ts_recv.astype(str))
    assert np.allclose(mid.reindex(f.time_stamp.values).values, f.mid_price.values)


def test_targets_look_forward_exactly():
    f = pd.DataFrame({"mid_price": np.arange(1.0, 21.0)})
    out = add_targets(f, dropna=False)
    assert out.loc[0, "avg_5_ticks"] == np.mean([2, 3, 4, 5, 6])
    assert out.loc[0, "5s_price_delta"] == 3.0
    assert np.isnan(out.loc[15, "avg_5_ticks"])


def test_fit_fixed_theta_matches_hawkeslib():
    m = default_bbo_model()
    t, c, _ = m.simulate(3000, random_state=4)
    T = t[-1] + 1
    ll_new, (mu, A, th) = fit_fixed_theta(t, c, theta=0.1, T=T)
    ll_old, (mu_o, A_o, _), _ = mv_exp_fit_em_fix_theta(t, c, T, 0.1, seed=0)
    # Same objective: our LL, evaluated by hawkeslib's own function, is at least as good.
    assert np.isclose(mv_exp_ll(t, c, mu, A, 0.1, T), ll_new, rtol=1e-9)
    assert ll_new >= ll_old - 1e-6


def test_engine_speed(day):
    import time
    s = time.time()
    compute_day_features(day)
    assert time.time() - s < 2.0      # legacy takes ~15 s for these 3000 rows
