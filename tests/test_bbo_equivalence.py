"""``minihawks.bbo.legacy`` must reproduce the original notebook exactly."""
import numpy as np
import pandas as pd
import pytest

import _notebook_reference as ref
from minihawks import analysis, ml
from minihawks.bbo.legacy import BBO_1_preproccess, get_feature_frames, run_hawkes_on_day
from minihawks.data import load_bbo1s_day


def _notebook_day_loop(raw_day_df):
    # The loop exactly as written in the notebook's "Dataframe Construction" cell.
    hwk = ref.hawkes_system()
    for i in range(0, len(raw_day_df)):
        row = raw_day_df.loc[[i], :]
        hr = pd.to_datetime(row['ts_recv']).dt.hour.values[0]
        if (hr >= 8) and (hr <= 17):
            hwk.read_pd_raw(row_curr=row)
            hwk.update_features()
    return ref.get_feature_frames(hwk)


def test_feature_frames_match_notebook(bbo_day, tmp_path):
    path = tmp_path / "equs-mini-20240102.bbo-1s.csv.zst"
    bbo_day.to_csv(path, index=False, compression="zstd")

    raw = load_bbo1s_day(path)
    expected = _notebook_day_loop(raw.copy())
    got = get_feature_frames(run_hawkes_on_day(raw.copy()))

    assert len(got) > 100
    pd.testing.assert_frame_equal(got, expected)


def test_preprocess_matches_notebook(bbo_day, tmp_path):
    path = tmp_path / "day.csv.zst"
    bbo_day.to_csv(path, index=False, compression="zstd")
    s_new, d_new = BBO_1_preproccess(str(path))
    s_old, d_old = ref.BBO_1_preproccess(str(path))
    pd.testing.assert_frame_equal(s_new, s_old)
    pd.testing.assert_frame_equal(d_new, d_old)
    assert set(s_new["state"]) <= {"MU", "MD", "ADNM", "AUNM", "BDNM", "BUNM", "IDLE"}


def test_label_and_sampling_helpers_match():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"5s_price_delta": rng.normal(0, 0.02, 500), "x": rng.normal(size=500)})
    pd.testing.assert_frame_equal(ml.make_dir_labels(df, epsilon=0.015),
                                  ref.make_dir_labels(df, epsilon=0.015))
    lab = ml.make_dir_labels(df, epsilon=0.015)
    lab = lab[lab["dir"] != 0]
    pd.testing.assert_frame_equal(ml.quick_under_sample(lab), ref.quick_under_sample(lab))


def test_drop_correlated_matches_notebook_logic():
    rng = np.random.default_rng(2)
    a = rng.normal(size=300)
    df = pd.DataFrame({"exp_arrivals_h_MU": a, "lam_MU": a + rng.normal(0, .01, 300),
                       "spread": rng.normal(size=300)})
    assert analysis.drop_correlated(df.corr()) == ["lam_MU"]
