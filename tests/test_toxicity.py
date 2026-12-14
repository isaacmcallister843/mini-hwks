import numpy as np
import pandas as pd
import pytest

from minihawks import MultiScaleHawkes, clone
from minihawks.events import EventType
from minihawks.synthetic import default_toy_model, toy_day
from minihawks.toxicity import (CostModel, DayData, HawkesFlowScorer, InsideSpreadQuoter,
                                TradeImbalanceScorer, WalkForwardStudy, add_markouts)

E = EventType


def _tl(rows):
    tl = pd.DataFrame(rows, columns=["t", "bid_px", "ask_px"])
    tl["mid"] = (tl.bid_px + tl.ask_px) / 2
    tl["spread"] = tl.ask_px - tl.bid_px
    return tl


def _ev(rows):
    return pd.DataFrame(rows, columns=["t", "etype", "size", "price", "bid_px_before",
                                       "ask_px_before"])


def test_quoter_rules():
    tl = _tl([(0.0, 10.00, 10.05), (5.0, 10.01, 10.05), (8.0, 10.00, 10.01)])
    ev = _ev([
        (1.0, E.MO_SELL, 100, 10.00, 10.00, 10.05),   # our bid 10.01 alone at top -> fill
        (1.1, E.MO_SELL, 100, 10.00, 10.00, 10.05),   # within latency of last fill -> no
        (5.5, E.MO_SELL, 100, 10.01, 10.01, 10.05),   # quote from book at 5.3: 10.02 alone -> fill
        (6.0, E.MO_BUY, 50, 10.05, 10.01, 10.05),     # our ask 10.04 alone -> fill, size capped
        (9.0, E.MO_SELL, 100, 10.00, 10.00, 10.01),   # spread 1 tick -> no quote
    ])
    f = InsideSpreadQuoter(latency=0.2).simulate_fills(ev, tl)
    assert list(f.t) == [1.0, 5.5, 6.0]
    assert list(f.px) == pytest.approx([10.01, 10.02, 10.04])
    assert list(f.side) == [1, 1, -1] and list(f["size"]) == [100, 100, 50]


def test_queue_rule_requires_trade_through():
    tl = _tl([(0.0, 10.00, 10.05)])
    # someone else already sits at 10.01, our quote equals the best bid
    at = _ev([(1.0, E.MO_SELL, 100, 10.01, 10.01, 10.05)])
    through = _ev([(1.0, E.MO_SELL, 300, 10.00, 10.01, 10.05)])
    q = InsideSpreadQuoter()
    assert len(q.simulate_fills(at, tl)) == 0
    assert len(q.simulate_fills(through, tl)) == 1


def test_markout_decomposition_adds_up():
    tl = _tl([(0.0, 10.00, 10.04), (10.0, 9.98, 10.02), (40.0, 9.98, 10.02)])
    fills = pd.DataFrame({"t": [1.0], "side": [1], "px": [10.01], "size": [100]})
    costs = CostModel(commission_per_share=0.003, clearing_per_share=0.0, maker_rebate_per_share=0.002)
    m = add_markouts(fills, tl, horizons=(5, 30), costs=costs).iloc[0]
    assert m.spread_capture == pytest.approx(0.01)          # mid 10.02 - 10.01
    assert m.adverse_30 == pytest.approx(-0.02)             # mid fell to 10.00
    assert m.gross_30 == pytest.approx(m.spread_capture + m.adverse_30)
    assert m.net_30 == pytest.approx(m.gross_30 + 0.002 - 0.003)
    assert m.adverse_5 == pytest.approx(0.0)


@pytest.fixture(scope="module")
def toy_days():
    return {d: toy_day(seed=d, T=3 * 3600) for d in range(5)}


@pytest.mark.parametrize("scorer", [HawkesFlowScorer(MultiScaleHawkes(n_types=6, betas=(1.0, 0.1))),
                                    TradeImbalanceScorer()])
def test_scores_ignore_the_future(toy_days, scorer):
    day = toy_days[0]
    sc = clone(scorer).fit([toy_days[1], toy_days[2]])
    fills = day.fills.iloc[:50]
    base = sc.score(day, fills)
    cut = day.events[day.events.t < fills.t.max()]          # delete everything after the last fill
    assert np.allclose(sc.score(DayData(cut, day.timeline, fills), fills), base)


def test_true_model_separates_toxic_fills():
    """The toy market has adverse selection built in; the true model must find it."""
    toy_days = {d: toy_day(seed=10 + d) for d in range(5)}
    sc = HawkesFlowScorer(horizon=5.0)
    sc.model_ = default_toy_model()
    sc.marks_ = type("M", (), {"transform": staticmethod(lambda s: np.ones(len(s)))})()
    fills = pd.concat([d.fills for d in toy_days.values()])
    tox = np.concatenate([sc.score(d, d.fills) for d in toy_days.values()])
    hi = tox > np.median(tox)
    adv = fills.adverse_5.to_numpy()
    assert np.nanmean(adv[~hi]) > np.nanmean(adv[hi]) + 0.0005


def test_walk_forward_uses_only_past_days(toy_days):
    study = WalkForwardStudy(TradeImbalanceScorer(), train_days=2)
    fills, summary = study.run(toy_days)
    assert set(fills.date) == {2, 3, 4}
    assert {"spread_capture_c", "adverse_c", "fees_c", "rebate_c", "net_c"} <= set(summary.columns)
    # changing a test day's outcomes must not change its threshold
    days2 = dict(toy_days)
    d4 = toy_days[4]
    days2[4] = DayData(d4.events, d4.timeline, d4.fills.assign(net_30=0.0))
    fills2, _ = WalkForwardStudy(TradeImbalanceScorer(), train_days=2).run(days2)
    assert np.allclose(fills.threshold, fills2.threshold)


def test_ladder_plus_one_agrees_with_inside_quoter():
    from minihawks.toxicity import LadderQuoter
    for seed in range(3):
        day = toy_day(seed=seed, T=2 * 3600)
        a = InsideSpreadQuoter(latency=0.5).simulate_fills(day.events, day.timeline)
        b = LadderQuoter(delta=1, latency=0.5).simulate_fills(day.events, day.timeline)
        assert len(a) == len(b) > 50
        assert np.allclose(a.px, b.px) and (a.side.to_numpy() == b.side.to_numpy()).all()
        assert (a["size"].to_numpy() == b["size"].to_numpy()).all()


def test_ladder_depth_and_fill_rules():
    from minihawks.toxicity import LadderQuoter
    tl = _tl([(0.0, 10.00, 10.05)])
    ev = _ev([
        (1.0, E.MO_SELL, 300, 9.98, 10.00, 10.05),   # sweeps 10.00, 9.99, 9.98
        (2.0, E.MO_SELL, 100, 10.00, 10.00, 10.05),  # only the touch
    ])
    prints = pd.DataFrame({"event_idx": [0, 0, 0, 1], "price": [10.00, 9.99, 9.98, 10.00],
                           "size": [100, 100, 100, 100]})
    # delta = -1: our bid 9.99. Pessimistic: needs a print below 9.99 -> first event only.
    f = LadderQuoter(delta=-1, latency=0.2).simulate_fills(ev, tl, prints)
    assert list(f.t) == [1.0] and f["size"].iloc[0] == 100 and f.px.iloc[0] == pytest.approx(9.99)
    # delta = -2: our bid 9.98. Pessimistic: nothing printed below 9.98; optimistic: fill.
    assert len(LadderQuoter(delta=-2, latency=0.2).simulate_fills(ev, tl, prints)) == 0
    assert len(LadderQuoter(delta=-2, latency=0.2, fill_rule="optimistic").simulate_fills(ev, tl, prints)) == 1
    # delta = 0: join the touch. Optimistic fills on both; pessimistic only on the sweep.
    assert len(LadderQuoter(delta=0, latency=0.2).simulate_fills(ev, tl, prints)) == 1
    assert len(LadderQuoter(delta=0, latency=0.2, fill_rule="optimistic").simulate_fills(ev, tl, prints)) == 2
