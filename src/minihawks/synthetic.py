"""A toy market for testing the direction 1 pipeline before paying for data.

Events come from a 6-type MultiScaleHawkes process (types as in
``minihawks.events.EventType``) and drive a one-level book measured in ticks:

* a market sell trades at the bid and, with probability ``p_move``, has
  permanent impact: the whole quote shifts down one tick (buys mirror this);
* a limit order improves its side by one tick with a probability that grows
  with the spread (so the spread mean-reverts), otherwise joins the level;
* a cancel at the best empties the level with probability ``p_move``.

Self-exciting runs of market sells therefore push the price down right after
a bid fill: adverse selection is built in. A working toxicity filter must
find it here. Finding nothing here means the pipeline is broken; finding
something here proves nothing about real markets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .events.types import EventType
from .hawkes import MultiScaleHawkes
from .toxicity.costs import CostModel
from .toxicity.markout import add_markouts
from .toxicity.quoting import InsideSpreadQuoter
from .toxicity.study import DayData

__all__ = ["default_toy_model", "simulate_toy_market", "toy_day"]


def default_toy_model(betas=(1.0, 0.1)) -> MultiScaleHawkes:
    D, K = len(EventType), len(betas)
    E = EventType
    a = np.zeros((D, D, K))
    a[E.MO_BUY, E.MO_BUY] = [0.35, 0.10]      # aggressive flow herds
    a[E.MO_SELL, E.MO_SELL] = [0.35, 0.10]
    a[E.CX_ASK, E.MO_BUY] = [0.15, 0.0]       # liquidity providers flee the side being hit
    a[E.CX_BID, E.MO_SELL] = [0.15, 0.0]
    a[E.LO_BID, E.MO_SELL] = [0.10, 0.05]     # refill after trades
    a[E.LO_ASK, E.MO_BUY] = [0.10, 0.05]
    a[E.LO_BID, E.LO_BID] = [0.2, 0.05]
    a[E.LO_ASK, E.LO_ASK] = [0.2, 0.05]
    a[E.LO_BID, E.CX_BID] = [0.15, 0.0]
    a[E.LO_ASK, E.CX_ASK] = [0.15, 0.0]
    mu = np.array([0.03, 0.03, 0.08, 0.08, 0.05, 0.05])
    return MultiScaleHawkes.from_params(mu, a, betas=betas)


def simulate_toy_market(T=6.5 * 3600, model: MultiScaleHawkes | None = None, tick=0.01,
                        start_px=20.00, start_spread_ticks=5, p_move=0.35, seed=None,
                        day="2025-01-02", surprise_impact: bool = False) -> pd.DataFrame:
    """Return ``(events, timeline)`` shaped like the real pipeline's, with ``t`` in
    seconds since the open (see :func:`minihawks.toxicity.prepare_day`).

    ``surprise_impact=True``: a market order's chance of moving the price is
    ``min(0.95, p_move * 2 * mu / lambda)`` for its own type, so an order that
    arrives out of a quiet book (low ``exc_same``) moves the price more."""
    rng = np.random.default_rng(seed)
    model = model or default_toy_model()
    # Unmarked dynamics; sizes are drawn independently (the toy does not test marks).
    t, c, _ = model.simulate(T, random_state=rng.integers(1 << 31))
    p_mo = np.full(len(t), p_move)
    if surprise_impact and len(t):
        from .hawkes import core
        R = core.excitation_sums(t, c, np.ones(len(t)), model._b, model.n_types)
        lam = model.mu_[c] + np.einsum("njk,njk->n", model.alpha_[c], R * model._b)
        p_mo = np.minimum(0.95, p_move * 2 * model.mu_[c] / lam)
    w = rng.choice([100, 100, 100, 200, 300, 500, 1000], size=len(t))
    bid = round(start_px / tick)
    ask = bid + start_spread_ticks
    rows = []
    E = EventType
    for ti, ci, wi, pm in zip(t, c, w, p_mo):
        b0, a0 = bid, ask
        px = np.nan
        if ci == E.MO_SELL:
            px = bid
            if rng.random() < pm:         # permanent impact: whole quote shifts down
                bid -= 1
                ask -= 1
        elif ci == E.MO_BUY:
            px = ask
            if rng.random() < pm:
                bid += 1
                ask += 1
        elif ci == E.LO_BID:
            if ask - bid > 1 and rng.random() < min(1.0, (ask - bid - 1) / 5):
                bid += 1
            px = bid
        elif ci == E.LO_ASK:
            if ask - bid > 1 and rng.random() < min(1.0, (ask - bid - 1) / 5):
                ask -= 1
            px = ask
        elif ci == E.CX_BID:
            px = bid
            if rng.random() < p_move:
                bid -= 1
        elif ci == E.CX_ASK:
            px = ask
            if rng.random() < p_move:
                ask += 1
        rows.append((ti, int(ci), wi, px * tick, b0 * tick, a0 * tick, bid * tick,
                     ask * tick))
    ev = pd.DataFrame(rows, columns=["t", "etype", "size", "price", "bid_px_before",
                                     "ask_px_before", "bid_px", "ask_px"])
    t0 = pd.Timestamp(f"{day} 09:30", tz="America/New_York").value
    ev.insert(0, "ts", (t0 + ev["t"] * 1e9).astype("int64"))
    timeline = pd.DataFrame({"ts": ev["ts"], "t": ev["t"], "bid_px": ev["bid_px"],
                             "bid_sz": 100.0, "ask_px": ev["ask_px"], "ask_sz": 100.0})
    timeline["mid"] = (timeline["bid_px"] + timeline["ask_px"]) / 2
    timeline["spread"] = timeline["ask_px"] - timeline["bid_px"]
    events = ev.drop(columns=["bid_px", "ask_px"])
    return events, timeline


def toy_day(seed=0, T=6.5 * 3600, quoter=None, costs=CostModel(), horizons=(5, 30, 120),
            **market_kwargs) -> DayData:
    """One simulated day, run through the same quoting and markout steps as real data."""
    events, timeline = simulate_toy_market(T=T, seed=seed, **market_kwargs)
    fills = (quoter or InsideSpreadQuoter()).simulate_fills(events, timeline)
    return DayData(events, timeline, add_markouts(fills, timeline, horizons, costs))
