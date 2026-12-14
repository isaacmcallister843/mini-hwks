r"""R2-A inventory simulator: event-driven replay of one name over consecutive days.

State carried across days: inventory q (shares, FIFO lots with their buy day), cash, working orders.

* Clock: a decision every ``decision_every`` seconds and right after each own fill; an action
  takes effect ``latency`` seconds later. A working order is replaced only when the wanted price
  differs by at least one tick (or the side switches on/off, or the size must shrink). Every new
  order, replace and cancel counts as a message.
* Quotes (long-only): if the seen Nasdaq spread is at least ``s_min`` (ticks AND bp),
  bid = best bid of others + 1 tick for one lot (capped at ``Q_max`` - q) while q < Q_max and the
  flow filter allows; ask = best ask of others - 1 tick for min(q, lot) while q > 0. Never bid at
  or above our own ask.
* Fills (E2's registered rule): an aggressor order on our side fills us first when our price is
  strictly better than the displayed best just before it, or equal to it and the order printed
  through our price; size = min(our size, the order's size). Hidden-order prints are not in the
  event table and never fill us.
* Rivals: each time we post an improving quote, a rival reaction time is drawn from the Stage 0c
  Kaplan-Meier curve; from then until our next reprice a rival sits one tick ahead of us with the
  median rival size and is filled first. At the next decision we may re-improve one tick above
  the rival, at most 3 times per side per 10 minutes.
* End of day: X2 = stop quoting at 15:50 and sell everything market-on-close at the official
  closing-cross price (whole order at the 16:00 NBBO bid if our shares exceed 20% of the cross
  volume; no cross: carry). X3 = carry; lots older than 5 trading days are sold MOC (quoting
  continues on the rest). X1 (reference) = stop at 15:59 and sell at the Nasdaq bid, paying the
  taker fee. At the end of the sample, what is left is valued at the last NBBO bid.

``mode="e2"`` reproduces E2's InsideSpreadQuoter exactly (continuous decisions from the book seen
``latency`` seconds earlier, 100-share two-sided quote, 3-tick minimum spread, no inventory, no
rivals, no exits, side dark for ``latency`` after a fill).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import r2alib as L

EPS = L.TICK * 1e-3


@dataclass
class Config:
    s_ticks: int = 4
    s_bp: float = 10.0
    q_lots: int = 1
    eod: str = "X2"                 # X1 | X2 | X3
    filt: str = "none"              # none | cooloff | count | hawkes
    rivals: str = "none"            # none | empirical | double
    latency: float = 0.5
    decision_every: float = 5.0
    lot_dollars: float = 2000.0
    rebate: float = L.REBATE
    comm_per_fill: bool = False     # pessimistic commission minimum
    seed: int = 0
    max_reimprove: int = 3
    min_quote_life: float = 0.0     # optional minimum life of a quote before a replace (OER check)
    repro: bool = False             # E2 reproduction: 100-share two-sided quote, no inventory/rivals/exits,
                                    # decisions at every book change, side dark for `latency` after a fill

    def name(self):
        return (f"s{self.s_ticks}t{int(self.s_bp)}bp_Q{self.q_lots}_{self.eod}_{self.filt}")


@dataclass
class DayData:
    date: str
    t: np.ndarray            # events
    et: np.ndarray
    size: np.ndarray
    price: np.ndarray
    bid_before: np.ndarray
    ask_before: np.ndarray
    tl_t: np.ndarray         # Nasdaq timeline
    tl_bid: np.ndarray
    tl_ask: np.ndarray
    t_end: float             # 16:00 on the day clock
    t_1550: float
    t_1559: float
    cross: float
    cross_vol: int
    nbbo_bid_1600: float
    last_nbbo_bid: float
    first_mid: float
    last_mid: float
    hawkes_off: np.ndarray | None = None    # per decision-grid point: bid dark (hawkes filter)
    extra: dict = field(default_factory=dict)


def prepare_day(sym, date, root=L.CACHE, mbo_root=str(L.MBO), nbbo_dir=str(L.NBBO_DIR)):
    day = L.load(sym, date, root)
    ev = day["events"]
    tl = day["timeline"]
    cross, cvol, _ = L.closing_cross(sym, date, mbo_root)
    t_end = L.t_of(day, date, "16:00:00")
    q = np.array([L.ns_at(date, "16:00:00") - 1, L.ns_at(date, "15:59:59")])
    bb, _ = L.nbbo_at(sym, day, q, nbbo_dir=nbbo_dir)
    mid = ((tl.bid_px + tl.ask_px) / 2).to_numpy(float)
    ok = np.isfinite(mid) & (tl.ask_px.to_numpy(float) > tl.bid_px.to_numpy(float))
    return DayData(date=date, t=ev.t.to_numpy(float), et=ev.etype.to_numpy(), size=ev["size"].to_numpy(np.int64),
                   price=ev.price.to_numpy(float), bid_before=ev.bid_px_before.to_numpy(float),
                   ask_before=ev.ask_px_before.to_numpy(float), tl_t=tl.t.to_numpy(float),
                   tl_bid=tl.bid_px.to_numpy(float), tl_ask=tl.ask_px.to_numpy(float), t_end=t_end,
                   t_1550=L.t_of(day, date, "15:50:00"), t_1559=L.t_of(day, date, "15:59:00"),
                   cross=cross, cross_vol=int(cvol), nbbo_bid_1600=float(bb[0]) if np.isfinite(bb[0]) else float(bb[1]),
                   last_nbbo_bid=float(bb[1]) if np.isfinite(bb[1]) else float(bb[0]),
                   first_mid=float(mid[ok][0]) if ok.any() else np.nan, last_mid=float(mid[ok][-1]) if ok.any() else np.nan,
                   extra={"t0_ns": day["t0_ns"]})


class Book:
    """Seen Nasdaq book (others only) at any time on the day clock."""

    def __init__(self, d: DayData):
        self.d = d

    def at(self, t, strict=False):
        i = np.searchsorted(self.d.tl_t, t, side="left" if strict else "right") - 1
        if i < 0:
            return np.nan, np.nan
        return self.d.tl_bid[i], self.d.tl_ask[i]


def commission(shares, value):
    if shares <= 0:
        return 0.0
    return min(max(L.COMM_MIN, L.COMMISSION * shares), 0.01 * value)


class Sim:
    def __init__(self, cfg: Config, rival_curve=None, rival_size=1):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.rival_curve = rival_curve
        self.rival_size = max(int(rival_size), 1)
        self.factor = {"none": 0, "empirical": 1, "double": 2}[cfg.rivals]

    def _draw_rival(self):
        if self.factor == 0 or self.rival_curve is None or not len(self.rival_curve[0]):
            return np.inf
        times, surv = self.rival_curve[0], self.rival_curve[1]
        best = np.inf
        for _ in range(self.factor):
            u = self.rng.random()
            k = np.flatnonzero(surv <= u)
            best = min(best, float(times[k[0]]) if len(k) else np.inf)
        return best

    # --------------------------------------------------------------------------------- one run
    def run(self, days: list[DayData]):
        cfg = self.cfg
        lots = []                   # FIFO [shares, day_index, clock_time]
        cash = 0.0
        fills_all, day_rows = [], []
        prev_mark = np.nan
        for k, d in enumerate(days):
            q_start = int(sum(l[0] for l in lots))
            cash_start = cash
            book = Book(d)
            lot_px = d.first_mid if np.isfinite(d.first_mid) else d.last_mid
            lot = max(int(round(cfg.lot_dollars / lot_px)), 1) if np.isfinite(lot_px) else 1
            qmax = lot * cfg.q_lots
            if cfg.repro:
                lot, qmax = 100, 10 ** 12
            # ---- per-day state
            work = {1: None, -1: None}      # side -> [price, size, live_from]
            pend = {1: [], -1: []}          # side -> queue of (at, [price, size, at] or None=cancel)
            rival = {1: None, -1: None}     # side -> [price, remaining, live_from]
            reimp = {1: [], -1: []}
            last_bid_fill = -np.inf
            msgs = 0
            spread_cap = rebate = fees = exit_cost = 0.0
            day_fills = []
            filled_by_side = {1: 0, -1: 0}
            value_by_side = {1: 0.0, -1: 0.0}
            t_stop = {"X1": d.t_1559, "X2": d.t_1550, "X3": d.t_end, "none": d.t_end + 1e9}[cfg.eod]
            moc_qty = 0
            moc_done = False
            q_time_cap = 0.0
            q_last_t, q_cur = 0.0, q_start
            peak_cap = q_start * (lot_px if np.isfinite(lot_px) else 0)
            sells = (d.et == 1)
            buys = (d.et == 0)
            trade_idx = np.flatnonzero(sells | buys)
            tr_t = d.t[trade_idx]
            cs_sell = np.concatenate([[0], np.cumsum(sells[trade_idx])])
            cs_buy = np.concatenate([[0], np.cumsum(buys[trade_idx])])

            def q_now():
                return int(sum(l[0] for l in lots))

            def filter_off(tau):
                if cfg.filt == "none":
                    return False
                if cfg.filt == "cooloff":
                    return tau - last_bid_fill < 600.0
                if cfg.filt == "count":
                    lo = np.searchsorted(tr_t, tau - 1800.0, side="left")
                    hi = np.searchsorted(tr_t, tau, side="left")
                    ns, nb = cs_sell[hi] - cs_sell[lo], cs_buy[hi] - cs_buy[lo]
                    return (ns + nb) >= 3 and (ns - nb) / (ns + nb) >= 0.4
                if cfg.filt == "hawkes":
                    if d.hawkes_off is None:
                        return False
                    g = int(min(max(tau // cfg.decision_every, 0), len(d.hawkes_off) - 1))
                    return bool(d.hawkes_off[g])
                raise ValueError(cfg.filt)

            def intended(side):
                return pend[side][-1][1] if pend[side] else work[side]

            def decide(tau):
                nonlocal msgs
                q = q_now()
                bb, ba = book.at(tau)
                want = {1: None, -1: None}
                if tau < t_stop and np.isfinite(bb) and np.isfinite(ba) and ba > bb:
                    sp = ba - bb
                    mid = (ba + bb) / 2
                    ok = sp >= cfg.s_ticks * L.TICK - EPS and sp / mid * 1e4 >= cfg.s_bp - 1e-9
                    if ok:
                        avail = q - (moc_qty if not moc_done else 0)
                        if cfg.repro:
                            avail = 100
                        if avail > 0:
                            pa = round(ba - L.TICK, 2)
                            r = rival[-1]
                            cur = intended(-1)
                            if r is not None and r[2] <= tau and r[1] > 0 and cur is not None:
                                reimp[-1] = [x for x in reimp[-1] if tau - x < 600]
                                if len(reimp[-1]) < cfg.max_reimprove and r[0] - L.TICK > bb + EPS:
                                    pa = round(r[0] - L.TICK, 2)
                                    reimp[-1].append(tau)
                                else:
                                    pa = cur[0]
                            want[-1] = (pa, min(avail, lot))
                        if q < qmax and not filter_off(tau) and (cfg.eod != "X2" or tau < d.t_1550):
                            pb = round(bb + L.TICK, 2)
                            r = rival[1]
                            cur = intended(1)
                            if r is not None and r[2] <= tau and r[1] > 0 and cur is not None:
                                reimp[1] = [x for x in reimp[1] if tau - x < 600]
                                if len(reimp[1]) < cfg.max_reimprove and r[0] + L.TICK < ba - EPS:
                                    pb = round(r[0] + L.TICK, 2)
                                    reimp[1].append(tau)
                                else:
                                    pb = cur[0]
                            if want[-1] is None or pb < want[-1][0] - EPS:
                                want[1] = (pb, min(lot, qmax - q))
                for side in (1, -1):
                    cur = intended(side)
                    w = want[side]
                    if w is None and cur is None:
                        continue
                    if w is None:
                        pend[side].append((tau + cfg.latency, None))
                        msgs += 1
                        continue
                    if cur is None or abs(w[0] - cur[0]) >= L.TICK - EPS or w[1] < cur[1]:
                        if cur is not None and cfg.min_quote_life > 0 and tau - cur[2] < cfg.min_quote_life \
                                and not (w[1] < cur[1]):
                            continue
                        pend[side].append((tau + cfg.latency, [w[0], w[1], tau + cfg.latency]))
                        msgs += 1
                    elif w[1] > cur[1] and cur is work[side]:
                        cur[1] = w[1]          # size top-up without moving the price (counts as a modify)
                        msgs += 1

            def activate(t):
                for side in (1, -1):
                    while pend[side] and pend[side][0][0] <= t:
                        _, p = pend[side].pop(0)
                        if p is None:
                            work[side] = None
                            rival[side] = None
                            continue
                        moved = work[side] is None or abs(work[side][0] - p[0]) > EPS
                        work[side] = [p[0], p[1], p[2]]
                        if moved:
                            rt = self._draw_rival()
                            rival[side] = [round(p[0] + side * L.TICK, 2), self.rival_size, p[2] + rt] \
                                if np.isfinite(rt) else None

            def track_q(t):
                nonlocal q_time_cap, q_last_t, q_cur, peak_cap
                if q_cur >= qmax:
                    q_time_cap += max(t - q_last_t, 0.0)
                q_last_t = t
                q_cur = q_now()
                if np.isfinite(lot_px):
                    peak_cap = max(peak_cap, q_cur * lot_px)

            # ---- merged clock: decision grid and trade events
            grid = np.arange(0.0, d.t_end, cfg.decision_every)
            if cfg.repro:
                grid = np.unique(np.concatenate([grid, d.tl_t]))
            gi, ti = 0, 0
            n_tr = len(trade_idx)
            while gi < len(grid) or ti < n_tr:
                tg = grid[gi] if gi < len(grid) else np.inf
                tt = tr_t[ti] if ti < n_tr else np.inf
                # X3 / X2: fix the MOC quantity at 15:50
                tnext = min(tg, tt)
                if not moc_done and moc_qty == 0 and tnext >= d.t_1550 and cfg.eod in ("X2", "X3"):
                    if cfg.eod == "X2":
                        moc_qty = q_now()
                    else:
                        moc_qty = int(sum(l[0] for l in lots if k - l[1] >= 5))
                if tg <= tt:
                    activate(tg)
                    decide(tg)
                    gi += 1
                    continue
                i = trade_idx[ti]
                ti += 1
                activate(tt)
                side = 1 if d.et[i] == 1 else -1        # a sell hits bids: we buy
                w = work[side]
                if w is None or w[1] <= 0:
                    continue
                best = d.bid_before[i] if side == 1 else d.ask_before[i]
                if not np.isfinite(best):
                    continue
                p = w[0]
                if side == 1:
                    alone = p > best + EPS
                    through = abs(p - best) <= EPS and d.price[i] < p - EPS
                else:
                    alone = p < best - EPS
                    through = abs(p - best) <= EPS and d.price[i] > p + EPS
                if not (alone or through):
                    continue
                avail = int(d.size[i])
                r = rival[side]
                if r is not None and r[2] <= tt and r[1] > 0:
                    take = min(r[1], avail)
                    r[1] -= take
                    avail -= take
                if avail <= 0:
                    continue
                qty = int(min(w[1], avail))
                if side == -1 and not cfg.repro:
                    qty = min(qty, q_now() - (moc_qty if not moc_done else 0))
                if qty <= 0:
                    continue
                bb0, ba0 = book.at(tt, strict=True)
                mid0 = (bb0 + ba0) / 2
                spread_cap += side * (mid0 - p) * qty
                rebate += cfg.rebate * qty
                fees += (L.CLEARING + L.CAT_FEE) * qty + (L.SEC_FEE * p * qty if side == -1 else 0.0)
                if cfg.comm_per_fill:
                    fees += commission(qty, p * qty)
                filled_by_side[side] += qty
                value_by_side[side] += p * qty
                cash -= side * p * qty
                if side == 1:
                    if not cfg.repro:
                        lots.append([qty, k, k * 23400.0 + tt])
                    last_bid_fill = tt
                elif not cfg.repro:
                    rem = qty
                    while rem > 0 and lots:
                        x = min(rem, lots[0][0])
                        day_fills.append(("hold", (k * 23400.0 + tt) - lots[0][2], x))
                        lots[0][0] -= x
                        rem -= x
                        if lots[0][0] == 0:
                            lots.pop(0)
                w[1] -= qty
                if cfg.repro:
                    work[side] = None
                fills_all.append((d.date, tt, side, p, qty, mid0))
                track_q(tt)
                decide(tt)
            # ---- end of day
            track_q(d.t_end)
            if not cfg.comm_per_fill:
                for s in (1, -1):
                    fees += commission(filled_by_side[s], value_by_side[s])
            mark = d.last_mid
            exit_sh = 0
            if cfg.eod == "X1":
                qx = q_now()
                if qx > 0:
                    bb, _ = book.at(d.t_1559)
                    px = bb if np.isfinite(bb) else mark
                    exit_cost += qx * (mark - px)
                    fees += commission(qx, px * qx) + (L.TAKE_FEE + L.CLEARING + L.CAT_FEE) * qx + L.SEC_FEE * px * qx
                    cash += px * qx
                    for l in lots:
                        day_fills.append(("hold", (k * 23400.0 + d.t_1559) - l[2], l[0]))
                    lots = []
                    exit_sh = qx
            elif cfg.eod in ("X2", "X3") and moc_qty > 0 and np.isfinite(d.cross):
                qx = min(moc_qty, q_now())
                if qx > 0:
                    px = d.cross if qx <= 0.2 * max(d.cross_vol, 0) else d.nbbo_bid_1600
                    if not np.isfinite(px):
                        px = d.cross
                    exit_cost += qx * (mark - px)
                    fees += commission(qx, px * qx) + (L.CLOSE_CROSS_FEE + L.CLEARING + L.CAT_FEE) * qx + L.SEC_FEE * px * qx
                    cash += px * qx
                    rem = qx
                    if cfg.eod == "X3":   # sell the aged lots first
                        lots.sort(key=lambda l: l[1])
                    while rem > 0 and lots:
                        x = min(rem, lots[0][0])
                        day_fills.append(("hold", (k * 23400.0 + d.t_end) - lots[0][2], x))
                        lots[0][0] -= x
                        rem -= x
                        if lots[0][0] == 0:
                            lots.pop(0)
                    exit_sh = qx
            q_end = q_now()
            last = k == len(days) - 1
            eos_cost = 0.0
            if last and q_end > 0:
                px = d.last_nbbo_bid if np.isfinite(d.last_nbbo_bid) else mark
                eos_cost = q_end * (mark - px)
                end_value = q_end * px
            else:
                end_value = q_end * mark
            start_value = q_start * (prev_mark if np.isfinite(prev_mark) else d.first_mid)
            # fees and the rebate are kept out of `cash` above; book them here
            total = (cash - cash_start) + end_value - start_value + rebate - fees
            overnight = q_start * (d.first_mid - prev_mark) if (q_start and np.isfinite(prev_mark)) else 0.0
            intraday = total - spread_cap - rebate + fees + exit_cost + eos_cost - overnight
            holds = [h for h in day_fills if h[0] == "hold"]
            day_rows.append({"date": d.date, "pnl": total, "spread_captured": spread_cap, "rebate": rebate,
                             "fees": -fees, "intraday_move": intraday, "overnight_move": overnight,
                             "eod_exit_cost": -exit_cost, "eos_exit_cost": -eos_cost,
                             "fills": int(sum(1 for f in fills_all if f[0] == d.date)),
                             "bought": filled_by_side[1], "sold": filled_by_side[-1], "moc_shares": exit_sh,
                             "round_trip_shares": min(filled_by_side[1] + q_start, filled_by_side[-1] + exit_sh),
                             "hold_share_seconds": float(sum(h[1] * h[2] for h in holds)),
                             "held_shares_closed": int(sum(h[2] for h in holds)),
                             "share_time_at_cap": q_time_cap / max(d.t_end, 1.0), "messages": msgs,
                             "q_start": q_start, "q_end": q_end, "peak_capital": peak_cap,
                             "lot": lot, "qmax_notional": cfg.q_lots * cfg.lot_dollars,
                             "no_cross": not np.isfinite(d.cross)})
            prev_mark = mark
        return pd.DataFrame(day_rows), pd.DataFrame(fills_all, columns=["date", "t", "side", "px", "size", "mid"])


# ------------------------------------------------------------------------- E2 reproduction mode
def e2_fills(d: DayData, latency=0.5, quote_size=100, min_spread_ticks=3):
    """E2's InsideSpreadQuoter, re-implemented on DayData (no inventory, rivals or exits)."""
    tick = L.TICK
    trades = np.flatnonzero((d.et == 0) | (d.et == 1))
    rows = []
    next_live = {1: -np.inf, -1: -np.inf}
    for i in trades:
        tt = d.t[i]
        j = np.searchsorted(d.tl_t, tt - latency, side="right") - 1
        if j < 0:
            continue
        sb, sa = d.tl_bid[j], d.tl_ask[j]
        if not ((sa - sb) >= min_spread_ticks * tick - EPS):
            continue
        if d.et[i] == 1:
            side, ours, best = 1, sb + tick, d.bid_before[i]
            alone = ours > best + EPS
            through = abs(ours - best) <= EPS and d.price[i] < ours - EPS
        else:
            side, ours, best = -1, sa - tick, d.ask_before[i]
            alone = ours < best - EPS
            through = abs(ours - best) <= EPS and d.price[i] > ours + EPS
        if not (alone or through) or tt < next_live[side]:
            continue
        rows.append((tt, side, ours, min(quote_size, int(d.size[i])), i))
        next_live[side] = tt + latency
    return pd.DataFrame(rows, columns=["t", "side", "px", "size", "event_idx"])
