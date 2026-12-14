"""E2 stress tests on the W2 confirmation data already on disk (no new spend).

1. Exit costs: close every fill after h seconds by crossing the national spread (sell at
   the NBBO bid / buy at the NBBO ask) paying taker costs, instead of marking at the mid.
2. Inventory: quote both sides all day with a position limit (+-L shares); a side goes
   dark at the limit; flatten at the NBBO at 15:59 crossing the spread. Daily P&L.
3. Fill realism: (a) a rival pennies one tick ahead of the touch too and is filled first
   (we fill only from shares beyond the first 100 of each market order); (b) quotes set from
   a 2 s old book; (c) join the touch (delta 0) with the pessimistic queue rule.
4. Capacity: shares per name-day at quote sizes 100, 300 and 1000.

    .venv-arm\\Scripts\\python experiments/e2_pond/stress.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "e1_quote_depth"))
sys.path.insert(0, str(HERE))
from common.style import BLUE, GREEN, INK, INK2, ORANGE, RED, VIOLET, mean_se_t, plt, save, setup_logging  # noqa: E402
from e1lib import dates, day_clustered, load, with_markouts  # noqa: E402
from nbbo_check import asof, venue_books  # noqa: E402

from minihawks.toxicity import CostModel, InsideSpreadQuoter, LadderQuoter  # noqa: E402

RES, REP = HERE / "results", HERE / "report"
PRE = ["DJCO", "QVCGP", "DHIL", "OBT", "BFC", "PLPC", "UTF", "BHFAL"]
W2 = ("2025-03-17", "2025-03-28")
C = CostModel()
MAKER = C.maker_rebate_per_share - C.fees_per_share          # +0.20 - 0.37 c
TAKER = -(0.0030 + C.fees_per_share)                         # pay 0.30 c take fee + 0.37 c
LIMITS = (100, 300, 1000)


class Nbbo:
    def __init__(self, day, books):
        tl = day["timeline"]
        self.t0 = day["t0_ns"]
        self.tn = self.t0 + (tl["t"].to_numpy(float) * 1e9).astype(np.int64)
        self.nb, self.na = tl.bid_px.to_numpy(float), tl.ask_px.to_numpy(float)
        self.books = books

    def at(self, t_sec):
        q = self.t0 + (np.atleast_1d(np.asarray(t_sec, float)) * 1e9).astype(np.int64)
        bids, asks = [asof(self.tn, self.nb, q, False)], [asof(self.tn, self.na, q, False)]
        for _, vt, vb, va in self.books:
            bids.append(asof(vt, vb, q, False))
            asks.append(asof(vt, va, q, False))
        with np.errstate(all="ignore"):
            return np.nanmax(np.vstack(bids), 0), np.nanmin(np.vstack(asks), 0)


def inventory_day(f, nb, end_t, limit):
    """Sequential fills with a position cap; flatten at the NBBO at end_t. Returns P&L in $."""
    pos, cash, shares = 0, 0.0, 0
    for t, side, px, size in zip(f.t, f.side, f.px, f["size"]):
        room = limit - pos if side > 0 else limit + pos
        q = int(min(size, max(room, 0)))
        if q <= 0:
            continue
        pos += side * q
        cash += -side * px * q + MAKER * q
        shares += q
    b, a = nb.at([end_t])
    exit_px = b[0] if pos > 0 else a[0]
    if pos != 0 and not np.isfinite(exit_px):
        exit_px = np.nan
    cash += pos * exit_px + TAKER * abs(pos) if pos != 0 else 0.0
    return cash, shares, abs(pos)


def main():
    log = setup_logging(RES / "stress.log", "stress")
    rows_exit, rows_inv, rows_fill, rows_cap = [], [], [], []
    for sym in PRE:
        books = venue_books(sym)
        for d in dates(sym):
            if not (W2[0] <= d <= W2[1]):
                continue
            day = load(sym, d)
            nb = Nbbo(day, books)
            ev, tl, pr = day["events"], day["timeline"], day["prints"]
            end_t = float(tl["t"].iloc[-1]) - 30.0
            base = InsideSpreadQuoter(latency=0.5).simulate_fills(ev, tl)
            f = with_markouts(base, day) if len(base) else base
            # 1. exit by crossing the NBBO after h seconds
            for h in (30, 120, 300):
                if not len(f):
                    continue
                b, a = nb.at(f.t + h)
                exit_px = np.where(f.side > 0, b, a)
                pnl = f.side * (exit_px - f.px) + MAKER + TAKER
                rows_exit.append(pd.DataFrame({"symbol": sym, "date": d, "h": h, "pnl": pnl, "size": f["size"]}))
            # 2. inventory with limits
            for L in LIMITS:
                big = InsideSpreadQuoter(latency=0.5, quote_size=L).simulate_fills(ev, tl)
                cash, sh, open_ = inventory_day(big, nb, end_t, L) if len(big) else (0.0, 0, 0)
                rows_inv.append({"symbol": sym, "date": d, "limit": L, "pnl_usd": cash, "shares": sh,
                                 "open_at_close": open_})
                rows_cap.append({"symbol": sym, "date": d, "quote_size": L,
                                 "shares": int(big["size"].sum()) if len(big) else 0})
            # 3. fill realism variants
            variants = {"baseline": f}
            if len(f):
                tsz = ev["size"].to_numpy()[f.event_idx.to_numpy()]
                rival = f.assign(size=np.minimum(100, np.maximum(tsz - 100, 0)))
                variants["rival_ahead"] = rival[rival["size"] > 0]
            lat2 = InsideSpreadQuoter(latency=2.0).simulate_fills(ev, tl)
            variants["latency_2s"] = with_markouts(lat2, day) if len(lat2) else lat2
            d0 = LadderQuoter(delta=0, latency=0.5).simulate_fills(ev, tl, pr)
            variants["join_touch_pess"] = with_markouts(d0, day) if len(d0) else d0
            for k, v in variants.items():
                if len(v):
                    rows_fill.append(v.assign(symbol=sym, date=d, variant=k))
        log.info("%s done", sym)
    ex = pd.concat(rows_exit, ignore_index=True)
    inv = pd.DataFrame(rows_inv)
    fl = pd.concat(rows_fill, ignore_index=True)
    cap = pd.DataFrame(rows_cap)
    res = {"exit_by_crossing": {}, "inventory": {}, "fill_realism": {}, "capacity": {}}
    for h, g in ex.groupby("h"):
        m, se, t, nd = day_clustered(g, "pnl")
        res["exit_by_crossing"][int(h)] = {"net_c": m * 100, "t": t,
                                           "usd_per_stock_day": float((g.pnl * g["size"]).sum() / 80)}
    for L, g in inv.groupby("limit"):
        x = g.pnl_usd.to_numpy()
        m, se, t = mean_se_t(x)
        res["inventory"][int(L)] = {
            "mean_usd_per_stock_day": m, "t": t, "median": float(np.median(x)), "worst_day_usd": float(x.min()),
            "best_day_usd": float(x.max()), "share_days_positive": float((x > 0).mean()),
            "mean_shares_per_day": float(g.shares.mean()), "mean_open_at_close": float(g.open_at_close.mean()),
            "by_name_usd_per_day": g.groupby("symbol").pnl_usd.mean().round(2).to_dict(),
            "portfolio_daily_usd": g.groupby("date").pnl_usd.sum().round(2).to_dict()}
    for k, g in fl.groupby("variant"):
        g = g.dropna(subset=["net_120"])
        m, se, t, nd = day_clustered(g, "net_120")
        per = g.groupby(["symbol", "date"]).net_120.mean().groupby("symbol").mean()
        res["fill_realism"][k] = {"net_120_c": m * 100, "t": t, "fills_per_stock_day": len(g) / 80,
                                  "names_positive": int((per > 0).sum()),
                                  "usd_per_stock_day": float((g["size"] * g.net_120).sum() / 80)}
    for qs, g in cap.groupby("quote_size"):
        res["capacity"][int(qs)] = {"shares_per_stock_day": float(g.shares.mean()),
                                    "by_name": g.groupby("symbol").shares.mean().round(0).to_dict()}
    log.info(json.dumps(res, indent=1, default=float))

    # figures
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    labs = ["mark at mid\n(pre-registered)"] + [f"cross NBBO\nafter {h} s" for h in (30, 120, 300)]
    sp = json.loads((REP / "summary.json").read_text())
    vals = [sp["step2"]["inside"]["net_120_c"]] + [res["exit_by_crossing"][h]["net_c"] for h in (30, 120, 300)]
    ts_ = [sp["step2"]["inside"]["net_120_t"]] + [res["exit_by_crossing"][h]["t"] for h in (30, 120, 300)]
    ax.bar(range(4), vals, color=[INK2, BLUE, BLUE, BLUE])
    for i, (v, t) in enumerate(zip(vals, ts_)):
        ax.text(i, v, f"{v:+.1f}c\nt={t:.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(4), labs, fontsize=8)
    ax.set_ylabel("cents per share, round trip")
    ax.set_title("Paying to get out: exit by crossing the national spread")
    ax = axes[1]
    for k, L in enumerate(LIMITS):
        x = np.sort(inv[inv.limit == L].pnl_usd.to_numpy())
        ax.plot(x, np.linspace(0, 1, len(x)), color=[BLUE, ORANGE, VIOLET][k], label=f"limit {L} sh")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlabel("P&L per name-day, $ (flatten at 15:59 crossing the NBBO)")
    ax.set_ylabel("share of name-days")
    ax.set_title("Daily P&L distribution with inventory")
    ax.legend(fontsize=8)
    ax = axes[2]
    ks = ["baseline", "rival_ahead", "latency_2s", "join_touch_pess"]
    v = [res["fill_realism"][k]["net_120_c"] for k in ks]
    se = [abs(res["fill_realism"][k]["net_120_c"] / res["fill_realism"][k]["t"]) for k in ks]
    ax.bar(range(4), v, yerr=[1.96 * s for s in se], color=[INK2, ORANGE, RED, GREEN], capsize=3)
    for i, k in enumerate(ks):
        ax.text(i, 0.3, f"{res['fill_realism'][k]['fills_per_stock_day']:.0f} fills/day", ha="center", fontsize=7)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(4), ["as registered", "rival ahead\nof us", "2 s old\nquotes", "join the touch\n(queue-pessimistic)"], fontsize=8)
    ax.set_ylabel("net at 120 s, cents/share")
    ax.set_title("Fill-realism sensitivity")
    fig.tight_layout()
    save(fig, REP / "figs", "C4_stress")
    sp["stress"] = res
    (REP / "summary.json").write_text(json.dumps(sp, indent=1, default=float))


if __name__ == "__main__":
    main()
