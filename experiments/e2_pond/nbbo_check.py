"""E2 validity check: were the simulated fills at the best price nationally, and do they
still make money when the fair value is the national mid instead of Nasdaq's?

National best bid and offer (NBBO) = best of Nasdaq's book and the top of book of 14 other
US venues (data/e2/nbbo). For each W2 fill of the one-tick-inside quote:

* at_nbbo: our price at least as good as every other venue's best on our side just before
  the fill (if not, a router would normally have sent the order elsewhere first);
* markouts against the NBBO mid: spread capture, adverse move and net at 5/30/120/300 s.

    .venv-arm\\Scripts\\python experiments/e2_pond/nbbo_check.py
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
from common.style import BLUE, GREEN, INK, INK2, ORANGE, RED, plt, save, setup_logging  # noqa: E402
from e1lib import day_clustered, load  # noqa: E402

from minihawks.toxicity import CostModel  # noqa: E402

RES, REP = HERE / "results", HERE / "report"
C = CostModel()


def venue_books(sym):
    out = []
    for p in sorted(Path("data/e2/nbbo").glob("*.csv.zst")):
        d = pd.read_csv(p)
        d = d[d.symbol == sym].sort_values("ts_recv")
        if not len(d):
            continue
        b = d.bid_px_00.where(d.bid_sz_00 > 0)
        a = d.ask_px_00.where(d.ask_sz_00 > 0)
        out.append((p.name.split(".mbp1")[0], d.ts_recv.to_numpy(np.int64), b.to_numpy(float), a.to_numpy(float)))
    return out


def asof(t, v, q, strict=True):
    i = np.searchsorted(t, q, side="left" if strict else "right") - 1
    return np.where(i >= 0, v[np.maximum(i, 0)], np.nan)


def main():
    log = setup_logging(RES / "nbbo_check.log", "nbbo")
    f = pd.read_pickle(RES / "confirm_fills.pkl")
    f = f[f.config == "inside"].copy()
    parts = []
    for sym, g in f.groupby("symbol"):
        books = venue_books(sym)
        for d, gg in g.groupby("date"):
            day = load(sym, d)
            tl = day["timeline"]
            tn = day["t0_ns"] + (tl["t"].to_numpy(float) * 1e9).astype(np.int64)
            q0 = day["t0_ns"] + (gg["t"].to_numpy(float) * 1e9).astype(np.int64)

            def nbbo(q, strict=True, other_only=False):
                bids = [] if other_only else [asof(tn, tl.bid_px.to_numpy(float), q, strict)]
                asks = [] if other_only else [asof(tn, tl.ask_px.to_numpy(float), q, strict)]
                for _, vt, vb, va in books:
                    bids.append(asof(vt, vb, q, strict))
                    asks.append(asof(vt, va, q, strict))
                with np.errstate(all="ignore"):
                    bb, ba = np.nanmax(np.vstack(bids), 0), np.nanmin(np.vstack(asks), 0)
                return bb, ba
            ob, oa = nbbo(q0, other_only=True)
            nb, na = nbbo(q0)
            side, px = gg.side.to_numpy(), gg.px.to_numpy(float)
            r = gg.copy()
            r["other_best_ours"] = np.where(side > 0, ob, oa)
            r["at_nbbo"] = np.where(side > 0, ~(ob > px + 1e-9), ~(oa < px - 1e-9))
            r["strictly_best"] = np.where(side > 0, ~(ob >= px - 1e-9), ~(oa <= px + 1e-9))
            mid0 = np.where(na > nb, (nb + na) / 2, np.nan)
            r["nbbo_spread_ticks"] = (na - nb) / 0.01
            r["nas_spread_ticks"] = r["spread_at_fill"] / 0.01
            r["capture_nbbo"] = side * (mid0 - px)
            for h in (5, 30, 120, 300):
                b_, a_ = nbbo(q0 + h * 10**9, strict=False)
                m = np.where(a_ > b_, (b_ + a_) / 2, np.nan)
                r[f"adverse_nbbo_{h}"] = side * (m - mid0)
                r[f"net_nbbo_{h}"] = side * (m - px) + C.maker_rebate_per_share - C.fees_per_share
            parts.append(r)
    r = pd.concat(parts, ignore_index=True)
    r.to_pickle(RES / "nbbo_fills.pkl")
    res = {"share_at_nbbo": float(r.at_nbbo.mean()), "share_strictly_best": float(r.strictly_best.mean()),
           "median_nbbo_spread_ticks": float(r.nbbo_spread_ticks.median()),
           "median_nasdaq_spread_ticks": float(r.nas_spread_ticks.median())}
    for lab, g in (("all", r), ("at_nbbo", r[r.at_nbbo]), ("not_at_nbbo", r[~r.at_nbbo])):
        x = {"fills_per_stock_day": len(g) / 80}
        x["capture_nbbo_c"] = day_clustered(g, "capture_nbbo")[0] * 100
        for h in (5, 30, 120, 300):
            m, se, t, nd = day_clustered(g, f"net_nbbo_{h}")
            x[f"net_nbbo_{h}_c"], x[f"net_nbbo_{h}_t"] = m * 100, t
            m2, _, t2, _ = day_clustered(g, f"net_{h}")
            x[f"net_nasdaq_{h}_c"], x[f"net_nasdaq_{h}_t"] = m2 * 100, t2
        x["per_name_net_nbbo_120_c"] = (g.groupby(["symbol", "date"]).net_nbbo_120.mean().groupby("symbol").mean() * 100).round(3).to_dict()
        x["per_name_share_at_nbbo"] = g.groupby("symbol").at_nbbo.mean().round(3).to_dict() if lab == "all" else None
        x["dollars_per_stock_day"] = float((g["size"] * g.net_nbbo_120).sum() / 80)
        res[lab] = x
    log.info(json.dumps(res, indent=1, default=float))

    syms = sorted(r.symbol.unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    x = np.arange(len(syms))
    a, b = res["all"]["per_name_net_nbbo_120_c"], res["at_nbbo"]["per_name_net_nbbo_120_c"]
    nq = r.groupby(["symbol", "date"]).net_120.mean().groupby("symbol").mean() * 100
    ax.bar(x - 0.27, [nq[s] for s in syms], 0.27, color=INK2, label="vs Nasdaq mid (pre-registered)")
    ax.bar(x, [a.get(s, np.nan) for s in syms], 0.27, color=BLUE, label="vs national mid, all fills")
    ax.bar(x + 0.27, [b.get(s, np.nan) for s in syms], 0.27, color=GREEN, label="vs national mid, only fills at the NBBO")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, syms)
    ax.set_ylabel("net after 120 s, cents/share")
    ax.set_title("Does the result survive a national fair value?")
    ax.legend(fontsize=7)
    ax = axes[1]
    sh = r.groupby("symbol").at_nbbo.mean()
    ax.bar(x, [sh[s] * 100 for s in syms], color=ORANGE)
    ax.set_xticks(x, syms)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of fills where our quote was the best price nationally")
    ax.set_title("Would a router have sent the order to us?")
    fig.tight_layout()
    save(fig, REP / "figs", "C3_nbbo_check")
    sp = REP / "summary.json"
    summ = json.loads(sp.read_text())
    summ["nbbo_check"] = res
    sp.write_text(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
