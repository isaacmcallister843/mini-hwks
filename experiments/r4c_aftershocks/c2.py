"""R4-C step C2 (development block, walk-forward): does the Hawkes state predict returns, and does it beat counting?

    .venv-arm\\Scripts\\python experiments/r4c_aftershocks/c2.py

Runs only because the C2 gate in report/summary.json passed (condition b). Signals at 15:50 from events through
slot 6 (15:00); Hawkes parameters refitted monthly on earlier development days; first scored month = the fourth.
C0's signed peer path at h = 8 was negative (-2.8 bp, t -0.73), read as "reversal", so B1 and B3 are flipped once
here, before any rule is scored (G carries its own sign). Writes the C2 block of report/summary.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "r3_task0_panel"))
sys.path.insert(0, str(HERE.parent / "r3a_night_shift"))
import c01  # noqa: E402
from c01 import BETAS, MODELS, NT, build_events, clean, core, load, mask_of, precompute, window, fit  # noqa: E402
from common.style import BLUE, GREEN, INK2, ORANGE, RED, VIOLET, plt, save, setup_logging  # noqa: E402
import analysis as r3a  # noqa: E402
import r3lib  # noqa: E402

RES, REP = HERE / "results", HERE / "report"
FIG = REP / "figs"
FLIP = -1.0          # C0 found reversal at h = 8 -> B1 and B3 flipped (decided from C0 before any rule is scored)


def signals(d, log):
    ev = build_events(d)
    pre = precompute(d, ev)
    N, D, K = d["N"], d["D"], d["K"]
    months = list(d["months"])
    first = d["tend"][np.argmax(d["SV"].any(axis=1))] - d["slot_len"][0]
    a = float(np.floor(first))
    t0 = np.arange(D) + d["slot_end"][6]                       # 15:00 of each day
    din = d["slot_len"][7]
    dout = {"night": din + d["slot_len"][0], "day": din + 1.0}
    # states at 15:00 (events of slot 6 included) for every stock and day
    St = np.stack([core.states_at(*ev[i], BETAS, NT, t0, include_equal=True) for i in range(N)], axis=1)   # (D, N, 6, 3)
    G = {h: np.full((D, N), np.nan) for h in dout}
    params = {}
    for mi, m in enumerate(months):
        if mi < 3:
            continue
        ds = np.flatnonzero(d["month_of_day"] == mi)
        W = window(d, pre, a, float(ds[0]), np.arange(N), mask_of(MODELS["M3"]))
        mu, al = fit(W)
        params[m] = {"alpha_up_minus_down": (al[0] - al[1]).tolist()}
        for h, dt in dout.items():
            wgt = np.exp(-BETAS * din) - np.exp(-BETAS * dt)                 # (3,)
            G[h][ds] = np.einsum("jb,dnjb,b->dn", al[0] - al[1], St[ds], wgt)
        log.info("C2 walk-forward fit for %s on %d shocks", m, len(W["c"]))
    # B1, B2, B3 at 15:00
    E = d["e"]                                                   # (D, N, 8) slot excess returns
    span = np.nansum(E[:, :, :7], axis=2)                       # yesterday's close to 15:00
    span[np.isnan(E[:, :, :7]).all(axis=2)] = np.nan
    P = d["peers"][d["month_of_day"]]                            # (D, N, 10)
    has = P[:, :, 0] >= 0
    Pm = np.where(P >= 0, P, 0)
    with np.errstate(all="ignore"):
        B1 = np.where(has, np.nanmean(span[np.arange(D)[:, None, None], Pm], axis=2), np.nan)
    B2 = span
    Sflat = d["S"].astype(float)                                 # (G, N), g = day*8 + k
    Gn = Sflat.shape[0]
    B3 = np.full((D, N), np.nan)
    for dd in range(D):
        g = dd * K + 6
        lo = max(0, g - 7)
        own = Sflat[lo:g + 1].sum(axis=0)
        pe = Sflat[lo:g + 1][:, Pm[dd]].sum(axis=0).sum(axis=1)  # (N,) sum over the peers' last 8 slots
        B3[dd] = own + 0.1 * np.where(has[dd], pe, 0)
    return {"G_night": G["night"], "G_day": G["day"], "B1": FLIP * B1, "B2": B2, "B3": FLIP * B3}, params


def panel(d):
    x = pd.read_parquet("data/r3/panel/panel_all.parquet")
    x["date"] = x.date.astype(str)
    x = x[x.block == "dev"]                                      # development rows only
    x, _ = r3a.prepare(x)
    return x


def frame(d, sig, x):
    days, names = list(d["days"]), list(d["names"])
    rows = []
    for k, v in sig.items():
        s = pd.DataFrame(v, index=days, columns=names).stack().rename(k)
        rows.append(s)
    f = pd.concat(rows, axis=1)
    f.index.names = ["date", "symbol"]
    f = f.reset_index()
    f = f.merge(x, on=["date", "symbol"], how="inner")
    g = f.groupby("symbol")
    f["C_n"] = g.C.shift(-1).where(g.di.shift(-1) == f.di + 1)
    f["tgt_night"] = f.eN_n
    f["tgt_day"] = f.eN_n + f.eD_n
    return f


def xsec(f, scored, log):
    out = {}
    for tgt in ("tgt_night", "tgt_day"):
        gcol = "G_night" if tgt == "tgt_night" else "G_day"
        cols = [gcol, "B1", "B2", "B3"]
        v = f[f.date.isin(scored) & f.tradable & f[tgt].notna()].dropna(subset=cols)
        res = {"joint": {}, "alone": {}}
        coefs, alone = [], {c: [] for c in cols}
        for dte, q in v.groupby("date"):
            if len(q) < 30:
                continue
            Z = (q[cols] - q[cols].mean()) / q[cols].std().replace(0, np.nan)
            Z = Z.fillna(0.0)
            y = q[tgt].values * 1e4
            X = np.column_stack([np.ones(len(q)), Z.values])
            coefs.append(np.linalg.lstsq(X, y, rcond=None)[0][1:])
            for j, c in enumerate(cols):
                X1 = np.column_stack([np.ones(len(q)), Z[c].values])
                alone[c].append(np.linalg.lstsq(X1, y, rcond=None)[0][1])
        C = np.array(coefs)
        for j, c in enumerate(cols):
            res["joint"][c] = {"mean_bp": float(C[:, j].mean()), "t": float(C[:, j].mean() / (C[:, j].std(ddof=1) / np.sqrt(len(C))))}
            a = np.array(alone[c])
            res["alone"][c] = {"mean_bp": float(a.mean()), "t": float(a.mean() / (a.std(ddof=1) / np.sqrt(len(a))))}
        res["days"] = int(len(C))
        out[tgt] = res
        log.info("xsec %s: %s", tgt, {c: (round(res["joint"][c]["mean_bp"], 2), round(res["joint"][c]["t"], 2)) for c in cols})
    return out


def rule_trades(f, scored, sigcol, hold, top):
    v = f[f.date.isin(scored) & f.tradable & f[sigcol].notna()].copy()
    if hold == "day":
        v = v[v.C_n.notna() & ~v.brk_n]
    q = 0.9 if top == "top10" else 0.98
    thr = v.groupby("date")[sigcol].transform(lambda s: s.quantile(q))
    c = v[(v[sigcol] >= thr)].copy()
    c = c[c.C <= c.ask1550 * 1.02]
    p_out = c.O_n if hold == "night" else c.C_n
    k = r3lib.costs(c.C, p_out, "close", "open" if hold == "night" else "close")
    for col in k.columns:
        c[col] = k[col].values
    c["cost_bp"] = (k.commission + k.clearing + k.auction_fee + k.regulatory).values
    ex = c.eN_n if hold == "night" else c.eN_n + c.eD_n
    pl = c.rN_n if hold == "night" else c.rN_n + c.rD_n
    c["gross_bp"], c["gross_plain_bp"] = ex * 1e4, pl * 1e4
    c["net_bp"], c["plain_net_bp"] = c.gross_bp - c.cost_bp, c.gross_plain_bp - c.cost_bp
    c["signal"] = c[sigcol]
    c["exit_date"] = c.date
    return c[c.shares >= 1]


def main():
    log = setup_logging(RES / "c2.log", "r4c2")
    summ = json.loads((REP / "summary.json").read_text())
    if not summ["gate_C2"]["run_C2"]:
        raise SystemExit("C2 gate not passed")
    c01.log = log
    d = load()
    sig, params = signals(d, log)
    x = panel(d)
    f = frame(d, sig, x)
    months = list(d["months"])
    scored = [dd for dd, mi in zip(d["days"], d["month_of_day"]) if mi >= 3]
    out = {"flip_B1_B3": True, "flip_reason": "C0 peer path at h=8: -2.8 bp (t -0.73), negative = reversal",
           "scored_days": len(scored), "first_scored_day": scored[0], "xsec": xsec(f, scored, log)}
    rules = []
    keep = {}
    for sc in ("G", "B1", "B3"):
        for hold in ("night", "day"):
            col = f"G_{hold}" if sc == "G" else sc
            for top in ("top10", "top2"):
                c = rule_trades(f, scored, col, hold, top)
                s = r3lib.day_stats(c, "net_bp")
                rt = r3lib.retail_book(c.assign(rank=c.signal), "rank", False, slots=2, hold=0)
                name = f"{sc} {hold} {top}"
                rules.append({"rule": name, "trades": int(len(c)), "trades_per_day": len(c) / len(scored),
                              "gross_excess_bp": float(c.gross_bp.mean()), "gross_plain_bp": float(c.gross_plain_bp.mean()),
                              "cost_bp": float(c.cost_bp.mean()), "net_excess_bp": float(c.net_bp.mean()),
                              "day_mean_net_bp": s.get("mean"), "t": s.get("t"), "retail_plain_net_usd": float(rt.pnl_net.sum()) if len(rt) else 0.0,
                              "retail_excess_usd": float(rt.pnl_excess.sum()) if len(rt) else 0.0})
                keep[name] = c
                log.info("%s: net/day %.1f t %.2f gross %.1f cost %.1f", name, s.get("mean", np.nan), s.get("t", np.nan), c.gross_bp.mean(), c.cost_bp.mean())
    tab = pd.DataFrame(rules)
    tab["passes"] = (tab.day_mean_net_bp > 0) & (tab.t >= 2) & (tab.gross_excess_bp >= 2 * tab.cost_bp) & (tab.retail_plain_net_usd > 0)
    out["rules"] = tab.to_dict("records")
    out["gate"] = {"passing": tab[tab.passes].rule.tolist()}
    out["frozen"] = tab[tab.passes].sort_values("t", ascending=False).rule.iloc[0] if tab.passes.any() else None
    vs = {}
    for hold in ("night", "day"):
        for top in ("top10", "top2"):
            a = keep[f"G {hold} {top}"].groupby("date").net_bp.mean()
            b = keep[f"B3 {hold} {top}"].groupby("date").net_bp.mean()
            dlt = (a - b).dropna()
            vs[f"{hold} {top}"] = {"days": int(len(dlt)), "mean_bp": float(dlt.mean()), "t": float(dlt.mean() / (dlt.std(ddof=1) / np.sqrt(len(dlt))))}
    out["G_minus_B3"] = vs
    # IBKR data restriction: the cross-sectional test on the top 100 names only
    f100 = f[f["rank"] <= 100]
    out["xsec_top100"] = xsec(f100, scored, log)
    out["note_top100"] = "names restricted to the top 100 by rank; peer lists and Hawkes states not redrawn within the top 100"
    out["walk_forward_months"] = list(params)
    summ["C2"] = out
    (REP / "summary.json").write_text(json.dumps(clean(summ), indent=1))
    # figures
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, tgt in zip(axes, ("tgt_night", "tgt_day")):
        r = out["xsec"][tgt]
        cols = list(r["joint"])
        xs = np.arange(len(cols))
        ax.bar(xs - .2, [r["joint"][c]["mean_bp"] for c in cols], width=.4, color=BLUE, label="joint")
        ax.bar(xs + .2, [r["alone"][c]["mean_bp"] for c in cols], width=.4, color=ORANGE, label="alone")
        for j, c in enumerate(cols):
            ax.text(j - .2, 0, f"t {r['joint'][c]['t']:.1f}", ha="center", va="bottom", fontsize=7)
            ax.text(j + .2, 0, f"t {r['alone'][c]['t']:.1f}", ha="center", va="top", fontsize=7)
        ax.set_xticks(xs, cols)
        ax.axhline(0, color=INK2, lw=.8)
        ax.set_title(f"next {'night' if tgt == 'tgt_night' else 'close-to-close'} excess return", fontsize=10)
    axes[0].set_ylabel("bp per 1 sd of the signal (daily cross-section)")
    axes[0].legend(fontsize=8)
    fig.suptitle("C2: daily cross-sectional slopes (B1, B3 sign-flipped for reversal; B2 = own return, control)", fontsize=10)
    save(fig, FIG, "C2_signals")
    fig, ax = plt.subplots(figsize=(11, 3.8))
    xs = np.arange(len(tab))
    ax.bar(xs, tab.day_mean_net_bp, color=[RED if r.startswith("G") else (BLUE if r.startswith("B1") else VIOLET) for r in tab.rule])
    se = tab.day_mean_net_bp / tab.t
    ax.errorbar(xs, tab.day_mean_net_bp, yerr=2 * se.abs(), fmt="none", color=INK2)
    ax.set_xticks(xs, tab.rule, rotation=45, ha="right", fontsize=8)
    ax.axhline(0, color=INK2, lw=.8)
    ax.set_ylabel("research-book net excess, bp per day (±2 se)")
    ax.set_title("C2: 12 rules, development walk-forward days (red = Hawkes G, blue = peer return, violet = shock count)")
    save(fig, FIG, "C2_rules")
    log.info("C2 gate %s frozen %s; G-B3 %s", out["gate"], out["frozen"], vs)


if __name__ == "__main__":
    main()
