"""R2-C analysis: C1 (is the closing-auction reversal still there?), C2 (what is known at tau?),
C3 (the tradable LOC/MOO rule), gate and freeze.

    .venv-arm\\Scripts\\python experiments/r2c_close_auction/analysis.py --window dev

Inputs (converted with experiments/common/dbn_to_csv.py): data/r2c/{imbalance,close_trades,close_bbo,
open_trades,open_bbo,ohlcv1d}/*.csv.zst, results/universe_floor.csv, SPY 1-minute bars in data/e3.
Writes results/{window}_namedays.csv, c1/c2/c3 tables, figures C1-C3 (or C4 for test), and the
window's block of report/summary.json. Progress: results/analysis.log.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.style import BLUE, GREEN, INK, INK2, ORANGE, PALETTE, RED, VIOLET, plt, save, setup_logging  # noqa: E402

RES, REP = HERE / "results", HERE / "report"
FIG = REP / "figs"
D = Path("data/r2c")
NY = "America/New_York"
TAUS = {"15:54:30": "a", "15:57:30": "b"}
COMM, COMM_MIN, CLEAR, CAT = 0.0035, 0.35, 0.0002, 0.000003
CLOSE_FEE, OPEN_FEE, SEC = 0.0016, 0.0015, 0.0000206
BORROW_DAY = 0.03 / 252


def ns(date, hms):
    return pd.Timestamp(f"{date} {hms}", tz=NY).value


def read(part, date):
    p = D / part / f"{date}.csv.zst"
    return pd.read_csv(p) if p.exists() else None


def cross_prints(tr, lo, hi):
    x = tr[(tr.action == "T") & (tr.side == "N") & (tr.ts_event >= lo) & (tr.ts_event < hi)]
    if not len(x):
        return {}
    i = x.groupby("symbol")["size"].idxmax()
    b = x.loc[i]
    return {s: (float(p), int(q)) for s, p, q in zip(b.symbol, b.price, b["size"])}


def bbo_at(b, t_ns):
    x = b[b.ts_recv <= t_ns]
    x = x[x.ts_recv == x.groupby("symbol").ts_recv.transform("max")]
    return x.set_index("symbol")[["bid_px_00", "ask_px_00"]]


def build_namedays(days, nxt_of, universe, log):
    rows = []
    adv = adv_table(days)
    for d in days:
        nd = nxt_of[d]
        ct, cb, im = read("close_trades", d), read("close_bbo", d), read("imbalance", d)
        ot, ob = read("open_trades", nd), read("open_bbo", nd)
        if ct is None or cb is None or im is None or ot is None or ob is None:
            log.info("missing data for %s", d)
            continue
        cc = cross_prints(ct, ns(d, "16:00:00"), ns(d, "16:00:05"))
        oc = cross_prints(ot, ns(nd, "09:30:00"), ns(nd, "09:30:10"))
        m16 = bbo_at(cb, ns(d, "16:00:00"))
        m0945 = bbo_at(ob, ns(nd, "09:45:00"))
        m0932 = bbo_at(ob, ns(nd, "09:32:00"))
        im = im[im.auction_type == "C"].sort_values("ts_recv")
        taus = {}
        for tau, tag in TAUS.items():
            t = ns(d, tau)
            x = im[im.ts_recv <= t].groupby("symbol").tail(1).set_index("symbol")
            mb = bbo_at(cb, t)
            taus[tag] = (x, mb)
        last = im[im.ts_recv < ns(d, "16:00:00")].groupby("symbol").tail(1).set_index("symbol")
        for sym in universe.symbol:
            r = {"date": d, "next": nd, "symbol": sym}
            if sym in cc:
                r["P"], r["cross_vol"] = cc[sym]
            if sym in oc:
                r["O"], r["open_vol"] = oc[sym]
            for key, tab in (("16", m16), ("0945", m0945), ("0932", m0932)):
                if sym in tab.index:
                    r[f"bid{key}"], r[f"ask{key}"] = tab.loc[sym, "bid_px_00"], tab.loc[sym, "ask_px_00"]
            for tag, (x, mb) in taus.items():
                if sym in x.index:
                    s = x.loc[sym]
                    r[f"side_{tag}"] = {"B": 1, "A": -1}.get(s.side, 0)
                    r[f"I_{tag}"], r[f"paired_{tag}"], r[f"ref_{tag}"] = s.total_imbalance_qty, s.paired_qty, s.ref_price
                if sym in mb.index:
                    r[f"bid_{tag}"], r[f"ask_{tag}"] = mb.loc[sym, "bid_px_00"], mb.loc[sym, "ask_px_00"]
            if sym in last.index:
                r["side_last"] = {"B": 1, "A": -1}.get(last.loc[sym].side, 0)
            r["adv20"] = adv.get((sym, d), np.nan)
            rows.append(r)
    x = pd.DataFrame(rows).merge(universe[["symbol", "stratum"]], on="symbol")
    x["m16"] = (x.bid16 + x.ask16) / 2
    ok16 = x.ask16 > x.bid16
    x.loc[~ok16, "m16"] = np.nan
    x["half16_bp"] = (x.ask16 - x.bid16) / 2 / x.m16 * 1e4
    x["m0945"] = (x.bid0945 + x.ask0945) / 2
    x["d"] = np.log(x.P / x.m16)
    x["r_0945"] = np.log(x.m0945 / x.P)
    x["r_open"] = np.log(x.O / x.P)
    x["r_mid_open"] = np.log(x.O / x.m16)
    for tag in TAUS.values():
        x[f"mid_{tag}"] = (x[f"bid_{tag}"] + x[f"ask_{tag}"]) / 2
        x[f"half_{tag}"] = (x[f"ask_{tag}"] - x[f"bid_{tag}"]) / 2
        x[f"x_{tag}"] = x[f"side_{tag}"] * x[f"I_{tag}"] / (x[f"I_{tag}"] + x[f"paired_{tag}"])
        x[f"I_adv_{tag}"] = x[f"I_{tag}"] / x.adv20
    return x


def adv_table(days):
    o = pd.concat([pd.read_csv(p) for p in sorted((D / "ohlcv1d").glob("*.csv.zst"))])
    o["date"] = pd.to_datetime(o.ts_event, utc=True).dt.strftime("%Y-%m-%d")
    o = o.drop_duplicates(["symbol", "date"]).sort_values(["symbol", "date"])
    o["adv20"] = o.groupby("symbol").volume.transform(lambda v: v.shift(1).rolling(20, min_periods=10).mean())
    return {(r.symbol, r.date): r.adv20 for r in o.itertuples()}


def cluster_ols(y, x, g):
    """y = a + b x, SE clustered by g. Returns b, se_b, a, n."""
    m = np.isfinite(y) & np.isfinite(x)
    y, x, g = y[m], x[m], np.asarray(g)[m]
    X = np.column_stack([np.ones(len(x)), x])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    meat = np.zeros((2, 2))
    for k in np.unique(g):
        s = X[g == k].T @ e[g == k]
        meat += np.outer(s, s)
    G = len(np.unique(g))
    V = XtX_inv @ meat @ XtX_inv * G / max(G - 1, 1)
    return float(beta[1]), float(np.sqrt(V[1, 1])), float(beta[0]), int(len(y))


def comm(q, px):
    return np.minimum(np.maximum(COMM_MIN, COMM * q), 0.01 * q * px)


def spy_overnight():
    b = pd.read_csv("data/e3/spy_ohlcv1m.csv.gz")
    ts = pd.to_datetime(b.ts_event, utc=True).dt.tz_convert(NY)
    b["date"] = ts.dt.strftime("%Y-%m-%d")
    b["hm"] = ts.dt.strftime("%H:%M")
    close = b[b.hm == "15:59"].set_index("date").close
    opn = b[b.hm == "09:30"].set_index("date").open
    return close, opn


def trades_for(x, rule, kappa, tag, side_mode, size_dollars=5000.0, pessimistic=True, flip=False, cap_paired=True,
               paired_only=False, top_n=None):
    """One row per filled position. side_mode: 'long' (buys only) or 'ls'.
    Trading universe = the sampled names; the 20 large controls are only for C1."""
    t = x[x.stratum != "control"].copy()
    s = t[f"side_{tag}"]
    if rule == "blind":
        q_side = pd.Series(-1 if flip else 1, index=t.index)   # flipped blind = a sell LOC every day
        elig = t[f"mid_{tag}"].notna()
    else:
        thr = float(rule)
        q_side = -s                                    # against the imbalance
        if flip:
            q_side = s
        elig = (s != 0) & (t[f"x_{tag}"].abs() >= thr)
    if side_mode == "long":
        elig &= q_side == 1
    t = t[elig & t.P.notna() & t[f"mid_{tag}"].notna()].copy()
    t["q"] = q_side.loc[t.index]
    lim = t[f"mid_{tag}"] - t.q * kappa * t[f"half_{tag}"]
    t["limit"] = lim
    if pessimistic:
        filled = np.where(t.q > 0, t.P < lim - 1e-9, t.P > lim + 1e-9)
    else:
        filled = np.where(t.q > 0, t.P <= lim + 1e-9, t.P >= lim - 1e-9)
    t = t[filled].copy()
    if paired_only:
        sh = np.floor(0.01 * t[f"paired_{tag}"].fillna(0))
    else:
        sh = np.floor(size_dollars / t.P)
        if cap_paired:
            sh = np.minimum(sh, np.floor(0.01 * t[f"paired_{tag}"].fillna(0)))
    t["shares"] = sh
    t = t[t.shares >= 10].copy()
    if top_n:
        t["_rk"] = t[f"x_{tag}"].abs()
        t = t.sort_values("_rk", ascending=False).groupby("date").head(top_n).copy()
    # exit: opening cross, else the first quote after 09:31 on the wrong side
    exit_px = t.O.where(t.O.notna(), np.where(t.q > 0, t.bid0932, t.ask0932))
    t["exit_px"] = exit_px
    t = t[t.exit_px.notna() & (t.exit_px > 0)].copy()
    q, P, X, n = t.q, t.P, t.exit_px, t.shares
    t["gross_usd"] = q * (X - P) * n
    t["dev_usd"] = q * (t.m16 - P) * n                 # deviation captured (in our favour if > 0)
    t["overnight_usd"] = q * (X - t.m16) * n
    fees = (comm(n, P) + comm(n, X) + (CLEAR * 2 + CAT * 2) * n + CLOSE_FEE * n + OPEN_FEE * n
            + SEC * np.where(q > 0, X, P) * n + np.where(q < 0, BORROW_DAY * P * n, 0.0))
    t["fees_usd"] = fees
    t["fees_auction_x2_usd"] = fees + (CLOSE_FEE + OPEN_FEE) * n
    t["net_usd"] = t.gross_usd - fees
    t["notional"] = P * n
    t["net_bp"] = t.net_usd / t.notional * 1e4
    t["gross_bp"] = t.gross_usd / t.notional * 1e4
    t["dev_bp"] = t.dev_usd / t.notional * 1e4
    t["overnight_bp"] = t.overnight_usd / t.notional * 1e4
    t["fees_bp"] = t.fees_usd / t.notional * 1e4
    return t


def daily_book(t, spy_close, spy_open, days):
    rows = []
    for d in days:
        g = t[t.date == d]
        nd = g.next.iloc[0] if len(g) else None
        net = float(g.net_usd.sum())
        gross_notional = float(g.notional.sum())
        expo = float((g.q * g.notional).sum())
        hedge = 0.0
        if len(g) and d in spy_close.index and nd in spy_open.index and expo != 0:
            r = spy_open[nd] / spy_close[d] - 1
            sh = abs(expo) / spy_close[d]
            hedge = -expo * r - (0.01 * sh + 2 * max(COMM_MIN, COMM * sh))
        rows.append({"date": d, "positions": len(g), "net_usd": net, "hedged_usd": net + hedge,
                     "gross": gross_notional, "net_bp_gross": net / gross_notional * 1e4 if gross_notional else np.nan,
                     "hedged_bp_gross": (net + hedge) / gross_notional * 1e4 if gross_notional else np.nan})
    return pd.DataFrame(rows)


def mst(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan
    return float(v.mean()), float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v))))


def clustered_trade_t(t, col):
    g = t.groupby("date")[col].mean()
    return mst(g)


VARIANTS = ([(str(th), k, tag) for th in ("0", "0.3", "0.6") for k in (0, 1) for tag in ("a", "b")]
            + [("blind", k, "a") for k in (0, 1)])


def evaluate(x, days, spy_close, spy_open, rule, kappa, tag, side_mode, **kw):
    t = trades_for(x, rule, kappa, tag, side_mode, **kw)
    book = daily_book(t, spy_close, spy_open, days)
    m_tr, t_tr = clustered_trade_t(t, "net_bp")
    hb = book[book.positions > 0]
    m_h, t_h = mst(hb.hedged_bp_gross)
    m_u, t_u = mst(hb.net_bp_gross)
    return t, book, {"rule": rule, "kappa": kappa, "tau": tag, "side": side_mode, "trades": len(t),
                     "fills_per_day": len(t) / len(days), "net_bp_mean": float(t.net_bp.mean()) if len(t) else np.nan,
                     "net_bp_t": t_tr, "gross_bp": float(t.gross_bp.mean()) if len(t) else np.nan,
                     "dev_bp": float(t.dev_bp.mean()) if len(t) else np.nan,
                     "overnight_bp": float(t.overnight_bp.mean()) if len(t) else np.nan,
                     "fees_bp": float(t.fees_bp.mean()) if len(t) else np.nan,
                     "hedged_daily_bp": m_h, "hedged_daily_t": t_h, "unhedged_daily_bp": m_u, "unhedged_daily_t": t_u,
                     "hedged_daily_usd": float(hb.hedged_usd.mean()) if len(hb) else np.nan,
                     "share_days_pos": float((hb.hedged_usd > 0).mean()) if len(hb) else np.nan,
                     "worst_day_usd": float(hb.hedged_usd.min()) if len(hb) else np.nan,
                     "days_with_positions": int(len(hb)),
                     "net_daily_usd": float(book.net_usd.mean()),
                     "gross_per_day_usd": float(book.gross.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="dev")
    ap.add_argument("--frozen", default=None, help="test window: rule,kappa,tau")
    a = ap.parse_args()
    log = setup_logging(RES / "analysis.log", "r2c")
    sys.path.insert(0, str(HERE))
    import get_data as G
    universe = pd.read_csv(RES / "universe_floor.csv")
    days, nxt, _ = G.window_days(a.window, 20)
    nxt_of = {d: (days[i + 1] if i + 1 < len(days) else nxt) for i, d in enumerate(days)}
    x = build_namedays(days, nxt_of, universe, log)
    x.to_csv(RES / f"{a.window}_namedays.csv", index=False)
    spy_close, spy_open = spy_overnight()
    sp = REP / "summary.json"
    summ = json.loads(sp.read_text()) if sp.exists() else {}
    w = {}
    # ---------------------------------------------------------------- C1
    c = x[x.d.notna()]
    w["name_days"] = int(len(x))
    w["name_days_with_cross"] = int(x.P.notna().sum())
    w["name_days_with_open_cross"] = int(x.O.notna().sum())
    st = []
    for s, g in list(c.groupby("stratum")) + [("all sampled", c[c.stratum != "control"])]:
        ad = g.d.abs() * 1e4
        st.append({"stratum": s, "n": len(g), "mean_abs_d_bp": ad.mean(), "median_abs_d_bp": ad.median(),
                   "p90_abs_d_bp": ad.quantile(0.9), "mean_d_bp": g.d.mean() * 1e4,
                   "half_spread_bp": g.half16_bp.median(),
                   "at_bid": float((np.abs(g.P - g.bid16) < 1e-9).mean()), "at_ask": float((np.abs(g.P - g.ask16) < 1e-9).mean()),
                   "inside": float(((g.P > g.bid16 + 1e-9) & (g.P < g.ask16 - 1e-9)).mean()),
                   "outside": float(((g.P < g.bid16 - 1e-9) | (g.P > g.ask16 + 1e-9)).mean())})
    st = pd.DataFrame(st)
    st.to_csv(RES / f"{a.window}_c1_deviation.csv", index=False)
    s_all = c[c.stratum != "control"]
    regs = {}
    for lab, ycol in (("m0945", "r_0945"), ("open_cross", "r_open")):
        for grp, g in (("sampled", s_all), ("controls", c[c.stratum == "control"])):
            b, se, a0, n = cluster_ols(g[ycol].to_numpy(), g.d.to_numpy(), g.date.to_numpy())
            regs[f"{lab}_{grp}"] = {"b": b, "se": se, "t_vs_0": b / se, "a_bp": a0 * 1e4, "n": n}
    w["c1_deviation"] = st.round(4).to_dict("records")
    w["c1_regressions"] = regs
    b1, b2 = regs["m0945_sampled"]["b"], regs["open_cross_sampled"]["b"]
    w["c1_stop"] = bool(b1 > -0.3 and b2 > -0.3)
    log.info("C1 deviations:\n%s\nregressions: %s\nSTOP: %s", st.round(2).to_string(), json.dumps(regs, indent=1), w["c1_stop"])

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(-80, 80, 81)
    for i, (s, g) in enumerate(c.groupby("stratum")):
        ax.hist(g.d * 1e4, bins=bins, histtype="step", lw=1.6, color=PALETTE[i], label=f"{s} (mean |d| {g.d.abs().mean() * 1e4:.1f} bp)")
    ax.set_xlabel("d = log(closing-cross price / 16:00 mid), bp")
    ax.set_ylabel("name-days")
    ax.set_title("C1. How far the closing auction prints from the 16:00 mid (paper: 8.1 bp overall, 2.7 bp large)")
    ax.legend(fontsize=8)
    save(fig, FIG, f"C1_deviation_hist{'' if a.window == 'dev' else '_' + a.window}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (lab, ycol) in zip(axes, (("next 09:45 mid", "r_0945"), ("next opening cross", "r_open"))):
        g = s_all[[ycol, "d"]].dropna()
        q = pd.qcut(g.d, 20, duplicates="drop")
        bm = g.groupby(q, observed=True).mean()
        ax.scatter(bm.d * 1e4, bm[ycol] * 1e4, color=BLUE, s=25)
        r = regs[f"{'m0945' if ycol == 'r_0945' else 'open_cross'}_sampled"]
        xs = np.linspace(g.d.quantile(0.02), g.d.quantile(0.98), 10)
        ax.plot(xs * 1e4, (r["a_bp"] / 1e4 + r["b"] * xs) * 1e4, color=RED,
                label=f"b = {r['b']:.2f} (se {r['se']:.2f}); paper -0.85")
        ax.plot(xs * 1e4, -xs * 1e4, color=INK2, ls=":", lw=1, label="full reversal (b = -1)")
        ax.axhline(0, color=INK, lw=0.6)
        ax.axvline(0, color=INK, lw=0.6)
        ax.set_xlabel("d (bp)")
        ax.set_ylabel(f"log return close-cross -> {lab} (bp)")
        ax.legend(fontsize=8)
        ax.set_title(f"C1. Overnight return vs auction deviation ({lab})", fontsize=10)
    fig.tight_layout()
    save(fig, FIG, f"C1_reversal_scatter{'' if a.window == 'dev' else '_' + a.window}")

    # ---------------------------------------------------------------- C2
    c2 = []
    for tag, tau in (("a", "15:54:30"), ("b", "15:57:30")):
        g = s_all[s_all[f"side_{tag}"].notna()].copy()
        nz = g[g[f"side_{tag}"] != 0]
        dec = pd.qcut(g[f"x_{tag}"].rank(method="first"), 10, labels=False).rename("decile")
        tb = g.groupby(dec).agg(x=(f"x_{tag}", "mean"), d_bp=("d", lambda v: v.mean() * 1e4),
                                r_open_bp=("r_open", lambda v: v.mean() * 1e4), n=("d", "size")).reset_index()
        tb["tau"] = tau
        c2.append(tb)
        w[f"c2_side_matches_sign_d_{tag}"] = float((np.sign(nz.d) == nz[f"side_{tag}"]).mean())
        w[f"c2_side_flips_by_cross_{tag}"] = float((nz.side_last.notna() & (nz.side_last != nz[f"side_{tag}"])).mean())
        w[f"c2_share_nonzero_{tag}"] = float((g[f"side_{tag}"] != 0).mean())
    c2 = pd.concat(c2)
    c2.to_csv(RES / f"{a.window}_c2_deciles.csv", index=False)
    w["c2_deciles"] = c2.round(4).to_dict("records")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (tau, g) in zip(axes, c2.groupby("tau")):
        ax.plot(g["decile"] + 1, g.d_bp, marker="o", color=BLUE, label="mean d (cross vs 16:00 mid)")
        ax.plot(g["decile"] + 1, g.r_open_bp, marker="s", color=ORANGE, label="mean close-cross -> next open cross")
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_xlabel("decile of x = side x imbalance / (imbalance + paired)  (1 = strongest sell)")
        ax.set_ylabel("bp")
        ax.set_title(f"C2. At {tau}", fontsize=10)
        ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, FIG, f"C2_dev_by_imbalance{'' if a.window == 'dev' else '_' + a.window}")
    log.info("C2: %s", {k: v for k, v in w.items() if k.startswith("c2_s")})

    # ---------------------------------------------------------------- C3
    if a.window == "dev":
        res = []
        books = {}
        for rule, kappa, tag in VARIANTS:
            for side_mode in ("long", "ls"):
                if rule == "blind" and side_mode == "ls":
                    continue
                t, book, r = evaluate(x, days, spy_close, spy_open, rule, kappa, tag, side_mode)
                res.append(r)
                books[(rule, kappa, tag, side_mode)] = (t, book)
        v = pd.DataFrame(res)
        v["name"] = v.apply(lambda r: f"{'blind' if r.rule == 'blind' else '|x|>=' + r.rule} k{r.kappa} {r.tau} {r.side}", axis=1)
        v.to_csv(RES / "dev_c3_variants.csv", index=False)
        lo = v[v.side == "long"].sort_values(["hedged_daily_t", "tau"], ascending=[False, True])
        best = lo.iloc[0]
        gate = bool(best.net_bp_mean > 0 and best.hedged_daily_bp > 0)
        w["c3_variants"] = v.round(4).to_dict("records")
        w["gate"] = {"best_long_only": best["name"], "net_bp_mean": best.net_bp_mean, "hedged_daily_bp": best.hedged_daily_bp,
                     "hedged_daily_t": best.hedged_daily_t, "passed": gate}
        log.info("C3 variants:\n%s\nGATE %s best %s", v.round(2).to_string(), gate, best["name"])
        t, book = books[(best.rule, best.kappa, best.tau, "long")]
        # extras for the best variant
        ext = {}
        _, _, ro = evaluate(x, days, spy_close, spy_open, best.rule, best.kappa, best.tau, "long", pessimistic=False)
        ext["optimistic_fill"] = ro
        _, _, rf = evaluate(x, days, spy_close, spy_open, best.rule, best.kappa, best.tau, "ls", flip=True)
        ext["placebo_flipped"] = rf
        sel = t
        ext["placebo_buy_at_16_mid_bp"] = float((np.log(sel.exit_px / sel.m16) * 1e4).mean())
        ext["unconditional_close_to_open_bp"] = float(s_all.r_open.mean() * 1e4)
        for dollars in (1000.0, 2000.0):
            _, _, rr = evaluate(x, days, spy_close, spy_open, best.rule, best.kappa, best.tau, "long", size_dollars=dollars)
            ext[f"at_{int(dollars)}"] = rr
        _, bk, rc = evaluate(x, days, spy_close, spy_open, best.rule, best.kappa, best.tau, "long", paired_only=True)
        ext["capacity_1pct_paired"] = rc
        ext["fees_doubled_net_bp"] = float(((t.net_usd - (CLOSE_FEE + OPEN_FEE) * t.shares) / t.notional * 1e4).mean())
        _, _, r10 = evaluate(x, days, spy_close, spy_open, best.rule, best.kappa, best.tau, "long", top_n=10)
        ext["top10_per_day"] = r10
        dt = pd.to_datetime(t.date)
        third_fri = (dt.dt.weekday == 4) & (dt.dt.day >= 15) & (dt.dt.day <= 21)
        last_day = t.date.str[:7] != t.next.str[:7]
        t["day_type"] = np.where(last_day, "month-end", np.where(third_fri, "third Friday", "ordinary"))
        ext["by_day_type"] = t.groupby("day_type").net_bp.agg(["mean", "size"]).round(3).to_dict("index")
        ext["by_stratum"] = t.groupby("stratum")[["net_bp", "dev_bp", "overnight_bp"]].mean().round(3).to_dict("index")
        if best.rule != "blind":
            ext["by_x_decile"] = t.groupby(pd.qcut(t[f"x_{best.tau}"].rank(method="first"), 5, labels=False)).net_bp.mean().round(3).to_dict()
        w["c3_best_extras"] = ext
        w["frozen"] = {"rule": best.rule, "kappa": int(best.kappa), "tau": best.tau, "side": "long"}
        log.info("extras: %s", json.dumps(ext, indent=1, default=float))
        # figures
        fig, ax = plt.subplots(figsize=(11, 4.5))
        for k, (sm, col) in enumerate((("long", BLUE), ("ls", ORANGE))):
            g = v[v.side == sm].reset_index(drop=True)
            idx = [list(v[v.side == "long"].name.str.replace(" long", "")).index(n.replace(" ls", "").replace(" long", "")) for n in g.name]
            se = g.net_bp_mean / g.net_bp_t
            ax.errorbar(np.array(idx) + (k - 0.5) * 0.25, g.net_bp_mean, yerr=1.96 * se.abs(), fmt="o", color=col,
                        label={"long": "long-only (buys)", "ls": "long-short"}[sm])
        ax.axhline(0, color=INK, lw=0.8)
        names = list(v[v.side == "long"].name.str.replace(" long", ""))
        ax.set_xticks(range(len(names)), names, rotation=60, fontsize=7)
        ax.set_ylabel("net bp per trade (day-clustered 95% band)")
        ax.set_title(f"C3. 14 rules on the development window. Gate {'PASSED' if gate else 'FAILED'}")
        ax.legend(fontsize=8)
        save(fig, FIG, "C3_variants")
        fig, ax = plt.subplots(figsize=(7, 4))
        comp = [("deviation\ncaptured", t.dev_bp.mean(), GREEN), ("overnight move\nafter it", t.overnight_bp.mean(), RED),
                ("fees", -t.fees_bp.mean(), INK2), ("net", t.net_bp.mean(), INK)]
        ax.bar(range(4), [q[1] for q in comp], color=[q[2] for q in comp])
        for i, q in enumerate(comp):
            ax.text(i, q[1], f"{q[1]:+.1f}", ha="center", va="bottom" if q[1] >= 0 else "top")
        ax.set_xticks(range(4), [q[0] for q in comp])
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_ylabel("bp per trade")
        ax.set_title(f"C3. Best long-only rule: {best['name']}")
        save(fig, FIG, "C3_components")
        fig, ax = plt.subplots(figsize=(7, 4))
        bs = t.groupby("stratum")[["dev_bp", "overnight_bp", "net_bp"]].mean()
        bs.plot.bar(ax=ax, color=[GREEN, RED, INK])
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_ylabel("bp per trade")
        ax.set_title("C3. By dollar-volume stratum")
        save(fig, FIG, "C3_by_stratum")
    else:
        fz = summ["dev"]["frozen"]
        t, book, r = evaluate(x, days, spy_close, spy_open, fz["rule"], fz["kappa"], fz["tau"], "long")
        hb = book[book.positions > 0]
        _, _, r10 = evaluate(x, days, spy_close, spy_open, fz["rule"], fz["kappa"], fz["tau"], "long", top_n=10)
        _, _, ro = evaluate(x, days, spy_close, spy_open, fz["rule"], fz["kappa"], fz["tau"], "long", pessimistic=False)
        mid16 = float((np.log(t.exit_px / t.m16) * 1e4).mean())
        uncond = float(x[x.stratum != "control"].r_open.mean() * 1e4)
        fees2 = float(((t.net_usd - (CLOSE_FEE + OPEN_FEE) * t.shares) / t.notional * 1e4).mean())
        _, _, r2000 = evaluate(x, days, spy_close, spy_open, fz["rule"], fz["kappa"], fz["tau"], "long", size_dollars=2000.0)
        tf, bf, rf = evaluate(x, days, spy_close, spy_open, fz["rule"], fz["kappa"], fz["tau"], "ls", flip=True)
        _, _, rc = evaluate(x, days, spy_close, spy_open, fz["rule"], fz["kappa"], fz["tau"], "long", paired_only=True)
        cost_rt = float(t.fees_bp.mean())
        items = {"1_net_trade_t_ge_3": bool(r["net_bp_mean"] > 0 and r["net_bp_t"] >= 3),
                 "2_hedged_daily_t_ge_2.5_and_55pct": bool(r["hedged_daily_bp"] > 0 and r["hedged_daily_t"] >= 2.5 and r["share_days_pos"] >= 0.55),
                 "3_fees_x2_and_2000": bool(fees2 > 0 and r2000["net_bp_mean"] > 0),
                 "4_gross_3x_cost": bool(r["gross_bp"] >= 3 * cost_rt),
                 "5_flipped_placebo_not_positive": bool(not (rf["net_bp_mean"] > 0))}
        w["test"] = {"result": r, "fees_doubled_net_bp": fees2, "at_2000": r2000, "placebo_flipped": rf,
                     "capacity_1pct_paired": rc, "top10_per_day": r10, "optimistic_fill": ro,
                     "placebo_buy_at_16_mid_bp": mid16, "unconditional_close_to_open_bp": uncond,
                     "capacity_usd_per_day": rc["net_daily_usd"],
                     "by_stratum": t.groupby("stratum")[["net_bp", "dev_bp", "overnight_bp"]].mean().round(3).to_dict("index"),
                     "pass_items": items, "passed": bool(all(items.values()))}
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(pd.to_datetime(book.date), book.hedged_usd.cumsum(), color=BLUE, marker="o", label="hedged book")
        ax.plot(pd.to_datetime(book.date), book.net_usd.cumsum(), color=INK2, label="unhedged")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_ylabel("cumulative $")
        ax.set_title("C4. Test window: frozen rule, cumulative P&L")
        ax.legend()
        save(fig, FIG, "C4_test_equity")
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = [("frozen rule\n(buy LOC)", r["net_bp_mean"], BLUE), ("flipped\n(sell LOC)", rf["net_bp_mean"], ORANGE),
                ("buy at the\n16:00 mid", mid16 - r["fees_bp"], VIOLET), ("universe\nclose->open", uncond, INK2),
                ("frozen rule,\nSPY-hedged", r["hedged_daily_bp"], GREEN)]
        ax.bar(range(len(bars)), [b[1] for b in bars], color=[b[2] for b in bars])
        for i, b in enumerate(bars):
            ax.text(i, b[1], f"{b[1]:+.1f}", ha="center", va="bottom" if b[1] >= 0 else "top")
        ax.set_xticks(range(len(bars)), [b[0] for b in bars])
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_ylabel("bp (per trade; hedged = per day of gross)")
        ax.set_title("C4. Test window: the rule against its placebos")
        save(fig, FIG, "C4_placebo")
        log.info("TEST: %s", json.dumps(w["test"], indent=1, default=float))
    summ[a.window] = w
    REP.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
