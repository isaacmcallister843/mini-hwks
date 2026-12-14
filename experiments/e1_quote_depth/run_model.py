"""E1 stage 1c: walk-forward markout model (ridge) on Hawkes, book, venue and index features.

    .venv-arm\\Scripts\\python experiments/e1_quote_depth/run_model.py --workers 8

For each name and test day k (days 6..15): fit a MultiScaleHawkes with the
seasonal baseline on days k-5..k-1, build features for the training and test
fills (read at t - lag, lag 0.5 s and 2 s), fit ridge (penalty by
leave-one-day-out inside the window) for each nested feature set, predict the
test day. Also: surprise features from an OnlineHawkes (half-life 2 h) as a
comparison. Writes results/model_preds.pkl and results/hawkes_windows.pkl.
Progress: results/run_model.log
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common.style import setup_logging  # noqa: E402
from e1lib import SYMS, dates, load, signed_flow, time_since_trade  # noqa: E402

from minihawks import MultiScaleHawkes  # noqa: E402
from minihawks.features import raw_state_features, surprise_features  # noqa: E402
from minihawks.hawkes import LogSizeMarks, OnlineHawkes, SeasonalBaseline, core  # noqa: E402

RES = HERE / "results"
BETAS = (1.0, 0.1, 0.01)
DELTAS = (1, 0, -1)
LAGS = (0.5, 2.0)
VENUES = ("ARCX.PILLAR", "BATS.PITCH", "XNYS.PILLAR")
LAMBDAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)

F_BASE = (["log_tsince", "flow10", "flow60", "flow300", "spread_ticks", "log_sz_ours", "log_sz_opp",
           "qimb_ours"] + [f"tod_{b}" for b in range(13)])
F_RAW = [f"log_S_{s}_{j}" for s in ("same", "opp") for j in range(3)]
F_SUR = ["exc_same", "exc_opp", "exc_total", "refill_same", "flee_same", "log_E_same", "log_E_opp"]
F_VEN = ["venue_mid_diff_c"]
F_IDX = ["iwm_ret_1", "iwm_ret_10", "iwm_ret_100"]
SETS = {"F0 book+flow+time": F_BASE, "F1 +raw state": F_BASE + F_RAW,
        "F2 +surprise": F_BASE + F_RAW + F_SUR, "F3 +venues": F_BASE + F_RAW + F_SUR + F_VEN,
        "F4 +index": F_BASE + F_RAW + F_SUR + F_VEN + F_IDX,
        "F2-online": F_BASE + F_RAW + [f"{x}_onl" for x in F_SUR[:5]]}


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x) / 100.0)


def asof(t_src, v_src, q):
    i = np.searchsorted(t_src, q, side="right") - 1
    return np.where(i >= 0, v_src[np.maximum(i, 0)], np.nan)


def load_venues(sym):
    out = {}
    for v in VENUES:
        parts = []
        for fn in ("mbp1_top_early.csv.zst", "mbp1_top.csv.zst"):
            p = Path("data/raw") / v / fn
            if p.exists():
                d = pd.read_csv(p)
                parts.append(d[d.symbol == sym])
        d = pd.concat(parts).sort_values("ts_recv")
        out[v] = (d.ts_recv.to_numpy(np.int64), d.bid_px_00.to_numpy(float), d.ask_px_00.to_numpy(float))
    return out


def load_iwm():
    d = pd.read_csv("data/raw/XNAS.ITCH/IWM_bbo1s.csv.zst")
    return d.ts_recv.to_numpy(np.int64), ((d.bid_px_00 + d.ask_px_00) / 2).to_numpy(float)


def base_features(day, f, lag, venues, iwm, beta):
    ev, tl = day["events"], day["timeline"]
    t, side = f["t"].to_numpy(float), f["side"].to_numpy()
    q = t - lag
    X = {}
    X["log_tsince"] = np.log1p(time_since_trade(ev, t, lag))
    for w in (10, 60, 300):
        X[f"flow{w}"] = slog(signed_flow(ev, t, side, lag, w)[0])
    tt = tl["t"].to_numpy(float)
    bid, ask = asof(tt, tl.bid_px.to_numpy(float), q), asof(tt, tl.ask_px.to_numpy(float), q)
    bsz, asz = asof(tt, tl.bid_sz.to_numpy(float), q), asof(tt, tl.ask_sz.to_numpy(float), q)
    X["spread_ticks"] = (ask - bid) / 0.01
    ours, opp = np.where(side > 0, bsz, asz), np.where(side > 0, asz, bsz)
    X["log_sz_ours"], X["log_sz_opp"] = np.log1p(ours), np.log1p(opp)
    X["qimb_ours"] = ours / np.maximum(ours + opp, 1)
    b = np.clip((q // 1800).astype(int), 0, 12)
    for k in range(13):
        X[f"tod_{k}"] = (b == k).astype(float)
    # other venues: 4-venue mid minus Nasdaq mid, signed to our side, cents
    qns = day["t0_ns"] + (q * 1e9).astype(np.int64)
    bids, asks = [bid], [ask]
    for v, (vt, vb, va) in venues.items():
        bids.append(asof(vt, vb, qns))
        asks.append(asof(vt, va, qns))
    with np.errstate(all="ignore"):
        bb, ba = np.nanmax(np.vstack(bids), axis=0), np.nanmin(np.vstack(asks), axis=0)
    mid4 = np.where(ba > bb, (bb + ba) / 2, np.nan)
    X["venue_mid_diff_c"] = side * (mid4 - (bid + ask) / 2) * 100
    it, im = iwm
    m_now = asof(it, im, qns)
    for h in (1, 10, 100):
        r = m_now / asof(it, im, qns - h * 1_000_000_000) - 1
        X[f"iwm_ret_{h}"] = side * beta * r * 1e4
    return pd.DataFrame(X, index=f.index)


def hawkes_features(model, marks, day, f, lag, suffix=""):
    ev = day["events"]
    w = marks.transform(ev["size"].to_numpy())
    sur = surprise_features(model, ev, f["t"], f["side"], lag=lag, marks=w)
    raw = raw_state_features(BETAS, ev, f["t"], f["side"], lag=lag, marks=w)
    X = {}
    for c in ("exc_same", "exc_opp", "exc_total", "refill_same", "flee_same"):
        X[c + suffix] = sur[c].to_numpy()
    if not suffix:
        X["log_E_same"], X["log_E_opp"] = np.log1p(sur.E_same.to_numpy()), np.log1p(sur.E_opp.to_numpy())
        for j in range(3):
            X[f"log_S_same_{j}"] = np.log1p(raw[f"S_same_{j}"].to_numpy())
            X[f"log_S_opp_{j}"] = np.log1p(raw[f"S_opp_{j}"].to_numpy())
    return pd.DataFrame(X, index=f.index)


def online_features(on_records, baseline, mean_mark, marks, day, f, lag, day_offset):
    """Surprise features with parameters from the online model in force at t - lag."""
    ev = day["events"]
    w = marks.transform(ev["size"].to_numpy())
    q = f["t"].to_numpy(float) - lag
    S = core.states_at(ev["t"].to_numpy(float), ev["etype"].to_numpy(), w, np.asarray(BETAS), 6, q)
    rt = np.array([r[0] for r in on_records])
    idx = np.clip(np.searchsorted(rt, q + day_offset, side="right") - 1, 0, len(rt) - 1)
    mu = np.stack([on_records[i][1] for i in idx])
    al = np.stack([on_records[i][2] for i in idx])
    s = baseline.factors(q)
    bg = mu * s
    lam = bg + np.einsum("qijk,qjk->qi", al * np.asarray(BETAS), S)
    side = f["side"].to_numpy()
    a = np.where(side > 0, 1, 0)
    b = 1 - a
    lo = np.where(side > 0, 2, 3)
    cx = np.where(side > 0, 4, 5)
    r = np.arange(len(q))
    L = lambda ix: np.log(np.maximum(lam[r, ix], 1e-300) / np.maximum(bg[r, ix], 1e-300))  # noqa: E731
    return pd.DataFrame({"exc_same_onl": L(a), "exc_opp_onl": L(b),
                         "exc_total_onl": np.log(lam.sum(1) / bg.sum(1)),
                         "refill_same_onl": L(lo), "flee_same_onl": L(cx)}, index=f.index)


def daily_returns_10s(day, iwm):
    """10-second mid returns of the name and of IWM on a common grid (for beta)."""
    tl = day["timeline"]
    grid = np.arange(60.0, tl["t"].iloc[-1] - 60, 10.0)
    m = asof(tl["t"].to_numpy(float), tl["mid"].to_numpy(float), grid)
    it, im = iwm
    mi = asof(it, im, day["t0_ns"] + (grid * 1e9).astype(np.int64))
    return np.diff(np.log(m)), np.diff(np.log(mi))


def ridge_fit(X, y, groups):
    """Standardised ridge; penalty by leave-one-group-out MSE. Returns (coef, intercept, mu, sd, lam)."""
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = (X - mu) / sd
    lo, hi = np.quantile(y, [0.01, 0.99])
    yc = np.clip(y, lo, hi)

    def solve(Z, y, lam):
        ym = y.mean()
        A = Z.T @ Z + lam * np.eye(Z.shape[1])
        return np.linalg.solve(A, Z.T @ (y - ym)), ym
    best, best_lam = np.inf, LAMBDAS[0]
    for lam in LAMBDAS:
        err = 0.0
        for g in np.unique(groups):
            tr = groups != g
            beta, b0 = solve(Z[tr], yc[tr], lam)
            err += ((Z[~tr] @ beta + b0 - yc[~tr]) ** 2).sum()
        if err < best:
            best, best_lam = err, lam
    beta, b0 = solve(Z, yc, best_lam)
    return beta, b0, mu, sd, best_lam


def run_symbol(sym):
    log = setup_logging(RES / "run_model.log", "model")
    t_start = time.time()
    lf = pd.read_pickle(RES / "ladder_fills.pkl")
    lf = lf[(lf.symbol == sym) & (lf.latency == 0.5) & (lf.rule == "pessimistic") & lf.delta.isin(DELTAS)]
    ds = dates(sym)
    days = {d: load(sym, d) for d in ds}
    venues, iwm = load_venues(sym), load_iwm()
    rets = {d: daily_returns_10s(days[d], iwm) for d in ds}

    # online model: initialised from a batch fit on the first 5 days, then run causally
    def concat(dd):
        ts, cs, ss, starts, off = [], [], [], [], 0.0
        for d in dd:
            e = days[d]["events"]
            ts.append(e["t"].to_numpy(float) + off); cs.append(e["etype"].to_numpy())
            ss.append(e["size"].to_numpy()); starts.append(off)
            off = ts[-1][-1] + 3600.0
        return np.concatenate(ts), np.concatenate(cs), np.concatenate(ss), np.array(starts)

    t0, c0, s0, st0 = concat(ds[:5])
    mk0 = LogSizeMarks().fit(s0)
    init = MultiScaleHawkes(6, BETAS, baseline=SeasonalBaseline()).fit(t0, c0, marks=mk0.transform(s0),
                                                                       day_starts=st0)
    on = OnlineHawkes(6, BETAS, half_life=7200.0, baseline=init.baseline_, init_model=init, burn_in=0.0,
                      record_every=30.0)
    day_off = {}
    off = 0.0
    for d in ds[5:]:
        e = days[d]["events"]
        day_off[d] = off
        on.partial_fit(e["t"].to_numpy(float) + off, e["etype"].to_numpy(),
                       marks=mk0.transform(e["size"].to_numpy()), t_start=off)
        off += e["t"].iloc[-1] + 3600.0
    log.info("%s online model done (%.0fs)", sym, time.time() - t_start)

    preds, windows = [], {}
    for k in range(5, len(ds)):
        train, test = ds[k - 5:k], ds[k]
        t, c, s, st = concat(train)
        mk = LogSizeMarks().fit(s)
        model = MultiScaleHawkes(6, BETAS, baseline=SeasonalBaseline()).fit(
            t, c, marks=mk.transform(s), day_starts=st)
        windows[test] = {"mu": model.mu_, "alpha": model.alpha_, "radius": model.branching_ratio(),
                         "n_iter": model.n_iter_, "s": model.baseline_.s_}
        x = np.concatenate([rets[d][1] for d in train])
        y = np.concatenate([rets[d][0] for d in train])
        ok = np.isfinite(x) & np.isfinite(y)
        beta = float(np.polyfit(x[ok], y[ok], 1)[0]) if ok.sum() > 10 else 0.0
        for delta in DELTAS:
            for lag in LAGS:
                frames = {}
                for d in train + [test]:
                    f = lf[(lf.date == d) & (lf.delta == delta)]
                    if not len(f):
                        continue
                    X = pd.concat([base_features(days[d], f, lag, venues, iwm, beta),
                                   hawkes_features(model, mk, days[d], f, lag)], axis=1)
                    if d == test and d in day_off:
                        X = pd.concat([X, online_features(on.records_, init.baseline_, on.mean_mark_, mk0,
                                                          days[d], f, lag, day_off[d])], axis=1)
                    frames[d] = (f, X)
                if test not in frames:
                    continue
                ftest, Xtest = frames[test]
                out = ftest[["t", "side", "size", "net_30", "net_120", "adverse_120", "spread_capture"]].copy()
                out[["symbol", "date", "delta", "lag", "beta"]] = [sym, test, delta, lag, beta]
                for h in (30, 120):
                    for name, cols in SETS.items():
                        tr_cols = [x.replace("_onl", "") for x in cols]
                        Xtr = np.vstack([frames[d][1][tr_cols].to_numpy(float) for d in train if d in frames])
                        ytr = np.concatenate([frames[d][0][f"net_{h}"].to_numpy(float) for d in train if d in frames])
                        gtr = np.concatenate([[i] * len(frames[d][0]) for i, d in enumerate(train) if d in frames])
                        okr = np.isfinite(ytr)
                        Xtr = np.where(np.isfinite(Xtr), Xtr, np.nan)
                        colmean = np.nanmean(Xtr, axis=0)
                        colmean = np.where(np.isfinite(colmean), colmean, 0.0)
                        Xtr = np.where(np.isnan(Xtr), colmean, Xtr)
                        coef, b0, mu, sd, lam = ridge_fit(Xtr[okr], ytr[okr], gtr[okr])
                        ptr = ((Xtr - mu) / sd) @ coef + b0
                        Xte = Xtest[cols].to_numpy(float) if all(cc in Xtest for cc in cols) else None
                        if Xte is None:
                            continue
                        Xte = np.where(np.isfinite(Xte), Xte, colmean)
                        out[f"pred_{h}_{name}"] = ((Xte - mu) / sd) @ coef + b0
                        for qk in (0.5, 0.25, 0.1):
                            out[f"thr_{h}_{name}_{qk}"] = np.quantile(ptr, 1 - qk)
                        if h == 120:
                            out[f"lam_{name}"] = lam
                out = pd.concat([out, Xtest.add_prefix("x_")], axis=1)
                preds.append(out.copy())
        log.info("%s window -> %s: radius %.2f, %d EM iterations (%.0fs)", sym, test,
                 model.branching_ratio(), model.n_iter_, time.time() - t_start)
    return sym, pd.concat(preds, ignore_index=True), windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--symbols", nargs="*", default=SYMS)
    a = ap.parse_args()
    log = setup_logging(RES / "run_model.log", "model")
    parts, wins = [], {}
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_symbol, s) for s in a.symbols]
        for fu in as_completed(futs):
            sym, p, w = fu.result()
            parts.append(p)
            wins[sym] = w
            log.info("finished %s", sym)
    pd.concat(parts, ignore_index=True).to_pickle(RES / "model_preds.pkl")
    (RES / "hawkes_windows.pkl").write_bytes(pickle.dumps(wins))
    log.info("wrote model_preds.pkl")


if __name__ == "__main__":
    main()
