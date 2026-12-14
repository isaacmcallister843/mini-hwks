"""E3 stage B: does the Hawkes branching ratio of 15:00-15:30 SPY trades gate intraday momentum?

    .venv-x64\\Scripts\\python experiments/common/dbn_to_csv.py "data/e3/trades/*.dbn.zst" --cols ts_event,side,price,size
    .venv-arm\\Scripts\\python experiments/e3_intraday_momentum/stage_b.py [--features-only]

Part 1 (cached in results/stage_b_features.csv, resumable, parallel): per day, a two-type
(buy / sell aggressor) Hawkes fit on the 15:00-15:30 Nasdaq trades, n and herding h, the
controls, and an online n (half-life 10 min, started from the previous day's batch fit).
Part 2: Test 1 (pre-registered regression with robust t) and Test 2 (walk-forward
trading from the 500th day), exactly as in docs/experiments/03_*.md, then figures B1-B4
and the stage B block of report/summary.json. Progress: results/stage_b.log.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.style import (BLUE, GREEN, INK, INK2, ORANGE, RED, VIOLET, mean_se_t, plt,  # noqa: E402
                          save, setup_logging)

RES, REP = HERE / "results", HERE / "report"
TRADES = Path("data/e3/trades")
BARS = Path("data/e3/spy_ohlcv1m.csv.gz")
FEAT = RES / "stage_b_features.csv"
BETAS = (10.0, 1.0, 0.1, 0.01)
WIN = 1800.0
LOOK = 60          # standardisation window, kept days
START_WF = 500     # walk-forward starts at this kept day


# ----------------------------------------------------------------- part 1: per-day features
def day_events(date):
    d = pd.read_csv(TRADES / f"{date}.trades.csv.zst")
    n_all, v_all = len(d), float(d["size"].sum())
    n_share = float((d.side == "N").sum() / max(n_all, 1))
    nv_share = float(d.loc[d.side == "N", "size"].sum() / max(v_all, 1))
    d = d[d.side.isin(["B", "A"])]
    g = d.groupby(["ts_event", "side"], sort=True)["size"].sum().reset_index()
    t0 = pd.Timestamp(f"{date} 15:00", tz="America/New_York").value
    t = (g.ts_event.to_numpy(np.int64) - t0) / 1e9
    c = (g.side == "A").to_numpy(np.int64)          # 0 = buy aggressor, 1 = sell aggressor
    vb, vs = float(g.loc[c == 0, "size"].sum()), float(g.loc[c == 1, "size"].sum())
    keep = (t >= 0) & (t < WIN)
    return t[keep], c[keep], {"prints": n_all, "n_side_share": n_share, "n_side_vol_share": nv_share,
                              "events": int(keep.sum()), "imbalance": (vb - vs) / max(vb + vs, 1.0)}


def fit_day(date):
    from minihawks.hawkes import MultiScaleHawkes
    t, c, info = day_events(date)
    m = MultiScaleHawkes(2, betas=BETAS).fit(t, c, T=WIN)
    B = m.branching_matrix()
    info.update(date=date, n=float(m.branching_ratio()), h=float(((B[0, 0] + B[1, 1]) - (B[0, 1] + B[1, 0])) / 2),
                n_bb=B[0, 0], n_bs=B[0, 1], n_sb=B[1, 0], n_ss=B[1, 1], em_iter=int(m.n_iter_),
                params=json.dumps({"mu": m.mu_.tolist(), "alpha": m.alpha_.tolist(),
                                   "rates": m.mark_rates_.tolist()}))
    return info


def online_pass(feat, log):
    """Online n at 15:30, each day started from the previous kept day's batch fit."""
    from minihawks.hawkes import MultiScaleHawkes, OnlineHawkes
    out, prev = [], None
    for i, r in enumerate(feat.itertuples()):
        if prev is None:
            out.append(np.nan)
        else:
            p = json.loads(prev)
            m = MultiScaleHawkes.from_params(np.array(p["mu"]), np.array(p["alpha"]), BETAS)
            m.mark_rates_ = np.array(p["rates"])
            t, c, _ = day_events(r.date)
            o = OnlineHawkes(2, betas=BETAS, half_life=600.0, init_model=m, burn_in=0.0,
                             record_every=1e9).partial_fit(t, c, t_start=0.0)
            out.append(float(o.branching_ratio()))
        prev = r.params
        if i % 200 == 0:
            log.info("online pass %d/%d", i, len(feat))
    return out


def build_features(log):
    q = pd.read_csv(RES / "stage_b_quotes.csv").sort_values("date")
    have = sorted(p.name.split(".")[0] for p in TRADES.glob("*.trades.csv.zst"))
    days = [d for d in q.date if d in set(have)]
    old = pd.read_csv(FEAT) if FEAT.exists() else pd.DataFrame(columns=["date"])
    todo = [d for d in days if d not in set(old.date)]
    log.info("%d days with trades on disk, %d to fit", len(days), len(todo))
    rows = old.drop(columns=["n_online"], errors="ignore").to_dict("records")
    with ProcessPoolExecutor(max_workers=10) as ex:
        for i, r in enumerate(ex.map(fit_day, todo, chunksize=4)):
            rows.append(r)
            if i % 100 == 0:
                log.info("fitted %d/%d (%s: n=%.3f, %d events, %d EM iterations)",
                         i, len(todo), r["date"], r["n"], r["events"], r["em_iter"])
                pd.DataFrame(rows).to_csv(FEAT, index=False)
    feat = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    feat["n_online"] = online_pass(feat, log)
    feat.to_csv(FEAT, index=False)
    return feat


# ----------------------------------------------------------------- part 2: tests
def realised_vol(dates):
    b = pd.read_csv(BARS, usecols=["ts_event", "close"])
    ts = pd.to_datetime(b.ts_event, utc=True).dt.tz_convert("America/New_York")
    b = b.assign(date=ts.dt.strftime("%Y-%m-%d"), hm=ts.dt.hour * 100 + ts.dt.minute)
    b = b[(b.hm >= 1459) & (b.hm <= 1529) & b.date.isin(set(dates))]
    out = {}
    for d, g in b.groupby("date"):
        r = np.diff(np.log(g.sort_values("hm").close.to_numpy()))
        out[d] = float(np.sqrt((r ** 2).sum()))
    return pd.Series(out, name="rv")


def ols_hc(y, X):
    """OLS with HC1 robust standard errors. Returns coef, t."""
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    e = y - X @ b
    n, k = X.shape
    V = XtX @ (X.T * e ** 2) @ X @ XtX * n / (n - k)
    return b, b / np.sqrt(np.diag(V))


def zscore(s):
    m = s.rolling(LOOK, min_periods=LOOK).mean().shift(1)
    sd = s.rolling(LOOK, min_periods=LOOK).std().shift(1)
    return (s - m) / sd


CONTROLS = ["z_events", "z_rv", "z_absrod", "z_imb"]


def design(df, gate, controls=True):
    cols = ["const", "x"] + [f"x*{g}" for g in gate] + ([f"x*{c}" for c in CONTROLS] if controls else [])
    X = np.column_stack([np.ones(len(df)), df.x] + [df.x * df[g] for g in gate]
                        + ([df.x * df[c] for c in CONTROLS] if controls else []))
    return X, cols


def stats(pnl):
    pnl = np.asarray(pnl, float)
    m, se, t = mean_se_t(pnl)
    sd = np.nanstd(pnl, ddof=1)
    return {"mean_bp": m * 1e4, "t": t, "sharpe": m / sd * np.sqrt(252) if sd > 0 else np.nan,
            "days": int(np.isfinite(pnl).sum()), "days_traded": int((np.abs(pnl) > 0).sum()),
            "worst_day_bp": float(np.nanmin(pnl) * 1e4)}


def walk_forward(df, cost_mult):
    """Test 2. Each day from START_WF: refit on earlier days, trade A1 only if the gate is positive."""
    rows = []
    for i in range(START_WF, len(df)):
        tr, today = df.iloc[:i], df.iloc[i]
        Xh, _ = design(tr, ["z_n", "z_h"])
        bh, _ = ols_hc(tr.y.to_numpy(), Xh)
        g_h = bh[2] * today.z_n + bh[3] * today.z_h          # fitted c z_n + d z_h
        Xc = np.column_stack([np.ones(len(tr)), tr.x] + [tr.x * tr[c] for c in CONTROLS])
        bc, _ = ols_hc(tr.y.to_numpy(), Xc)
        g_c = sum(bc[2 + k] * today[c] for k, c in enumerate(CONTROLS))
        cost = cost_mult * today.cost
        base = today.x * today.r_LH - cost
        rows.append({"date": today.date, "A1": base, "hawkes_gate": base if g_h > 0 else 0.0,
                     "controls_gate": base if g_c > 0 else 0.0,
                     "imbalance_dir": np.sign(today.imbalance) * today.r_LH - cost})
    return pd.DataFrame(rows)


def main():
    log = setup_logging(RES / "stage_b.log", "stage_b")
    feat = build_features(log)
    if "--features-only" in sys.argv:
        return
    a = pd.read_csv(RES / "stage_a_days.csv")
    a = a[a.kept].copy()
    a["date"] = a.date.astype(str).str[:10]
    a["r_LH_sd"] = a.r_LH.rolling(LOOK, min_periods=LOOK).std().shift(1)   # over all kept days
    df = feat.merge(a[["date", "r_ROD", "r_LH", "cost", "r_LH_sd"]], on="date", how="inner")
    df = df.merge(realised_vol(df.date).rename_axis("date").reset_index(), on="date", how="left")
    df["x"] = np.sign(df.r_ROD)
    df["y"] = df.r_LH / df.r_LH_sd
    df["absrod"] = df.r_ROD.abs()
    for v, z in [("n", "z_n"), ("h", "z_h"), ("n_online", "z_n_online"), ("events", "z_events"),
                 ("rv", "z_rv"), ("absrod", "z_absrod"), ("imbalance", "z_imb")]:
        df[z] = zscore(df[v])
    df = df.dropna(subset=["y", "z_n", "z_h", "z_n_online"] + CONTROLS).reset_index(drop=True)
    log.info("%d days in the regression (%s .. %s)", len(df), df.date.iloc[0], df.date.iloc[-1])

    res = {"days": len(df), "first": df.date.iloc[0], "last": df.date.iloc[-1],
           "fits": {"n_mean": feat.n.mean(), "n_median": feat.n.median(), "share_n_above_1": float((feat.n > 1).mean()),
                    "h_mean": feat.h.mean(), "events_median": float(feat.events.median()),
                    "n_side_share_of_prints": float(feat.n_side_share.mean()),
                    "n_side_share_of_volume": float(feat.n_side_vol_share.mean()),
                    "em_hit_max_iter_share": float((feat.em_iter >= 3000).mean()),
                    "n_autocorr_lag1": float(feat.n.autocorr(1)), "h_autocorr_lag1": float(feat.h.autocorr(1)),
                    "corr_n_online_batch": float(feat[["n", "n_online"]].corr().iloc[0, 1]),
                    "corr_with_controls": {v: {k: float(df[[k, v]].corr().iloc[0, 1]) for k in ["n", "h"]}
                                           for v in ["events", "rv", "absrod", "imbalance"]}}}
    y = df.y.to_numpy()
    t1 = {}
    for name, gate, ctrl in [("with_controls", ["z_n", "z_h"], True), ("no_controls", ["z_n", "z_h"], False),
                             ("online_n_with_controls", ["z_n_online", "z_h"], True)]:
        X, cols = design(df, gate, ctrl)
        b, t = ols_hc(y, X)
        t1[name] = {c: {"coef": float(bb), "t": float(tt)} for c, bb, tt in zip(cols, b, t)}
    res["test1"] = t1
    tc = t1["with_controls"]["x*z_n"]["t"]
    log.info("Test 1: t(c) = %.2f with controls, %.2f without; t(d) = %.2f; online-n t(c) = %.2f",
             tc, t1["no_controls"]["x*z_n"]["t"], t1["with_controls"]["x*z_h"]["t"],
             t1["online_n_with_controls"]["x*z_n_online"]["t"])

    wf = {m: walk_forward(df, m) for m in (1, 2)}
    res["test2"] = {f"cost_x{m}": {k: stats(w[k]) for k in ["A1", "hawkes_gate", "controls_gate", "imbalance_dir"]}
                    for m, w in wf.items()}
    res["test2"]["first_day"] = wf[1].date.iloc[0]
    log.info("Test 2 (cost x1): %s", json.dumps(res["test2"]["cost_x1"], default=float))

    g = res["test2"]["cost_x1"]
    success = (abs(tc) >= 3 and g["hawkes_gate"]["mean_bp"] > 0 and g["hawkes_gate"]["t"] >= 2
               and g["hawkes_gate"]["sharpe"] > max(g["A1"]["sharpe"], g["controls_gate"]["sharpe"])
               and res["test2"]["cost_x2"]["hawkes_gate"]["mean_bp"] > 0)
    res["verdict"] = ("stop: |t(c)| < 2, Hawkes adds nothing here" if abs(tc) < 2 else
                      "suggestive (2 <= |t(c)| < 3): do not trade, ask about more data" if abs(tc) < 3 else
                      "success" if success else "|t(c)| >= 3 but Test 2 conditions fail")
    log.info("verdict: %s", res["verdict"])

    # ------------------------------------------------------------- figures
    FIG = REP / "figs"
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist(feat.n, bins=60, color=BLUE, alpha=0.8, label="batch fit (30 min)")
    ax[0].hist(feat.n_online.dropna(), bins=60, color=ORANGE, alpha=0.5, label="online (10-min half-life)")
    ax[0].axvline(1, color=RED, lw=1)
    ax[0].set_xlabel("branching ratio n")
    ax[0].set_title("How self-exciting are 15:00-15:30 SPY trades?")
    ax[0].legend(fontsize=8)
    ax[1].hist(feat.h, bins=60, color=VIOLET)
    ax[1].axvline(0, color=INK, lw=0.8)
    ax[1].set_xlabel("herding h (same-side minus opposite-side triggering)")
    ax[1].set_title("Herding")
    dd = pd.to_datetime(feat.date)
    ax[2].plot(dd, feat.n, color=INK2, lw=0.4, alpha=0.6)
    ax[2].plot(dd, feat.n.rolling(60).mean(), color=BLUE, lw=1.5, label="60-day mean")
    ax[2].set_ylabel("n")
    ax[2].set_title("n over time (only its level vs its own history is used)")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    save(fig, FIG, "B1_branching")

    fig, ax = plt.subplots(figsize=(9, 4.2))
    names = [("with_controls", "x*z_n", "n, with controls\n(primary)"), ("no_controls", "x*z_n", "n, no controls"),
             ("online_n_with_controls", "x*z_n_online", "online n,\nwith controls"),
             ("with_controls", "x*z_h", "herding h,\nwith controls")]
    names += [("with_controls", f"x*{c}", c.replace("z_", "control: ")) for c in CONTROLS]
    ts = [t1[a_][b_]["t"] for a_, b_, _ in names]
    ax.bar(range(len(ts)), ts, color=[BLUE, BLUE, ORANGE, VIOLET] + [INK2] * len(CONTROLS))
    for k in (2, 3):
        ax.axhline(k, color=RED, ls="--", lw=0.8)
        ax.axhline(-k, color=RED, ls="--", lw=0.8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(ts)), [n_ for _, _, n_ in names], fontsize=8)
    ax.set_ylabel("robust t of the interaction with sign(r_ROD)")
    ax.set_title("Test 1: does anything make momentum stronger? (|t| >= 2 dashed = suggestive, 3 = pass)")
    fig.tight_layout()
    save(fig, FIG, "B2_test1")

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
    for k, m in enumerate((1, 2)):
        w = wf[m]
        x_ = pd.to_datetime(w.date)
        for col, colr, lab in [("A1", INK2, "A1 every day"), ("hawkes_gate", BLUE, "A1 gated by Hawkes"),
                               ("controls_gate", GREEN, "A1 gated by controls"),
                               ("imbalance_dir", ORANGE, "direction = order imbalance")]:
            ax[k].plot(x_, w[col].cumsum() * 1e4, color=colr, label=lab)
        ax[k].axhline(0, color=INK, lw=0.8)
        ax[k].set_ylabel("cumulative net, bp")
        ax[k].set_title(f"Test 2 walk-forward, costs x{m}")
        ax[k].legend(fontsize=8)
    fig.tight_layout()
    save(fig, FIG, "B3_walkforward")

    fig, ax = plt.subplots(figsize=(7, 4))
    df["q"] = pd.qcut(df.z_n, 5, labels=False)
    gg = df.assign(p=df.x * df.r_LH * 1e4).groupby("q").p
    mm, se = gg.mean(), gg.std() / np.sqrt(gg.count())
    ax.bar(mm.index, mm, yerr=1.96 * se, color=BLUE, capsize=3)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(5), ["lowest n", "2", "3", "4", "highest n"])
    ax.set_ylabel("gross A1 return, bp/day (95% CI)")
    ax.set_title("Momentum by branching-ratio quintile (vs its own last 60 days)")
    fig.tight_layout()
    save(fig, FIG, "B4_quintiles")
    res["quintiles_gross_bp"] = mm.round(3).to_dict()

    sp = json.loads((REP / "summary.json").read_text()) if (REP / "summary.json").exists() else {}
    sp["stage_b"] = res
    (REP / "summary.json").write_text(json.dumps(sp, indent=1, default=float))
    df.to_csv(RES / "stage_b_days.csv", index=False)


if __name__ == "__main__":
    main()
