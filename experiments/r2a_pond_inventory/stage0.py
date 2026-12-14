"""R2-A Stage 0: three free diagnostics on the development data (8 thin names, 17-28 Mar 2025).

    .venv-arm\\Scripts\\python experiments/r2a_pond_inventory/stage0.py

0a long-horizon markouts of E2's registered inside-quote fills (Nasdaq mid, NBBO mid, closing cross);
0b flow anatomy (sign persistence, imbalance, passive exit time);
0c rival census on the raw order-by-order data (improving orders, pennying hazard, how they fared).
Writes results/stage0_*.csv|pkl, results/km_curves.pkl (used by the simulator), figures A0_*,
and the stage0 block of report/summary.json. Progress: results/stage0.log.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common.style import (BLUE, GREEN, INK, INK2, ORANGE, PALETTE, RED, VIOLET, plt, save,  # noqa: E402
                          setup_logging)
import r2alib as L  # noqa: E402

RES, REP = HERE / "results", HERE / "report"
FIG = REP / "figs"
MIN_H = [2, 5, 10, 30, 60, 120]
FEE_E2 = L.REBATE - (L.COMMISSION + L.CLEARING)       # E2's per-share convention (+0.20 - 0.37 c)


def clustered(df, col, keys=("symbol", "date")):
    g = df.groupby(list(keys))[col].mean().dropna()
    if len(g) < 2:
        return np.nan, np.nan, np.nan, len(g)
    m, se = g.mean(), g.std(ddof=1) / np.sqrt(len(g))
    return float(m), float(se), float(m / se) if se > 0 else np.nan, int(len(g))


# ------------------------------------------------------------------ day context (marks per day)
def day_marks(sym, date):
    day = L.load(sym, date)
    px, vol, _ = L.closing_cross(sym, date)
    t1559 = L.t_of(day, date, "15:59:00")
    t0945 = L.t_of(day, date, "09:45:00")
    nb, na, nm = L.nasdaq_at(day, [t0945, t1559])
    q = np.array([L.ns_at(date, "09:45:00"), L.ns_at(date, "15:59:00")])
    bb, ba = L.nbbo_at(sym, day, q)
    return {"day": day, "cross": px, "cross_vol": vol, "nas_0945": nm[0], "nas_1559": nm[1],
            "nbbo_0945": (bb[0] + ba[0]) / 2, "nbbo_1559": (bb[1] + ba[1]) / 2}


def stage0a(log, marks, names):
    f = pd.read_pickle(HERE.parent / "e2_pond/results/confirm_fills.pkl")
    f = f[f.config == "inside"].copy()
    assert set(L.load(f.symbol.iloc[0], f.date.iloc[0])["events"].etype.iloc[f.event_idx.iloc[:5]]) <= {0, 1}
    rows = []
    for (sym, date), g in f.groupby(["symbol", "date"]):
        m = marks[(sym, date)]
        day = m["day"]
        dl = L.dates(sym)
        k = dl.index(date)
        nxt = marks.get((sym, dl[k + 1])) if k + 1 < len(dl) else None
        t = g.t.to_numpy(float)
        side, px = g.side.to_numpy(), g.px.to_numpy(float)
        half = g.spread_at_fill.to_numpy(float) / 2
        out = {"symbol": sym, "date": date, "t": t, "side": side, "px": px, "size": g["size"].to_numpy(),
               "half_spread": half}
        tmax = day["timeline"].t.iloc[-1]
        abs_ns = day["t0_ns"] + (t * 1e9).astype(np.int64)
        for h in MIN_H:
            th = t + 60 * h
            _, _, mid = L.nasdaq_at(day, th)
            bb, ba = L.nbbo_at(sym, day, abs_ns + int(60 * h * 1e9))
            ok = th <= min(tmax, L.t_of(day, date, "15:59:59"))
            out[f"nas_{h}m"] = np.where(ok, mid, np.nan)
            out[f"nbbo_{h}m"] = np.where(ok, (bb + ba) / 2, np.nan)
        out["nas_close"] = np.full(len(t), m["nas_1559"])
        out["nbbo_close"] = np.full(len(t), m["nbbo_1559"])
        out["cross_close"] = np.full(len(t), m["cross"])
        for key in ("nas_0945", "nbbo_0945"):
            out[f"{key.split('_')[0]}_next0945"] = np.full(len(t), nxt[key] if nxt else np.nan)
        out["nas_nextclose"] = np.full(len(t), nxt["nas_1559"] if nxt else np.nan)
        out["nbbo_nextclose"] = np.full(len(t), nxt["nbbo_1559"] if nxt else np.nan)
        out["cross_nextclose"] = np.full(len(t), nxt["cross"] if nxt else np.nan)
        rows.append(pd.DataFrame(out))
    a = pd.concat(rows, ignore_index=True)
    hz = [f"{h}m" for h in MIN_H] + ["close", "next0945", "nextclose"]
    marks_cols = {"nas": "Nasdaq mid", "nbbo": "NBBO mid", "cross": "closing cross"}
    table = []
    for mk in marks_cols:
        for h in hz:
            col = f"{mk}_{h}"
            if col not in a:
                continue
            a[f"net_{col}"] = a.side * (a[col] - a.px) + FEE_E2
            a[f"frac_{col}"] = a[f"net_{col}"] / a.half_spread
            mm, se, tt, nd = clustered(a, f"net_{col}")
            fr = clustered(a, f"frac_{col}")[0]
            table.append({"mark": mk, "horizon": h, "net_c": mm * 100, "se_c": se * 100, "t": tt,
                          "name_days": nd, "fills": int(a[f"net_{col}"].notna().sum()), "frac_half_spread": fr})
    tab = pd.DataFrame(table)
    tab.to_csv(RES / "stage0a_markouts.csv", index=False)
    a.to_pickle(RES / "stage0a_fills.pkl")
    # per name table
    per = []
    for sym in names + ["pooled"]:
        g = a if sym == "pooled" else a[a.symbol == sym]
        r = {"symbol": sym}
        for col, lab in (("nas_2m", "2min"), ("nas_30m", "30min"), ("cross_close", "close"),
                         ("cross_nextclose", "next_close")):
            mm, se, tt, nd = clustered(g, f"net_{col}")
            r[f"{lab}_c"], r[f"{lab}_t"] = mm * 100, tt
        per.append(r)
    per = pd.DataFrame(per)
    per.to_csv(RES / "stage0a_by_name.csv", index=False)
    log.info("0a markouts (c/share):\n%s\n%s", tab.round(3).to_string(), per.round(2).to_string())

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    xs = {f"{h}m": h * 60 for h in MIN_H}
    xs.update({"close": None, "next0945": None, "nextclose": None})
    for mk, col in (("nas", BLUE), ("nbbo", ORANGE), ("cross", GREEN)):
        s = tab[tab.mark == mk].copy()
        # place the day-boundary horizons at their median elapsed time
        xv = []
        for h in s.horizon:
            if h.endswith("m"):
                xv.append(int(h[:-1]) * 60)
            elif h == "close":
                xv.append(float(np.median(L.t_of(marks[(a.symbol.iloc[0], a.date.iloc[0])]["day"], a.date.iloc[0], "15:59:00") - a.t)))
            elif h == "next0945":
                xv.append(xv[-1] + 17.75 * 3600 if len(xv) else 6e4)
            else:
                xv.append(23400 + float(np.median(23340 - a.t)) + 17.5 * 3600)
        s["x"] = xv
        s = s.sort_values("x")
        ax.errorbar(s.x, s.net_c, yerr=1.96 * s.se_c, marker="o", capsize=3, color=col, label=marks_cols[mk])
    ax.set_xscale("log")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("time after the fill (s, log scale; last three points = close, next 09:45, next close)")
    ax.set_ylabel("net markout, cents per share")
    ax.set_title("0a. E2's inside-quote fills marked further out (mean, 95% band, day-clustered)")
    ax.legend(fontsize=8)
    save(fig, FIG, "A0_long_markout")
    return a, tab, per


def stage0b(log, names):
    acf_sign, acf_vol, imb, exits = [], [], [], []
    for sym in names:
        dl = L.dates(sym)
        days = {d: L.load(sym, d) for d in dl}
        num = np.zeros(51)
        cnt = np.zeros(51)
        numv = np.zeros(25)
        cntv = np.zeros(25)
        allsg, allv = [], []
        for d, day in days.items():
            ev = day["events"]
            tr = ev[ev.etype.isin([0, 1])]
            sg = np.where(tr.etype == 0, 1.0, -1.0)
            allsg.append(sg)
            vb = tr.loc[tr.etype == 0, "size"].sum()
            vs = tr.loc[tr.etype == 1, "size"].sum()
            imb.append({"symbol": sym, "date": d, "abs_imb": abs(vb - vs) / max(vb + vs, 1), "trades": len(tr),
                        "buy_vol": int(vb), "sell_vol": int(vs)})
            bins = (tr.t // 300).astype(int)
            nv = pd.Series(sg * tr["size"].to_numpy()).groupby(bins.to_numpy()).sum().reindex(range(78), fill_value=0.0).to_numpy()
            allv.append(nv)
        # pooled-within-name ACF: demean by the name's mean sign
        mu = np.concatenate(allsg).mean() if allsg else 0
        var = np.concatenate(allsg).var() if allsg else 1
        for sg in allsg:
            x = sg - mu
            for k in range(1, 51):
                if len(x) > k:
                    num[k] += (x[:-k] * x[k:]).sum()
                    cnt[k] += len(x) - k
        muv = np.concatenate(allv).mean()
        varv = np.concatenate(allv).var()
        for nv in allv:
            x = nv - muv
            for k in range(1, 25):
                numv[k] += (x[:-k] * x[k:]).sum()
                cntv[k] += len(x) - k
        acf_sign.append({"symbol": sym, **{k: num[k] / cnt[k] / var for k in range(1, 51) if cnt[k]}})
        acf_vol.append({"symbol": sym, **{k: numv[k] / cntv[k] / varv for k in range(1, 25) if cntv[k] and varv > 0}})
        # passive exit time for E2's fills
    f = pd.read_pickle(HERE.parent / "e2_pond/results/confirm_fills.pkl")
    f = f[f.config == "inside"]
    for sym in names:
        dl = L.dates(sym)
        days = {d: L.load(sym, d) for d in dl}
        # per day: aggressor prints with (abs day index, t, price, size, sign)
        pr = []
        for k, d in enumerate(dl):
            day = days[d]
            ev = day["events"]
            p = day["prints"].merge(ev[["etype", "t"]], left_on="event_idx", right_index=True)
            p = p[p.etype.isin([0, 1])]
            pr.append(pd.DataFrame({"k": k, "t": p.t.to_numpy(), "price": p.price.to_numpy(),
                                    "size": p["size"].to_numpy(), "sg": np.where(p.etype == 0, 1, -1)}))
        pr = pd.concat(pr, ignore_index=True)
        pr["clock"] = pr.k * 23400.0 + pr.t
        for _, r in f[f.symbol == sym].iterrows():
            k = dl.index(r.date)
            day = days[r.date]
            b, a, _ = L.nasdaq_at(day, [r.t], strict=True)
            if r.side > 0:
                wb = a[0] - L.TICK
                m = (pr.sg == 1) & (pr.price >= wb - 1e-9)
            else:
                wb = b[0] + L.TICK
                m = (pr.sg == -1) & (pr.price <= wb + 1e-9)
            c0 = k * 23400.0 + r.t
            later = pr[m & (pr.clock > c0)]
            cum = later["size"].cumsum().to_numpy()
            j = np.searchsorted(cum, r["size"])
            dt = float(later.clock.iloc[j] - c0) if j < len(cum) else np.inf
            end_day = (k + 1) * 23400.0 - c0
            end_next = (k + 2) * 23400.0 - c0 if k + 1 < len(dl) else np.nan
            exits.append({"symbol": sym, "date": r.date, "side": r.side, "size": r["size"], "exit_s": dt,
                          "by_close": dt <= end_day, "by_next_close": (dt <= end_next) if np.isfinite(end_next) else np.nan,
                          "censor_s": (len(dl) * 23400.0 - c0)})
    acf_sign = pd.DataFrame(acf_sign).set_index("symbol")
    acf_vol = pd.DataFrame(acf_vol).set_index("symbol")
    imb = pd.DataFrame(imb)
    ex = pd.DataFrame(exits)
    acf_sign.to_csv(RES / "stage0b_acf_sign.csv")
    acf_vol.to_csv(RES / "stage0b_acf_vol5m.csv")
    imb.to_csv(RES / "stage0b_imbalance.csv", index=False)
    ex.to_csv(RES / "stage0b_exit_times.csv", index=False)
    fin = ex.exit_s.replace(np.inf, np.nan)
    q = {"median_h": float(np.nanmedian(ex.exit_s.replace(np.inf, 1e12)) / 3600),
         "p75_h": float(np.quantile(ex.exit_s.replace(np.inf, 1e12), 0.75) / 3600),
         "share_not_by_close": float(1 - ex.by_close.mean()),
         "share_not_by_next_close": float(1 - ex.by_next_close.dropna().astype(float).mean()),
         "fills": len(ex)}
    q["median_h"] = q["median_h"] if q["median_h"] < 1e6 else float("inf")
    q["p75_h"] = q["p75_h"] if q["p75_h"] < 1e6 else float("inf")
    log.info("0b exit times (trading hours): %s", q)
    log.info("0b |B-S|/total by name: %s", imb.groupby("symbol").abs_imb.median().round(3).to_dict())

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax = axes[0]
    for i, (sym, r) in enumerate(acf_sign.iterrows()):
        ax.plot(r.index.astype(int), r.values, color=PALETTE[i % 8], lw=1, alpha=0.7, label=sym)
    ax.plot(acf_sign.columns.astype(int), acf_sign.mean().values, color=INK, lw=2.5, label="mean of names")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("lag (trades)")
    ax.set_ylabel("autocorrelation of trade sign")
    ax.set_title("Who traded next: buy (+1) or sell (-1)")
    ax.legend(fontsize=6, ncol=2)
    ax = axes[1]
    for i, (sym, r) in enumerate(acf_vol.iterrows()):
        ax.plot(r.index.astype(int) * 5, r.values, color=PALETTE[i % 8], lw=1, alpha=0.7)
    ax.plot(acf_vol.columns.astype(int) * 5, acf_vol.mean().values, color=INK, lw=2.5)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("lag (minutes)")
    ax.set_title("Net signed volume per 5 minutes")
    ax = axes[2]
    ax.hist(imb.abs_imb, bins=20, color=BLUE, alpha=0.8)
    ax.set_xlabel("|buy volume - sell volume| / total, per name-day")
    ax.set_title(f"One-sided days (median {imb.abs_imb.median():.2f})")
    fig.tight_layout()
    save(fig, FIG, "A0_flow_persistence")

    fig, ax = plt.subplots(figsize=(7.5, 4))
    v = np.sort(ex.exit_s.to_numpy() / 3600)
    y = np.arange(1, len(v) + 1) / len(v)
    ax.step(np.where(np.isfinite(v), v, np.nan), y, where="post", color=BLUE)
    ax.axvline(6.5, color=ORANGE, ls="--", lw=1)
    ax.text(6.6, 0.05, "one trading day (6.5 h)", color=ORANGE, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("trading hours until opposite flow at our would-be exit price covers the fill")
    ax.set_ylabel("share of fills offset")
    ax.set_title(f"0b. Passive exit time: median {q['median_h']:.1f} h; {q['share_not_by_close']:.0%} not by the close")
    save(fig, FIG, "A0_exit_time")
    return acf_sign, imb, ex, q


def stage0c(log, names, marks):
    rows, spread_share = [], []
    for sym in names:
        for d in L.dates(sym):
            x = L.improving_orders(sym, d)
            day = marks[(sym, d)]["day"]
            tl = day["timeline"]
            dt = np.diff(np.r_[tl.t.to_numpy(), L.t_of(day, d, "16:00:00")])
            sp = tl.spread.to_numpy(float)
            ok = np.isfinite(sp)
            ticks = sp / L.TICK
            spread_share.append({"symbol": sym, "date": d,
                                 "share_ge4": float((dt * (ticks >= 4 - 1e-6) * ok).sum() / (dt * ok).sum()),
                                 "share_ge10": float((dt * (ticks >= 10 - 1e-6) * ok).sum() / (dt * ok).sum())})
            if len(x):
                # markouts of the filled shares of each improving order
                cross = marks[(sym, d)]["cross"]
                m120, mclose, w = [], [], []
                for _, r in x.iterrows():
                    a_, b_, wsum = 0.0, 0.0, 0
                    for (tf, q) in r.fills:
                        tday = (tf - day["t0_ns"]) / 1e9
                        _, _, mid = L.nasdaq_at(day, [tday + 120])
                        a_ += q * r.side * (mid[0] - r.price)
                        b_ += q * r.side * (cross - r.price)
                        wsum += q
                    m120.append(a_ / wsum if wsum else np.nan)
                    mclose.append(b_ / wsum if wsum else np.nan)
                x["mk120"] = m120
                x["mkclose"] = mclose
                rows.append(x)
    imp = pd.concat(rows, ignore_index=True)
    ss = pd.DataFrame(spread_share)
    hid = []
    for sym in names:
        for d in L.dates(sym):
            raw = L.raw_mbo(sym, d)
            lo, hi = L.ns_at(d, "09:30:05"), L.ns_at(d, "16:00:00")
            tr = raw[(raw.action == "T") & (raw.ts_event >= lo) & (raw.ts_event < hi)]
            hid.append({"symbol": sym, "date": d, "hidden_share_ex_cross":
                        float(tr.loc[tr.side == "N", "size"].sum() / max(tr["size"].sum(), 1))})
    hid = pd.DataFrame(hid)
    imp.drop(columns=["fills"]).to_csv(RES / "stage0c_improving_orders.csv", index=False)
    km = {}
    t_all, s_all = L.kaplan_meier(imp.penny_time, imp.pennied)
    km["pooled"] = (t_all, s_all, int(imp.pennied.sum()))
    per = []
    for sym in names:
        g = imp[imp.symbol == sym]
        tt, s = L.kaplan_meier(g.penny_time, g.pennied) if len(g) else (np.array([]), np.array([]))
        km[sym] = (tt, s, int(g.pennied.sum()))
        nd = ss[ss.symbol == sym]
        filled = g[g.filled_shares > 0]
        per.append({"symbol": sym, "share_time_spread_ge4": nd.share_ge4.mean(), "share_time_spread_ge10": nd.share_ge10.mean(),
                    "improving_per_day": len(g) / max(len(nd), 1), "median_size": float(g["size"].median()) if len(g) else np.nan,
                    "median_lifetime_s": float(g.lifetime.median()) if len(g) else np.nan,
                    "pennied_events": int(g.pennied.sum()),
                    "penny_median_s": L.km_quantile(tt, s, 0.5) if len(tt) else np.inf,
                    "penny_p25_s": L.km_quantile(tt, s, 0.25) if len(tt) else np.inf,
                    "share_filled": float((g.filled_shares > 0).mean()) if len(g) else np.nan,
                    "rival_mk120_c": float(np.average(filled.mk120, weights=filled.filled_shares) * 100) if len(filled) else np.nan,
                    "rival_mkclose_c": float(np.average(filled.mkclose.dropna(), weights=filled.loc[filled.mkclose.notna(), "filled_shares"]) * 100) if filled.mkclose.notna().any() else np.nan,
                    "hidden_share_ex_cross": hid[hid.symbol == sym].hidden_share_ex_cross.mean()})
    per = pd.DataFrame(per)
    filled = imp[imp.filled_shares > 0]
    mk = filled.groupby(["symbol", "date"]).apply(
        lambda g: pd.Series({"mk120": np.average(g.mk120, weights=g.filled_shares),
                             "mkclose": np.average(g.mkclose, weights=g.filled_shares) if g.mkclose.notna().all() else np.nan}),
        include_groups=False).reset_index()
    pooled = {"improving_orders": len(imp), "pennied": int(imp.pennied.sum()),
              "penny_median_s": L.km_quantile(t_all, s_all, 0.5), "penny_p25_s": L.km_quantile(t_all, s_all, 0.25),
              "penny_p10_s": L.km_quantile(t_all, s_all, 0.10),
              "S_at_5s": float(np.interp(5, t_all, s_all, left=1.0)), "S_at_60s": float(np.interp(60, t_all, s_all, left=1.0)),
              "S_at_600s": float(np.interp(600, t_all, s_all, left=1.0)),
              "share_filled": float((imp.filled_shares > 0).mean()),
              "rival_mk120_c": float(mk.mk120.mean() * 100), "rival_mk120_t": float(mk.mk120.mean() / (mk.mk120.std(ddof=1) / np.sqrt(len(mk)))),
              "rival_mkclose_c": float(mk.mkclose.mean() * 100),
              "rival_mkclose_t": float(mk.mkclose.mean() / (mk.mkclose.std(ddof=1) / np.sqrt(mk.mkclose.notna().sum()))),
              "rival_name_days": int(len(mk)), "hidden_share_ex_cross": float(hid.hidden_share_ex_cross.mean()),
              "share_time_spread_ge4": float(ss.share_ge4.mean()), "share_time_spread_ge10": float(ss.share_ge10.mean())}
    pickle.dump(km, open(RES / "km_curves.pkl", "wb"))
    per.to_csv(RES / "stage0c_by_name.csv", index=False)
    log.info("0c rival census:\n%s\n%s", per.round(3).to_string(), pooled)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.step(np.r_[0, t_all], np.r_[1, s_all], where="post", color=INK, lw=2.5, label=f"pooled ({pooled['pennied']} pennied)")
    for i, sym in enumerate(names):
        tt, s, n = km[sym]
        if len(tt):
            ax.step(np.r_[0, tt], np.r_[1, s], where="post", color=PALETTE[i % 8], lw=1, alpha=0.8, label=f"{sym} ({n})")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("seconds after an improving order appears")
    ax.set_ylabel("share not yet bettered by another order")
    ax.set_title("0c. Pennying hazard (Kaplan-Meier, censored at cancel/fill)")
    ax.legend(fontsize=6, ncol=2)
    save(fig, FIG, "A0_penny_hazard")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(per))
    for ax, col, lab in ((axes[0], "rival_mk120_c", "120 s"), (axes[1], "rival_mkclose_c", "the close (cross price)")):
        v = per[col].to_numpy()
        ax.bar(x, v, color=[GREEN if y > 0 else RED for y in np.nan_to_num(v)])
        ax.set_xticks(x, per.symbol, rotation=45)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_ylabel("cents per share, gross of fees")
        pc = pooled["rival_mk120_c"] if "120" in col else pooled["rival_mkclose_c"]
        pt = pooled["rival_mk120_t"] if "120" in col else pooled["rival_mkclose_t"]
        ax.set_title(f"Real improving orders, markout at {lab}\npooled {pc:+.1f} c (t {pt:.1f})")
    fig.tight_layout()
    save(fig, FIG, "A0_rival_markout")
    return imp, per, pooled, km


def main():
    log = setup_logging(RES / "stage0.log", "r2a0")
    names = L.DEV_NAMES
    marks = {}
    for sym in names:
        for d in L.dates(sym):
            marks[(sym, d)] = day_marks(sym, d)
    log.info("marks ready for %d name-days; days without a closing cross: %s", len(marks),
             [k for k, v in marks.items() if not np.isfinite(v["cross"])])
    a, tab, per_a = stage0a(log, marks, names)
    acf, imb, ex, q = stage0b(log, names)
    imp, per_c, pooled_c, km = stage0c(log, names, marks)
    sp = REP / "summary.json"
    summ = json.loads(sp.read_text()) if sp.exists() else {}
    summ["stage0"] = {
        "0a_markouts": tab.round(4).to_dict("records"), "0a_by_name": per_a.round(3).to_dict("records"),
        "0b_exit_time": q, "0b_abs_imbalance_median": float(imb.abs_imb.median()),
        "0b_sign_acf_mean_lag1_5_20": [float(acf.mean()[k]) for k in (1, 5, 20)],
        "0c_pooled": pooled_c, "0c_by_name": per_c.round(4).replace([np.inf], 1e9).to_dict("records"),
        "cross_rule": "largest side-N trade print in [16:00:00, 16:00:30) ET in the Nasdaq MBO; volume = side-N prints at that timestamp and price",
        "days_without_cross": [f"{k[0]} {k[1]}" for k, v in marks.items() if not np.isfinite(v["cross"])]}
    REP.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(summ, indent=1, default=float))
    log.info("stage 0 done")


if __name__ == "__main__":
    main()
