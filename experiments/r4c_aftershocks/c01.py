"""R4-C steps C0 (the picture without a model) and C1 (pooled Hawkes ladder on the frozen engine), and the gate into C2.

    .venv-arm\\Scripts\\python experiments/r4c_aftershocks/c01.py

Input: data/r4/c/slots_dev.npz (shocks.py). Engine: minihawks.hawkes.core (tag engine-freeze-r2), not edited.
Writes report/summary.json (C0, C1, gate), report/figs/C0_*.png, C1_*.png. Progress: results/c01.log.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / "src"))
from common.style import BLUE, GREEN, GRID, INK2, ORANGE, RED, VIOLET, plt, save, setup_logging  # noqa: E402
from minihawks.hawkes import core  # noqa: E402

RES, REP = HERE / "results", HERE / "report"
FIG = REP / "figs"
HALF = np.array([0.25, 1.0, 5.0])
BETAS = np.log(2) / HALF
NT = 6
HS = [1, 2, 4, 8, 16, 24, 40]
log = None


def load():
    z = np.load("data/r4/c/slots_dev.npz", allow_pickle=False)
    d = {k: z[k] for k in z.files}
    D, N, K = d["e"].shape
    d["D"], d["N"], d["K"] = D, N, K
    # time-major flat arrays: slot g = day*8 + k
    d["E"] = np.transpose(d["e"], (0, 2, 1)).reshape(D * K, N)
    d["Z"] = np.transpose(d["z"], (0, 2, 1)).reshape(D * K, N)
    d["S"] = np.transpose(d["shock"], (0, 2, 1)).reshape(D * K, N).astype(np.int8)
    d["SV"] = np.isfinite(d["Z"])
    d["tend"] = (np.arange(D)[:, None] + d["slot_end"][None, :]).reshape(-1)       # clock time of each slot's end
    d["kof"] = np.tile(np.arange(K), D)
    d["dof"] = np.repeat(np.arange(D), K)
    return d


def peers_of(d, g, i):
    return d["peers"][d["month_of_day"][d["dof"][g]], i]


# ----------------------------------------------------------------------------- C0
def clustered_mean(x, groups):
    m = np.isfinite(x)
    x, groups = x[m], groups[m]
    n = len(x)
    mu = x.mean()
    s = np.bincount(np.unique(groups, return_inverse=True)[1], weights=x - mu)
    se = np.sqrt((s ** 2).sum()) / n
    return float(mu), float(se), float(mu / se) if se > 0 else np.nan, int(n)


def c0(d):
    E, S, Z, SV = d["E"], d["S"], d["Z"], d["SV"]
    G, N = E.shape
    CS = np.vstack([np.zeros((1, N)), np.cumsum(np.nan_to_num(E), axis=0)])          # CS[g] = sum of slots < g
    gi, ii = np.nonzero(S)
    sgn = S[gi, ii].astype(float)
    zz = np.abs(Z[gi, ii])
    P = d["peers"][d["month_of_day"][d["dof"][gi]], ii]                              # (n, 10)
    okp = P[:, 0] >= 0
    gi, ii, sgn, zz, P = gi[okp], ii[okp], sgn[okp], zz[okp], P[okp]
    day = d["dof"][gi]
    paths, own = {}, {}
    for h in HS:
        ok = gi + h < G
        pe = CS[np.minimum(gi + 1 + h, G)[:, None], P] - CS[(gi + 1)[:, None], P]       # peers' slots g+1..g+h
        val = sgn * pe.mean(axis=1) * 1e4
        val[~ok] = np.nan
        paths[h] = val
        ov = sgn * (CS[np.minimum(gi + 1 + h, G), ii] - CS[gi + 1, ii]) * 1e4
        ov[~ok] = np.nan
        own[h] = ov
    same = sgn * np.nanmean(E[gi[:, None], P], axis=1) * 1e4
    kinds = {"all": np.ones(len(gi), bool), "overnight": d["kof"][gi] == 0, "intraday": d["kof"][gi] != 0,
             "|z|>=5": zz >= 5, "up": sgn > 0, "down": sgn < 0}
    out = {"n_shocks": int(len(gi)), "path": {}, "own": {}, "same_slot": {}}
    for kname, m in kinds.items():
        out["path"][kname] = {h: clustered_mean(paths[h][m], day[m]) for h in HS}
        out["own"][kname] = {h: clustered_mean(own[h][m], day[m]) for h in HS}
        out["same_slot"][kname] = clustered_mean(same[m], day[m])
    # Omori: same/opposite-sign peer shock rate at lag l, over the unconditional rate of that slot type and sign
    K = d["K"]
    base = {}
    for s in (1, -1):
        base[s] = np.array([(S[d["kof"] == k] == s).sum() / SV[d["kof"] == k].sum() for k in range(K)])
    lags = np.arange(1, 41)
    om = {"lag": lags.tolist(), "dt": [], "same": [], "opp": [], "same_se": [], "opp_se": []}
    for L in lags:
        ok = gi + L < G
        g2 = gi[ok] + L
        PP = P[ok]
        sv = SV[g2[:, None], PP]
        ss = S[g2[:, None], PP] * sgn[ok][:, None]
        kk = d["kof"][g2]
        for nm, val in (("same", 1), ("opp", -1)):
            hit = ((ss == val) & sv).sum(axis=1).astype(float)
            # expected: peers scored x unconditional rate of the sign that counts as same/opposite here
            exp_up, exp_dn = base[1][kk], base[-1][kk]
            sign_needed = sgn[ok] * val
            exp = sv.sum(axis=1) * np.where(sign_needed > 0, exp_up, exp_dn)
            r = hit.sum() / exp.sum()
            # day-clustered se of the ratio (delta method on the per-day sums)
            dd = day[ok]
            u = np.unique(dd, return_inverse=True)[1]
            H, X = np.bincount(u, hit), np.bincount(u, exp)
            se = np.sqrt((((H - r * X)) ** 2).sum()) / X.sum()
            om[nm].append(float(r))
            om[nm + "_se"].append(float(se))
        om["dt"].append(float(np.mean(d["tend"][np.minimum(gi[ok] + L, G - 1)] - d["tend"][gi[ok]])))
    dt = np.array(om["dt"])
    exc = np.array(om["same"]) - 1
    fits = {}
    m = exc > 0
    if m.sum() >= 5:
        lp = np.polyfit(np.log(dt[m]), np.log(exc[m]), 1)
        le = np.polyfit(dt[m], np.log(exc[m]), 1)
        sse_p = float(((np.log(exc[m]) - np.polyval(lp, np.log(dt[m]))) ** 2).sum())
        sse_e = float(((np.log(exc[m]) - np.polyval(le, dt[m])) ** 2).sum())
        fits = {"power_exponent": float(-lp[0]), "power_sse_log": sse_p, "exp_half_life_days": float(np.log(2) / -le[0]) if le[0] < 0 else None,
                "exp_sse_log": sse_e, "better": "power law" if sse_p < sse_e else "exponential", "points_used": int(m.sum())}
    om["fits_same_sign_excess"] = fits
    out["omori"] = om
    # figures
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    cols = {"all": INK2, "overnight": BLUE, "intraday": ORANGE, "|z|>=5": RED, "up": GREEN, "down": VIOLET}
    for kname, c in cols.items():
        mu = [out["path"][kname][h][0] for h in HS]
        se = [out["path"][kname][h][1] for h in HS]
        axes[0].errorbar(HS, mu, yerr=[2 * s for s in se], fmt="o-", color=c, capsize=3, lw=1.3, label=f"{kname} (same slot {out['same_slot'][kname][0]:.0f} bp)")
    axes[0].axhline(0, color=INK2, lw=.8)
    axes[0].set_xscale("log")
    axes[0].set_xticks(HS, [str(h) for h in HS])
    axes[0].set_xlabel("slots after the shock's own slot (8 = one day, 40 = five days)")
    axes[0].set_ylabel("peers' cumulative excess return x shock sign, bp (±2 se)")
    axes[0].set_title("C0: do peers follow a shock after its own hour? (>0 = same direction)", fontsize=10)
    axes[0].legend(fontsize=7)
    mu = [out["own"]["all"][h][0] for h in HS]
    axes[1].plot(HS, mu, "o-", color=RED, label="the shocked stock itself (all shocks)")
    axes[1].plot(HS, [out["path"]["all"][h][0] for h in HS], "o-", color=INK2, label="its 10 peers (all shocks)")
    axes[1].axhline(0, color=INK2, lw=.8)
    axes[1].set_xscale("log")
    axes[1].set_xticks(HS, [str(h) for h in HS])
    axes[1].set_xlabel("slots after the shock")
    axes[1].set_ylabel("bp x shock sign")
    axes[1].set_title("Own path vs peers' path after the shock", fontsize=10)
    axes[1].legend(fontsize=8)
    save(fig, FIG, "C0_peer_path")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.errorbar(dt, np.array(om["same"]), yerr=2 * np.array(om["same_se"]), fmt="o", color=RED, ms=4, label="same-sign peer shocks")
    ax.errorbar(dt * 1.03, np.array(om["opp"]), yerr=2 * np.array(om["opp_se"]), fmt="s", color=BLUE, ms=4, label="opposite-sign peer shocks")
    ax.axhline(1, color=INK2, lw=.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("clock time after the shock (trading days, log)")
    ax.set_ylabel("peer shock rate / unconditional rate (log)")
    t = f"power-law exponent {fits.get('power_exponent', np.nan):.2f}, exp. half-life {fits.get('exp_half_life_days') or np.nan:.2f} d; better: {fits.get('better')}"
    ax.set_title("C0 Omori curve: peers' shock rate after a shock\n" + t, fontsize=9)
    ax.legend(fontsize=8)
    save(fig, FIG, "C0_omori")
    log.info("C0: n=%d; path all h=8 %s; |z|>=5 h=8 %s; omori fits %s", len(gi), out["path"]["all"][8], out["path"]["|z|>=5"][8], fits)
    return out


# ----------------------------------------------------------------------------- C1 events
def build_events(d, marked=False):
    """Per stock: event times, types, marks; and per stock the list of target rows. Same-slot order: own, peers, market."""
    S, Z, SV, tend = d["S"], d["Z"], d["SV"], d["tend"]
    G, N = S.shape
    up_tot = (S == 1).sum(axis=1)
    dn_tot = (S == -1).sum(axis=1)
    v_tot = SV.sum(axis=1)
    mag = np.minimum(np.abs(np.nan_to_num(Z)) / 3, 3) if marked else np.ones_like(Z)
    ev = []
    for i in range(N):
        tt, cc, ww, pr = [], [], [], []
        g_own = np.flatnonzero(S[:, i] != 0)
        for g in g_own:
            tt.append(tend[g]); cc.append(0 if S[g, i] > 0 else 1); ww.append(mag[g, i]); pr.append(0)
        # peers change monthly: use the peer list of each slot's month
        P_all = d["peers"][d["month_of_day"][d["dof"]], i]          # (G, 10)
        has = P_all[:, 0] >= 0
        Pm = np.where(P_all >= 0, P_all, 0)
        sp = np.take_along_axis(S, Pm, axis=1) * has[:, None]
        svp = np.take_along_axis(SV, Pm, axis=1) & has[:, None]
        mp = np.take_along_axis(mag, Pm, axis=1)
        gg, jj = np.nonzero(sp)
        for g, j in zip(gg, jj):
            tt.append(tend[g]); cc.append(2 if sp[g, j] > 0 else 3); ww.append(mp[g, j] / 10); pr.append(1)
        # market: other names (not i, not peers), share with a shock of each sign
        own_u, own_d, own_v = (S[:, i] == 1), (S[:, i] == -1), SV[:, i]
        oth_u = up_tot - own_u - (sp == 1).sum(axis=1)
        oth_d = dn_tot - own_d - (sp == -1).sum(axis=1)
        oth_v = v_tot - own_v - svp.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            fu, fd = oth_u / oth_v, oth_d / oth_v
        for typ, f in ((4, fu), (5, fd)):
            g2 = np.flatnonzero(np.nan_to_num(f) > 0)
            tt.extend(tend[g2]); cc.extend([typ] * len(g2)); ww.extend(f[g2]); pr.extend([2] * len(g2))
        tt, cc, ww, pr = map(np.asarray, (tt, cc, ww, pr))
        o = np.lexsort((pr, tt))
        ev.append((tt[o].astype(float), cc[o].astype(np.int64), ww[o].astype(float)))
    return ev


def precompute(d, ev):
    """Engine pieces per stock: R at target (own) events, and helpers for windowed compensators."""
    rows = []
    for i, (t, c, w) in enumerate(ev):
        R = core.excitation_sums(t, c, w, BETAS, NT)
        tg = np.flatnonzero(c <= 1)
        rows.append({"t": t, "c": c, "w": w, "tg": tg, "R": R[tg], "ttg": t[tg], "ctg": c[tg]})
    return rows


def tail_at(row, T):
    m = row["t"] < T
    return core.compensator_tail(row["t"][m], row["c"][m], row["w"][m], BETAS, NT, T)


def qfactor(d, a, b, stocks):
    """Time-of-day factor: own-shock rate per unit clock time in slot k relative to the average, on [a, b)."""
    S, SV = d["S"], d["SV"]
    win = (d["tend"] > a) & (d["tend"] <= b)
    K = d["K"]
    shocks = np.array([(S[win & (d["kof"] == k)][:, stocks] != 0).sum() for k in range(K)], float)
    scored = np.array([SV[win & (d["kof"] == k)][:, stocks].sum() for k in range(K)], float)
    L = d["slot_len"]
    rate_t = shocks / np.maximum(scored, 1) / L
    avg = shocks.sum() / (scored * L).sum()
    q = rate_t / avg
    s_int = float((scored * L * q).sum())
    return q, s_int


def window(d, pre, a, b, stocks, mask, marked_pre=None):
    """Stack target events in [a, b) of the chosen stocks; tail over [a, b); s_ev, s_int from q on that window."""
    q, s_int = qfactor(d, a, b, stocks)
    Rs, cs, ks = [], [], []
    tail = np.zeros((NT, len(BETAS)))
    for i in stocks:
        r = pre[i]
        m = (r["ttg"] > a) & (r["ttg"] <= b)
        Rs.append(r["R"][m]); cs.append(r["ctg"][m])
        frac = r["ttg"][m] - np.floor(r["ttg"][m] - 1e-9)                 # position of the slot end within the day
        k = np.searchsorted(np.round(d["slot_end"], 9), np.round(frac, 9))
        ks.append(np.minimum(k, d["K"] - 1))
        tail += tail_at(r, b) - tail_at(r, a)
    R, c, kk = np.concatenate(Rs), np.concatenate(cs), np.concatenate(ks)
    s_ev = q[kk]
    R = R * mask[None, :, None]
    tail = tail * mask[:, None]
    return {"R": R, "c": c, "s_ev": s_ev, "s_int": np.array([s_int, s_int, 1, 1, 1, 1.0]), "tail": tail, "q": q, "k": kk}


def fit(W, start=None):
    n = len(W["c"])
    mu0, a0 = (None, None) if start is None else start
    mu, alpha, _, nit = core.mle_fit(np.zeros(n), W["c"], np.ones(n), BETAS, NT, 1.0, mu0=mu0, alpha0=a0,
                                     R=W["R"], tail=W["tail"], s_ev=W["s_ev"], s_int=W["s_int"])
    mu[2:] = 0.0
    alpha[2:] = 0.0
    return mu, alpha


def loglik(mu, alpha, W):
    """Pooled log-likelihood of the own (types 0, 1) events, written out on the engine's R and tail."""
    lam = mu[W["c"]] * W["s_ev"] + np.einsum("njk,njk->n", alpha[W["c"]], W["R"] * BETAS)
    return float(np.log(np.maximum(lam, 1e-300)).sum() - (mu[:2] * W["s_int"][:2]).sum() - np.einsum("ijk,jk->", alpha[:2], W["tail"]))


def sources(mu, alpha, W):
    """Of every 100 up (down) shocks: background, own, peers, market; same/opposite sign; by half-life."""
    out = {}
    lamc = alpha[W["c"]] * BETAS * W["R"]                 # (n, 6, 3) contribution of each source and scale
    bg = mu[W["c"]] * W["s_ev"]
    lam = bg + lamc.sum(axis=(1, 2))
    for a, nm in ((0, "up"), (1, "down")):
        m = W["c"] == a
        p = lamc[m] / lam[m, None, None]
        tot = m.sum()
        same = {0: (0, 2, 4), 1: (1, 3, 5)}[a]
        o = {"n": int(tot), "background": float((bg[m] / lam[m]).sum() / tot * 100)}
        for grp, (j_up, j_dn) in (("own", (0, 1)), ("peers", (2, 3)), ("market", (4, 5))):
            js = j_up if a == 0 else j_dn
            jo = j_dn if a == 0 else j_up
            o[f"{grp}_same"] = float(p[:, js].sum() / tot * 100)
            o[f"{grp}_opp"] = float(p[:, jo].sum() / tot * 100)
            o[f"{grp}_by_halflife"] = (p[:, [js, jo]].sum(axis=(0, 1)) / tot * 100).tolist()
            s, op = o[f"{grp}_same"], o[f"{grp}_opp"]
            o[f"{grp}_asym"] = float((s - op) / (s + op)) if s + op > 0 else None
        out[nm] = o
    return out


MODELS = {"M0": [], "M1": [0, 1], "M2": [0, 1, 4, 5], "M3": [0, 1, 2, 3, 4, 5]}


def mask_of(types):
    m = np.zeros(NT)
    m[types] = 1
    return m


def c1(d, c0out):
    t0 = time.perf_counter()
    ev = build_events(d)
    pre = precompute(d, ev)
    evm = build_events(d, marked=True)
    prem = precompute(d, evm)
    log.info("events built and R computed in %.1fs (%d events)", time.perf_counter() - t0, sum(len(e[0]) for e in ev))
    N = d["N"]
    allst = np.arange(N)
    first = d["tend"][np.argmax(d["SV"].any(axis=1))] - d["slot_len"][0]        # start of the first scored day
    a, b = float(np.floor(first)), float(d["D"])
    out = {"window": [a, b], "betas": BETAS.tolist(), "half_lives_days": HALF.tolist()}
    ins, fits = {}, {}
    for nm, types in MODELS.items():
        W = window(d, pre, a, b, allst, mask_of(types))
        t1 = time.perf_counter()
        mu, al = fit(W)
        dt = time.perf_counter() - t1
        ll = loglik(mu, al, W)
        k = 2 + 2 * len(types) * 3
        ins[nm] = {"loglik": ll, "params": k, "aic": 2 * k - 2 * ll, "fit_seconds": dt, "n_shocks": int(len(W["c"]))}
        fits[nm] = (mu, al, W)
        log.info("%s: ll %.1f aic %.1f (%.1fs)", nm, ll, 2 * k - 2 * ll, dt)
    W = window(d, prem, a, b, allst, mask_of(MODELS["M3"]))
    mu, al = fit(W)
    ll = loglik(mu, al, W)
    ins["M3m"] = {"loglik": ll, "params": 38, "aic": 76 - 2 * ll, "n_shocks": int(len(W["c"]))}
    fits["M3m"] = (mu, al, W)
    out["in_sample"] = ins
    if ins["M3"]["fit_seconds"] > 180:
        log.info("compute guard: M3 fit took %.0fs (>180s)", ins["M3"]["fit_seconds"])
    # out of sample: last 6 calendar months
    months = list(d["months"])
    mstart = {m: float(np.flatnonzero(d["month_of_day"] == i)[0]) for i, m in enumerate(months)}
    mend = {m: float(np.flatnonzero(d["month_of_day"] == i)[-1] + 1) for i, m in enumerate(months)}
    oos = {}
    for m in months[-6:]:
        ma, mb = mstart[m], mend[m]
        oos[m] = {}
        for nm, types in list(MODELS.items()) + [("M3m", MODELS["M3"])]:
            P = prem if nm == "M3m" else pre
            Wf = window(d, P, a, ma, allst, mask_of(types))
            mu, al = fit(Wf)
            We = window(d, P, ma, mb, allst, mask_of(types))
            We["s_ev"] = Wf["q"][We["k"]]          # time-of-day factor from the fitting window
            We["s_int"] = np.array([_sint(d, ma, mb, allst, Wf["q"])] * 2 + [1, 1, 1, 1.0])
            oos[m][nm] = {"loglik": loglik(mu, al, We), "n": int(len(We["c"]))}
        base = oos[m]["M0"]["loglik"]
        for nm in oos[m]:
            oos[m][nm]["gain_per_shock"] = (oos[m][nm]["loglik"] - base) / max(1, oos[m][nm]["n"])
        log.info("OOS %s: %s", m, {k: round(v["gain_per_shock"], 4) for k, v in oos[m].items()})
    out["oos"] = oos
    out["M3_beats_M2_months"] = int(sum(oos[m]["M3"]["loglik"] > oos[m]["M2"]["loglik"] for m in oos))
    mu3, al3, W3 = fits["M3"]
    out["M3"] = {"mu": mu3[:2].tolist(), "alpha": al3[:2].tolist(), "q": W3["q"].tolist(), "sources": sources(mu3, al3, W3),
                 "branching_own_rows": al3[:2].sum(axis=2).tolist()}
    mu3m, al3m, W3m = fits["M3m"]
    out["M3m"] = {"alpha": al3m[:2].tolist(), "sources": sources(mu3m, al3m, W3m)}
    # stability: 4 random quarters of names, 2 halves of dates
    rng = np.random.default_rng(14)
    perm = rng.permutation(N)
    stab = []
    for qn in range(4):
        st = np.sort(perm[qn::4])
        Wq = window(d, pre, a, b, st, mask_of(MODELS["M3"]))
        mu, al = fit(Wq)
        stab.append({"fit": f"names quarter {qn + 1}", "sources": sources(mu, al, Wq)})
    mid = float(np.floor((a + b) / 2))
    for nm, (x0, x1) in (("dates first half", (a, mid)), ("dates second half", (mid, b))):
        Wh = window(d, pre, x0, x1, allst, mask_of(MODELS["M3"]))
        mu, al = fit(Wh)
        stab.append({"fit": nm, "sources": sources(mu, al, Wh)})
    out["stability"] = stab
    asym = [s["sources"]["up"]["peers_asym"] + s["sources"]["down"]["peers_asym"] for s in stab]
    sgn_full = np.sign(out["M3"]["sources"]["up"]["peers_asym"] + out["M3"]["sources"]["down"]["peers_asym"])
    out["peer_asym_same_sign_fits"] = int(sum(np.sign(x) == sgn_full for x in asym))
    log.info("M3 sources %s", json.dumps(out["M3"]["sources"])[:900])
    log.info("stability peer asym %s; M3>M2 OOS months %d", asym, out["M3_beats_M2_months"])
    figs_c1(d, out, ev, pre, fits)
    return out


def _sint(d, a, b, stocks, q):
    S, SV = d["S"], d["SV"]
    win = (d["tend"] > a) & (d["tend"] <= b)
    scored = np.array([SV[win & (d["kof"] == k)][:, stocks].sum() for k in range(d["K"])], float)
    return float((scored * d["slot_len"] * q).sum())


def figs_c1(d, out, ev, pre, fits):
    src = out["M3"]["sources"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    parts = [("background", GRID), ("own_same", RED), ("own_opp", "#f4a6a8"), ("peers_same", BLUE), ("peers_opp", "#a9c8f0"),
             ("market_same", ORANGE), ("market_opp", "#f8c9a8")]
    for r, nm in enumerate(("up", "down")):
        left = 0
        for p, c in parts:
            v = src[nm][p]
            ax.barh(r, v, left=left, color=c, edgecolor="white", label=p.replace("_", ", ") if r == 0 else None)
            if v > 3:
                ax.text(left + v / 2, r, f"{v:.0f}", ha="center", va="center", fontsize=8)
            left += v
    ax.set_yticks([0, 1], ["100 up-shocks", "100 down-shocks"])
    ax.set_xlabel("how many are attributed to each source (M3, development block)")
    ax.set_title("C1: where shocks come from (same = triggered by shocks of the same direction)")
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.22))
    save(fig, FIG, "C1_sources")
    al = np.array(out["M3"]["alpha"])
    tt = np.logspace(-2, 1.3, 200)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, a, nm in zip(axes, (0, 1), ("up", "down")):
        for j, lab, c, ls in ((0, "own up", RED, "-"), (1, "own down", RED, "--"), (2, "peer up (per peer shock x10)", BLUE, "-"),
                              (3, "peer down (x10)", BLUE, "--"), (4, "market up (per unit share)", ORANGE, "-"), (5, "market down", ORANGE, "--")):
            k = (al[a, j][None, :] * BETAS[None, :] * np.exp(-np.outer(tt, BETAS))).sum(axis=1)
            ax.plot(tt, np.maximum(k, 1e-6), color=c, ls=ls, label=lab, lw=1.4)
        for h in HALF:
            ax.axvline(h, color=GRID, lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("time after one source event (trading days)")
        ax.set_title(f"extra {nm}-shock rate", fontsize=10)
    axes[0].set_ylabel("extra shocks per day per unit mark")
    axes[0].legend(fontsize=7)
    save(fig, FIG, "C1_kernels")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ms = list(out["oos"])
    for k, (nm, c) in enumerate((("M1", ORANGE), ("M2", BLUE), ("M3", RED), ("M3m", VIOLET))):
        ax.plot(ms, [out["oos"][m][nm]["gain_per_shock"] for m in ms], "o-", color=c, label=nm)
    ax.axhline(0, color=INK2, lw=.8)
    ax.set_ylabel("out-of-sample log-lik gain per shock over M0")
    ax.set_title("C1 ladder: M1 own, M2 + market, M3 + peers, M3m + shock size")
    ax.legend(fontsize=8)
    save(fig, FIG, "C1_ladder")
    # example: the largest |z| shock of a top-20 name, its peers' shocks over 5 days, and one peer's intensity
    Z, S = d["Z"], d["S"]
    top = np.flatnonzero(d["rank"] <= 20)
    sub = np.abs(np.nan_to_num(Z[:, top])) * (S[:, top] != 0)
    sub[d["tend"] > d["D"] - 5] = 0
    g0, jj = np.unravel_index(np.argmax(sub), sub.shape)
    i0 = top[jj]
    P = d["peers"][d["month_of_day"][d["dof"][g0]], i0]
    mu, al, W = fits["M3"]
    t0 = d["tend"][g0]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True)
    G = len(d["tend"])
    span = np.arange(g0 - 8, min(G, g0 + 41))
    for r, j in enumerate(P):
        s = S[span, j]
        m = s != 0
        a1.scatter(d["tend"][span][m] - t0, np.full(m.sum(), r), c=[RED if x > 0 else BLUE for x in s[m]], s=30)
    a1.scatter([0], [-1.5], marker="*", s=200, c=RED if S[g0, i0] > 0 else BLUE)
    a1.set_yticks(list(range(10)) + [-1.5], [str(d["names"][j]) for j in P] + [f"{d['names'][i0]} (z {Z[g0, i0]:.1f})"], fontsize=7)
    a1.set_title(f"C1 example: {d['names'][i0]} shock on {d['days'][d['dof'][g0]]} (slot {d['kof'][g0]}); its peers' shocks (red up, blue down)")
    jp = P[0]
    t, c, w = ev[jp]
    qt = np.linspace(d["tend"][span[0]], d["tend"][span[-1]], 600)
    Sq = core.states_at(t, c, w, BETAS, NT, qt)
    lam = core.intensity(mu, al, BETAS, Sq)
    q = np.array(out["M3"]["q"])
    frac = qt - np.floor(qt)
    kq = np.minimum(np.searchsorted(np.round(d["slot_end"], 9), np.round(frac, 9)), 7)
    a2.plot(qt - t0, lam[:, 0] - mu[0] + mu[0] * q[kq], color=RED, lw=1.2, label="up-shock intensity")
    a2.plot(qt - t0, lam[:, 1] - mu[1] + mu[1] * q[kq], color=BLUE, lw=1.2, label="down-shock intensity")
    a2.axvline(0, color=INK2, ls="--", lw=.8)
    a2.set_ylabel(f"{d['names'][jp]}: shocks per day")
    a2.set_xlabel("trading days after the shock")
    a2.legend(fontsize=8)
    save(fig, FIG, "C1_example")
    out["example"] = {"name": str(d["names"][i0]), "day": str(d["days"][d["dof"][g0]]), "slot": int(d["kof"][g0]), "z": float(Z[g0, i0]),
                      "peers": [str(d["names"][j]) for j in P], "intensity_peer": str(d["names"][jp])}


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main():
    global log
    log = setup_logging(RES / "c01.log", "r4c")
    d = load()
    summ = {}
    summ["C0"] = c0(d)
    summ["C1"] = c1(d, summ["C0"])
    p = summ["C0"]["path"]
    ga = any(abs(p[k][8][2]) >= 2 for k in ("all", "|z|>=5"))
    gb = summ["C1"]["M3_beats_M2_months"] >= 4 and summ["C1"]["peer_asym_same_sign_fits"] >= 5
    summ["gate_C2"] = {"a_C0_h8_t": {k: p[k][8][2] for k in ("all", "|z|>=5")}, "a": ga,
                       "b_M3_beats_M2_months": summ["C1"]["M3_beats_M2_months"],
                       "b_peer_asym_same_sign_fits": summ["C1"]["peer_asym_same_sign_fits"], "b": gb, "run_C2": ga or gb}
    log.info("gate %s", summ["gate_C2"])
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "summary.json").write_text(json.dumps(clean(summ), indent=1))


if __name__ == "__main__":
    main()
