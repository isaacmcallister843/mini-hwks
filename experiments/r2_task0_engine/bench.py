"""Task 0 benchmark: three fixed Hawkes workloads, timed with whatever engine is installed.

    .venv-arm\\Scripts\\python experiments/r2_task0_engine/bench.py --label before --solver em
    .venv-arm\\Scripts\\python experiments/r2_task0_engine/bench.py --label after --solver lbfgs

W1 "E3-like": 50 SPY days (fixed seed) from data/e3/trades, 2 types, betas (10, 1, 0.1, 0.01), T = 1800 s.
W2 "D1-like": ATAT and VITL x 5 days from data/e1cache, 6 types, log-size marks, betas (1, 0.1, 0.01).
W3 "5-D synthetic": 5 types, 3 scales, about 50,000 events, branching ratio about 0.7, fixed seed.

Event loading is done once and not timed; each repeat times the fits (excitation sums
included). Writes results/bench_<label>.json with per-fit parameters, so before/after
can be compared. Progress: results/bench.log.
"""
from __future__ import annotations

import argparse
import inspect
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.style import setup_logging  # noqa: E402

RES = HERE / "results"
W1_BETAS = (10.0, 1.0, 0.1, 0.01)
W2_BETAS = (1.0, 0.1, 0.01)
W3_BETAS = (2.0, 0.2, 0.02)


def load_w1():
    sys.path.insert(0, str(HERE.parent / "e3_intraday_momentum"))
    dates = sorted(p.name.split(".")[0] for p in Path("data/e3/trades").glob("*.trades.csv.zst"))
    pick = sorted(np.random.default_rng(20261213).choice(dates, 50, replace=False))
    from stage_b import day_events  # noqa: E402
    out = []
    for d in pick:
        t, c, _ = day_events(d)
        out.append(dict(name=f"W1 {d}", t=t, c=c, w=None, betas=W1_BETAS, D=2, T=1800.0))
    return out


def load_w2():
    from minihawks.hawkes import LogSizeMarks
    out = []
    for sym in ("ATAT", "VITL"):
        for p in sorted(Path(f"data/e1cache/{sym}").glob("*.pkl"))[:5]:
            ev = pickle.loads(p.read_bytes())["events"]
            s = ev["size"].to_numpy()
            w = LogSizeMarks().fit(s).transform(s)
            out.append(dict(name=f"W2 {sym} {p.stem}", t=ev["t"].to_numpy(float), c=ev["etype"].to_numpy(),
                            w=w, betas=W2_BETAS, D=6, T=float(ev["t"].max())))
    return out


def w3_params():
    D, K = 5, 3
    rng = np.random.default_rng(7)
    a = rng.uniform(0.0, 1.0, (D, D, K)) * (rng.uniform(size=(D, D, 1)) < 0.6)
    a[np.arange(D), np.arange(D)] += 0.5
    B = a.sum(axis=2)
    a *= 0.7 / np.max(np.abs(np.linalg.eigvals(B)))
    mu = np.full(D, 0.3)
    return mu, a


def load_w3():
    from minihawks.hawkes import core
    mu, a = w3_params()
    # rate (I - n)^-1 mu summed is about 5 events/s: 10,000 s gives about 50,000 events
    t, c, _ = core.simulate(mu, a, W3_BETAS, 10_000.0, rng=11)
    return [dict(name="W3 synthetic", t=t, c=c, w=None, betas=W3_BETAS, D=5, T=10_000.0)]


def fit_one(job, solver):
    from minihawks.hawkes import MultiScaleHawkes
    kw = {}
    if "solver" in inspect.signature(MultiScaleHawkes.__init__).parameters:
        kw["solver"] = solver
    m = MultiScaleHawkes(job["D"], betas=job["betas"], **kw)
    t0 = time.perf_counter()
    m.fit(job["t"], job["c"], T=job["T"], marks=job["w"])
    dt = time.perf_counter() - t0
    return dict(name=job["name"], seconds=dt, iters=int(m.n_iter_), loglik=float(m.loglik_),
                n=float(m.branching_ratio()), mu=m.mu_.tolist(), alpha=m.alpha_.tolist(), events=len(job["t"]))


def run_cached(job, solver):
    """Time a fit through the disk cache (only exists after Task 0)."""
    from minihawks.hawkes import MultiScaleHawkes
    from minihawks.hawkes.cache import cached_fit
    t0 = time.perf_counter()
    r = cached_fit(MultiScaleHawkes(job["D"], betas=job["betas"], solver=solver), job["t"], job["c"],
                   T=job["T"], marks=job["w"])
    return dict(name=job["name"], seconds=time.perf_counter() - t0, iters=int(r["n_iter"]),
                loglik=float(r["loglik"]), mu=np.asarray(r["mu"]).tolist(), alpha=np.asarray(r["alpha"]).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--solver", default="lbfgs")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--workloads", nargs="*", default=["W1", "W2", "W3"])
    ap.add_argument("--cache", action="store_true", help="also time cold+warm through hawkes.cache")
    a = ap.parse_args()
    log = setup_logging(RES / "bench.log", "bench")
    loaders = {"W1": load_w1, "W2": load_w2, "W3": load_w3}
    out = {"label": a.label, "solver": a.solver, "workloads": {}}
    for wname in a.workloads:
        jobs = loaders[wname]()
        log.info("%s %s: %d fits, %d events", a.label, wname, len(jobs), sum(len(j["t"]) for j in jobs))
        best, fits = np.inf, None
        for r in range(a.repeats):
            t0 = time.perf_counter()
            res = [fit_one(j, a.solver) for j in jobs]
            dt = time.perf_counter() - t0
            log.info("%s %s repeat %d: %.2f s, iters total %d", a.label, wname, r, dt, sum(x["iters"] for x in res))
            if dt < best:
                best, fits = dt, res
        rec = {"seconds": best, "fits": fits}
        if a.cache:
            import shutil
            from minihawks.hawkes import cache as hc
            shutil.rmtree(hc.CACHE_DIR, ignore_errors=True)
            t0 = time.perf_counter()
            cold = [run_cached(j, a.solver) for j in jobs]
            rec["cache_cold_seconds"] = time.perf_counter() - t0
            hc._MEMO.clear()                      # warm from disk (as a new process would be)
            t0 = time.perf_counter()
            warm = [run_cached(j, a.solver) for j in jobs]
            rec["cache_warm_seconds"] = time.perf_counter() - t0
            t0 = time.perf_counter()                 # warm in the same process (memory layer)
            [run_cached(j, a.solver) for j in jobs]
            rec["cache_warm_memory_seconds"] = time.perf_counter() - t0
            rec["cache_warm_identical"] = bool(all(np.allclose(x["mu"], y["mu"]) for x, y in zip(cold, warm)))
            log.info("%s %s cache: cold %.2f s, warm (disk) %.3f s, warm (memory) %.4f s", a.label, wname,
                     rec["cache_cold_seconds"], rec["cache_warm_seconds"], rec["cache_warm_memory_seconds"])
        out["workloads"][wname] = rec
        RES.mkdir(parents=True, exist_ok=True)
        (RES / f"bench_{a.label}.json").write_text(json.dumps(out, indent=1))
    log.info("done: %s", {k: round(v["seconds"], 2) for k, v in out["workloads"].items()})


if __name__ == "__main__":
    main()
