"""Task 0 step 6: the E3-B fits that stopped at the 3,000-iteration EM cap, refitted by L-BFGS.

    .venv-arm\\Scripts\\python experiments/r2_task0_engine/e3_capped.py --workers 3

Reads experiments/e3_intraday_momentum/results/stage_b_features.csv (EM parameters per day),
recomputes the EM log-likelihood from those parameters, refits every day with the new default
solver, and writes results/e3_capped.csv plus a summary in results/e3_capped.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "e3_intraday_momentum"))
from common.style import setup_logging  # noqa: E402

RES = HERE / "results"
BETAS = (10.0, 1.0, 0.1, 0.01)


def one(row):
    from stage_b import day_events
    from minihawks.hawkes import MultiScaleHawkes, core
    t, c, _ = day_events(row["date"])
    p = json.loads(row["params"])
    mu, al = np.array(p["mu"]), np.array(p["alpha"])
    w = np.ones(len(t))
    ll_em = core.log_likelihood(mu, al, np.array(BETAS), t, c, w, 1800.0)
    em = MultiScaleHawkes.from_params(mu, al, BETAS)
    t0 = time.perf_counter()
    m = MultiScaleHawkes(2, betas=BETAS).fit(t, c, T=1800.0)
    return dict(date=row["date"], em_iter=int(row["em_iter"]), ll_em=ll_em, ll_lbfgs=m.loglik_,
                n_em=em.branching_ratio(), n_lbfgs=m.branching_ratio(), nfev=m.n_iter_,
                seconds=time.perf_counter() - t0, events=len(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    log = setup_logging(RES / "e3_capped.log", "e3cap")
    f = pd.read_csv(HERE.parent / "e3_intraday_momentum/results/stage_b_features.csv")
    rows = f[["date", "em_iter", "params"]].to_dict("records")
    log.info("%d E3 days, %d stopped at the EM cap", len(rows), int((f.em_iter >= 3000).sum()))
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        out = list(ex.map(one, rows, chunksize=20))
    d = pd.DataFrame(out)
    d.to_csv(RES / "e3_capped.csv", index=False)
    d["dll"] = d.ll_lbfgs - d.ll_em
    d["dn"] = d.n_lbfgs - d.n_em
    cap = d[d.em_iter >= 3000]
    summ = {"days": len(d), "capped": len(cap), "wall_seconds_all_days_lbfgs": time.time() - t0,
            "fit_seconds_total_lbfgs": float(d.seconds.sum()),
            "capped_dll_median": float(cap.dll.median()), "capped_dll_max": float(cap.dll.max()),
            "capped_dn_mean": float(cap.dn.mean()), "capped_dn_median": float(cap.dn.median()),
            "capped_abs_dn_p90": float(cap.dn.abs().quantile(0.9)), "capped_abs_dn_max": float(cap.dn.abs().max()),
            "capped_share_abs_dn_over_0.02": float((cap.dn.abs() > 0.02).mean()),
            "uncapped_abs_dn_median": float(d[d.em_iter < 3000].dn.abs().median()),
            "lbfgs_below_em_count": int((d.dll < -1e-8 * d.ll_em.abs()).sum()),
            "corr_n_em_lbfgs": float(np.corrcoef(d.n_em, d.n_lbfgs)[0, 1])}
    (RES / "e3_capped.json").write_text(json.dumps(summ, indent=1))
    log.info("%s", summ)


if __name__ == "__main__":
    main()
