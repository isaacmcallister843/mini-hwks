"""Acceptance test of the seasonal baseline on real data (00_shared_components.md A).

Refit the 120 per-day 6-type models with and without the time-of-day profile.
Report days with branching ratio > 1 (first study: 12), mean and day-to-day SD of
the ratio (0.90 and 0.09), and next-day log-likelihood per event with and without
the profile (each day's model scored on the same name's next day; the profile used
for the next day is the one fitted on the previous day).

    .venv-arm\\Scripts\\python experiments/e1_quote_depth/seasonal_acceptance.py --workers 10
"""
from __future__ import annotations

import argparse
import json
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
from e1lib import SYMS, dates, load  # noqa: E402

from minihawks import MultiScaleHawkes  # noqa: E402
from minihawks.hawkes import LogSizeMarks, SeasonalBaseline  # noqa: E402

RES = HERE / "results"
BETAS = (1.0, 0.1, 0.01)


def fit_pair(sym, d, d_next):
    t0 = time.time()
    ev = load(sym, d)["events"]
    t, c, s = ev["t"].to_numpy(float), ev["etype"].to_numpy(), ev["size"].to_numpy()
    mk = LogSizeMarks().fit(s)
    w = mk.transform(s)
    T = 23400.0
    out = {"symbol": sym, "date": d}
    nxt = load(sym, d_next)["events"] if d_next else None
    for name, bl in (("const", None), ("seasonal", SeasonalBaseline())):
        m = MultiScaleHawkes(6, BETAS, baseline=bl).fit(t, c, T=T, marks=w)
        out[f"radius_{name}"] = m.branching_ratio()
        out[f"iter_{name}"] = m.n_iter_
        if nxt is not None:
            tn, cn = nxt["t"].to_numpy(float), nxt["etype"].to_numpy()
            out[f"next_ll_per_event_{name}"] = m.score(tn, cn, T=T, marks=mk.transform(nxt["size"].to_numpy())) / len(tn)
    out["secs"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    log = setup_logging(RES / "seasonal_acceptance.log", "season")
    jobs = []
    for sym in SYMS:
        ds = dates(sym)
        for i, d in enumerate(ds):
            jobs.append((sym, d, ds[i + 1] if i + 1 < len(ds) else None))
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fit_pair, *j) for j in jobs]
        for k, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            rows.append(r)
            log.info("[%d/%d] %s %s: n const %.2f, seasonal %.2f (%.0fs)", k, len(jobs), r["symbol"], r["date"],
                     r["radius_const"], r["radius_seasonal"], r["secs"])
    df = pd.DataFrame(rows).sort_values(["symbol", "date"])
    df.to_csv(RES / "seasonal_acceptance.csv", index=False)
    res = {}
    for name in ("const", "seasonal"):
        r = df[f"radius_{name}"]
        res[name] = {"days_radius_gt_1": int((r > 1).sum()), "mean_radius": float(r.mean()),
                     "sd_radius_within_name": float(df.groupby("symbol")[f"radius_{name}"].std().mean()),
                     "sd_radius_all": float(r.std()),
                     "next_day_ll_per_event": float(df[f"next_ll_per_event_{name}"].mean())}
    d = (df.next_ll_per_event_seasonal - df.next_ll_per_event_const).dropna()
    res["next_day_ll_gain_per_event"] = float(d.mean())
    res["next_day_ll_gain_t"] = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
    res["share_days_seasonal_better"] = float((d > 0).mean())
    res["target_met_days_gt1_le3"] = bool(res["seasonal"]["days_radius_gt_1"] <= 3)
    log.info(json.dumps(res, indent=1))
    (RES / "seasonal_acceptance.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
