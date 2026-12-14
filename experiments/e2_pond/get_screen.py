"""E2 step 1d: Nasdaq trades + bbo-1m for names passing the pre-filter, screen week W1 (cap $2.70).

Per day, trades 10:00-15:57 and bbo-1m 10:00-16:00 New York time (only what the screen
statistic uses). If the quote exceeds the cap: first cut W1 to 03-11..13, then sample
names within strata (at least 40 per stratum), in that order (spec).

    .venv-x64\\Scripts\\python experiments/e2_pond/get_screen.py [--dry-run]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import dbget  # noqa: E402

CAP = 2.70
HERE = Path(__file__).resolve().parent
DRY = "--dry-run" in sys.argv
pf = pd.read_csv(HERE / "results" / "prefilter.csv")
pf = pf[pf.pass_prefilter]
W1 = ["2025-03-10", "2025-03-11", "2025-03-12", "2025-03-13", "2025-03-14"]


def reqs(day, syms):
    out = []
    for schema, t0, t1 in (("trades", "10:00", "15:57"), ("bbo-1m", "10:00", "16:00")):
        s = pd.Timestamp(f"{day} {t0}", tz="America/New_York").tz_convert("UTC").isoformat()
        e = pd.Timestamp(f"{day} {t1}", tz="America/New_York").tz_convert("UTC").isoformat()
        for k in range(0, len(syms), 2000):
            out.append((schema, k // 2000, dict(dataset="XNAS.ITCH", schema=schema, symbols=syms[k:k + 2000],
                                                 start=s, end=e)))
    return out


def total(days, syms):
    return sum(dbget.quote(**r) for d in days for _, _, r in reqs(d, syms))


syms = pf.symbol.tolist()
days = W1
cost = total(days, syms)
print(f"5 days x {len(syms)} names: ${cost:.4f}", flush=True)
if cost > CAP:
    days = W1[1:4]
    cost = total(days, syms)
    print(f"3 days (03-11..13): ${cost:.4f}", flush=True)
if cost > CAP:
    # sample within strata: shrink the per-stratum sample size until it fits, never below 40
    rng = np.random.default_rng(0)
    order = {s: rng.permutation(g.symbol.to_numpy()) for s, g in pf.groupby(["category", "dv_bucket"])}
    frac = CAP / cost
    while True:
        syms = sorted(x for g in order.values()
                      for x in g[:min(len(g), max(40, int(np.ceil(len(g) * frac))))])
        cost = total(days, syms)
        print(f"sampled {len(syms)} names (frac {frac:.3f}): ${cost:.4f}", flush=True)
        if cost <= CAP or frac <= 0.0:
            break
        frac = 0.0 if frac < 0.05 else frac * 0.8
if cost > CAP:
    raise SystemExit("ABORT: still over cap")
pd.DataFrame({"symbol": syms}).to_csv(HERE / "results" / "screen_symbols.csv", index=False)
pd.DataFrame({"date": days}).to_csv(HERE / "results" / "screen_days.csv", index=False)
if DRY:
    raise SystemExit(0)
for d in days:
    for schema, k, r in reqs(d, syms):
        p = Path(f"data/e2/screen/{d}.{schema}.{k}.dbn.zst")
        dbget.get(p, cap=CAP - dbget.spent("E2-1d"), experiment="E2-1d", **r)
print("E2 spend", dbget.spent("E2"))
