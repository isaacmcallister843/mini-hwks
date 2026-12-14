"""Task 0: speed-up table and figure from results/bench_before.json, bench_after.json, e3_capped.json.

    .venv-arm\\Scripts\\python experiments/r2_task0_engine/make_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.style import BLUE, GREEN, INK, ORANGE, plt, save  # noqa: E402

RES = HERE / "results"


def main():
    b = json.loads((RES / "bench_before.json").read_text())["workloads"]
    a = json.loads((RES / "bench_after.json").read_text())["workloads"]
    rows = []
    for w in ("W1", "W2", "W3"):
        fb, fa = b[w]["fits"], a[w]["fits"]
        ll_b = sum(x["loglik"] for x in fb)
        ll_a = sum(x["loglik"] for x in fa)
        worst = min((y["loglik"] - x["loglik"]) / abs(x["loglik"]) for x, y in zip(fb, fa))
        dpar = max(max(np.max(np.abs(np.array(x["mu"]) - np.array(y["mu"]))),
                       np.max(np.abs(np.array(x["alpha"]) - np.array(y["alpha"])))) for x, y in zip(fb, fa))
        dn = max(abs(x["n"] - y["n"]) for x, y in zip(fb, fa))
        capped = sum(x["iters"] >= 3000 for x in fb)
        rows.append({"workload": w, "fits": len(fb), "events": sum(x["events"] for x in fb),
                     "before_s": b[w]["seconds"], "after_cold_s": a[w]["seconds"],
                     "after_cache_cold_s": a[w]["cache_cold_seconds"], "after_warm_disk_s": a[w]["cache_warm_seconds"],
                     "after_warm_memory_s": a[w]["cache_warm_memory_seconds"],
                     "before_em_iters": sum(x["iters"] for x in fb), "before_capped_fits": capped,
                     "after_fevals": sum(x["iters"] for x in fa),
                     "loglik_before": ll_b, "loglik_after": ll_a, "worst_rel_ll_change": worst,
                     "max_param_diff": dpar, "max_branching_diff": dn,
                     "speedup_cold": b[w]["seconds"] / a[w]["seconds"],
                     "speedup_warm_disk": b[w]["seconds"] / a[w]["cache_warm_seconds"],
                     "speedup_warm_memory": b[w]["seconds"] / a[w]["cache_warm_memory_seconds"]})
    e3 = json.loads((RES / "e3_capped.json").read_text())
    out = {"workloads": rows, "e3_refit": e3}
    (RES / "summary.json").write_text(json.dumps(out, indent=1))
    (HERE / "summary.json").write_text(json.dumps(out, indent=1))

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(3)
    for k, (key, lab, col) in enumerate((("speedup_cold", "cold (new solver + compiled loops)", BLUE),
                                          ("speedup_warm_disk", "warm, read from disk cache", ORANGE),
                                          ("speedup_warm_memory", "warm, same process", GREEN))):
        v = [r[key] for r in rows]
        ax.bar(x + (k - 1) * 0.27, v, 0.27, color=col, label=lab)
        for i, y in enumerate(v):
            ax.text(x[i] + (k - 1) * 0.27, y, f"{y:.0f}x", ha="center", va="bottom", fontsize=8)
    ax.set_yscale("log")
    ax.axhline(10, color=INK, lw=0.8, ls="--")
    ax.axhline(100, color=INK, lw=0.8, ls=":")
    ax.set_xticks(x, ["W1 E3-like\n50 SPY windows, 2 types", "W2 D1-like\n10 stock-days, 6 types", "W3 synthetic\n47k events, 5 types"])
    ax.set_ylabel("speed-up vs the round 1 engine (log)")
    ax.set_title("Task 0: Hawkes fitting speed-ups (targets: 10x cold, 100x warm)")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, HERE / "figs", "T0_speedup")
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
