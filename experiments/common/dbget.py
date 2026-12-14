"""Cost-checked Databento downloads (run with .venv-x64; databento has no ARM wheel).

Every request goes through :func:`get`, which

1. asks ``metadata.get_cost`` (free) for the exact request,
2. refuses if the quote exceeds ``cap`` dollars,
3. downloads to ``path`` (skipped if the file exists), and
4. appends a line to ``data/spend_ledger.csv`` so total spend is auditable.

The API key is read from the process environment or, failing that, from
HKCU\\Environment (where ``setx`` puts it). It is never printed.
"""
from __future__ import annotations

import csv
import datetime as dt
import os
import sys
from pathlib import Path

LEDGER = Path("data/spend_ledger.csv")


def api_key() -> str:
    k = os.environ.get("DATABENTO_API_KEY")
    if k:
        return k
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
        return winreg.QueryValueEx(h, "DATABENTO_API_KEY")[0]


_client = None


def client():
    global _client
    if _client is None:
        import databento as db
        _client = db.Historical(api_key())
    return _client


def quote(**req) -> float:
    return float(client().metadata.get_cost(**req))


def get(path, cap: float, experiment: str, dry_run: bool = False, **req) -> float:
    """Download ``req`` to ``path`` if its quoted cost is at most ``cap``. Returns the cost."""
    path = Path(path)
    if path.exists():
        print(f"exists, skipped: {path}", flush=True)
        return 0.0
    cost = quote(**req)
    syms = req.get("symbols")
    syms = syms if isinstance(syms, str) or syms is None or len(syms) <= 8 else f"{len(syms)} symbols"
    print(f"quote ${cost:.4f} (cap ${cap:.2f}) for {req.get('schema')} {syms} "
          f"{req.get('start')}..{req.get('end')}", flush=True)
    if cost > cap:
        raise SystemExit(f"ABORT: quote ${cost:.4f} exceeds cap ${cap:.2f}")
    if dry_run:
        return cost
    path.parent.mkdir(parents=True, exist_ok=True)
    client().timeseries.get_range(path=str(path), **req)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    new = not LEDGER.exists()
    with LEDGER.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["utc", "experiment", "dataset", "schema", "symbols", "start", "end", "cost", "path"])
        syms = req.get("symbols")
        syms = syms if isinstance(syms, str) else " ".join(map(str, syms or []))
        w.writerow([dt.datetime.utcnow().isoformat(timespec="seconds"), experiment, req.get("dataset"),
                    req.get("schema"), syms[:200], req.get("start"), req.get("end"), f"{cost:.4f}", str(path)])
    print(f"downloaded {path} (${cost:.4f})", flush=True)
    return cost


def spent(experiment: str | None = None) -> float:
    """Total spend from the ledger; "E2" also counts sub-steps tagged "E2-...".
    The running E2 screen download (started before this tagging) logs as "E2";
    its lines are re-tagged by hand afterwards if needed."""
    if not LEDGER.exists():
        return 0.0
    with LEDGER.open() as fh:
        return sum(float(r["cost"]) for r in csv.DictReader(fh)
                   if experiment is None or r["experiment"] == experiment
                   or (experiment.startswith("E") and r["experiment"].startswith(experiment + "-")))


if __name__ == "__main__":
    print(f"spent so far: ${spent():.4f}", file=sys.stderr)
