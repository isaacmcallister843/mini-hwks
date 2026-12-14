"""Cost-checked Databento downloads (run with .venv-x64; databento has no ARM wheel).

Every request goes through :func:`get`, which

1. asks ``metadata.get_cost`` (free) for the exact request,
2. refuses if the quote exceeds ``cap`` dollars,
3. downloads to ``path`` (skipped if the file exists), and
4. appends a line to ``data/spend_ledger.csv`` so total spend is auditable.

The API key is read from the process environment or, failing that, from
HKCU\\Environment (where ``setx`` puts it). It is never printed.

Round 4: :func:`get_many` for batches (one paced quote pass, one cap check on the total, then threaded
downloads without re-quoting; files land under a temporary name and are renamed when complete; one locked
ledger writer).
"""
from __future__ import annotations

import csv
import datetime as dt
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LEDGER = Path("data/spend_ledger.csv")
_ledger_lock = threading.Lock()


def api_key() -> str:
    k = os.environ.get("DATABENTO_API_KEY")
    if k:
        return k
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
        return winreg.QueryValueEx(h, "DATABENTO_API_KEY")[0]


_client = None


_client_lock = threading.Lock()


def client():
    global _client
    with _client_lock:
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
    _download(path, req)
    _ledger(experiment, req, cost, path)
    print(f"downloaded {path} (${cost:.4f})", flush=True)
    return cost


def _download(path, req):
    """Write to a temporary name and rename when complete, so a killed run never leaves a file that looks done."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    if tmp.exists():
        tmp.unlink()
    client().timeseries.get_range(path=str(tmp), **req)
    os.replace(tmp, path)


def _ledger(experiment, req, cost, path):
    """One writer at a time (appends from several threads raced before round 4)."""
    with _ledger_lock:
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


class _Pacer:
    """At most ``rate`` calls a second across threads (Databento allows 20 metadata requests a second)."""

    def __init__(self, rate):
        self.dt, self.next, self.lock = 1.0 / rate, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.dt
        if t > now:
            time.sleep(t - now)


def _status(ex):
    return getattr(ex, "http_status", None)


def _retry(fn, what, stats, log, tries=6):
    for attempt in range(tries):
        try:
            return fn()
        except SystemExit:
            raise
        except Exception as ex:  # noqa: BLE001
            st = _status(ex)
            if st is not None and 400 <= st < 500 and st not in (408, 429):
                raise
            key = "429" if st == 429 else ("5xx" if st is not None and st >= 500 else "other")
            with stats["lock"]:
                stats["fail_" + key] += 1
            wait = (5 + 5 * attempt) if st == 429 else 2 ** attempt
            log(f"{what} failed ({type(ex).__name__} {st}: {str(ex)[:120]}), retry {attempt + 1} in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"{what} failed {tries} times")


def get_many(reqs, cap: float, experiment: str, threads: int = 16, qps: float = 15.0, log=None,
             dry_run: bool = False) -> dict:
    """Quote every request once (paced), check the total against ``cap``, then download on ``threads`` workers
    without quoting again. ``reqs``: list of (path, request dict). Files that exist are skipped (complete by
    construction: downloads land under a temporary name). Returns a dict of counts, cost and timings."""
    log = log or (lambda m: print(time.strftime("%H:%M:%S ") + m, flush=True))
    todo = [(Path(p), r) for p, r in reqs if not Path(p).exists()]
    stats = {"lock": threading.Lock(), "fail_429": 0, "fail_5xx": 0, "fail_other": 0}
    out = {"requests": len(reqs), "skipped_existing": len(reqs) - len(todo), "threads": threads}
    pacer = _Pacer(qps)
    t0 = time.perf_counter()

    def q(item):
        p, r = item

        def call():
            pacer.wait()
            return quote(**r)
        return _retry(call, f"quote {p.name}", stats, log)

    with ThreadPoolExecutor(min(threads, 16)) as ex:
        costs = list(ex.map(q, todo))
    total = float(sum(costs))
    out.update(quote_total=total, quote_seconds=time.perf_counter() - t0)
    log(f"{experiment}: {len(todo)} requests to fetch ({out['skipped_existing']} exist), quote ${total:.4f} "
        f"(cap ${cap:.2f}) in {out['quote_seconds']:.1f}s")
    if total > cap:
        raise SystemExit(f"ABORT: total quote ${total:.4f} exceeds cap ${cap:.2f}; nothing downloaded")
    if dry_run:
        return out
    t1 = time.perf_counter()
    done = [0]

    def g(item):
        (p, r), c = item
        _retry(lambda: _download(p, r), f"get {p.name}", stats, log)
        _ledger(experiment, r, c, p)
        with stats["lock"]:
            done[0] += 1
            k = done[0]
        if k % 25 == 0 or k == len(todo):
            log(f"{experiment}: {k}/{len(todo)} downloaded")
        return c

    with ThreadPoolExecutor(threads) as ex:
        spent_now = float(sum(ex.map(g, zip(todo, costs))))
    dl = time.perf_counter() - t1
    out.update(spent=spent_now, download_seconds=dl, total_seconds=time.perf_counter() - t0,
               req_per_s=(len(todo) / dl if dl > 0 else None),
               **{k: v for k, v in stats.items() if k != "lock"})
    log(f"{experiment}: done, ${spent_now:.4f}, {len(todo)} files in {dl:.1f}s "
        f"({out['req_per_s'] or 0:.2f}/s); failures 429={stats['fail_429']} 5xx={stats['fail_5xx']} other={stats['fail_other']}")
    return out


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
