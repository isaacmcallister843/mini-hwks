r"""Disk cache for Hawkes excitation sums and fits, and a parallel day-by-day fitter.

The excitation sums depend only on the events and the decays, and a fit with
fixed settings depends only on the events, so both are stored under a SHA-1 key
of the raw bytes of ``(t, c, w)``, the betas, ``n_types`` (and ``T``), plus for
fits the solver settings and the baseline option.

Files go to ``data/cache/hawkes/`` at the repository root (override with the
environment variable ``MINIHAWKS_CACHE``): ``exc_<key>.npz`` for sums,
``fit_<key>.pkl`` for fits (a pickle, because a fitted seasonal baseline is an
object, not an array).

Warm starts are deliberately *not* part of a fit's key: with the decays fixed
the likelihood is concave, so the optimum does not depend on the start (up to
the solver tolerance).

Fits are also kept in an in-process dictionary, so a repeated call in the same
process does not even open the file (on Windows a file open costs several ms).

``STATS`` counts how often each cached quantity was actually computed (tests
use it to check that a second call does not recompute).
"""
from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path

import numpy as np

from . import _core

__all__ = ["CACHE_DIR", "STATS", "key_of", "cached_excitation", "cached_fit", "fit_many"]

CACHE_DIR = Path(os.environ.get("MINIHAWKS_CACHE",
                                Path(__file__).resolve().parents[3] / "data" / "cache" / "hawkes"))
STATS = {"excitation_computed": 0, "excitation_hits": 0, "fit_computed": 0, "fit_hits": 0}
_MEMO: dict = {}          # in-process layer over the disk cache for fits (path -> attributes)
_MEMO_MAX = 4096


def _bytes(a, dtype):
    return np.ascontiguousarray(np.asarray(a, dtype=dtype)).tobytes()


def key_of(t, c, w, betas, n_types, *extra) -> str:
    """SHA-1 of the event arrays, decays, number of types and any extra settings."""
    h = hashlib.sha1()
    t = np.asarray(t, float)
    h.update(_bytes(t, np.float64))
    h.update(_bytes(c, np.int64))
    h.update(_bytes(np.ones_like(t) if w is None else w, np.float64))
    h.update(_bytes(betas, np.float64))
    h.update(str(int(n_types)).encode())
    for e in extra:
        h.update(b"|" + repr(e).encode())
    return h.hexdigest()


def _atomic_write(path: Path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    write(tmp)
    os.replace(tmp, path)


def cached_excitation(t, c, w, betas, n_types, T=None):
    """``(R, tail)``: excitation sums before each event (N, D, K) and compensator
    tails on [0, T] (D, K; T defaults to the last event time). Read from the
    disk cache when present."""
    t, c, w = _core.validate_events(t, c, w, n_types)
    T = float(t[-1]) if T is None else float(T)
    path = CACHE_DIR / f"exc_{key_of(t, c, w, betas, n_types, T)}.npz"
    if path.exists():
        try:
            with np.load(path) as z:
                STATS["excitation_hits"] += 1
                return z["R"], z["tail"]
        except Exception:
            pass
    R = _core.excitation_sums(t, c, w, betas, n_types)
    tail = _core.compensator_tail(t, c, w, np.asarray(betas, float), n_types, T)
    STATS["excitation_computed"] += 1
    def _w(p):
        with open(p, "wb") as fh:
            np.savez(fh, R=R, tail=tail)
    _atomic_write(path, _w)
    return R, tail


def _fit_key(model, t, c, w, T, day_starts):
    bl = model.baseline
    bl_desc = None if bl is None else (type(bl).__name__, sorted(bl.get_params().items()) if hasattr(bl, "get_params") else repr(bl))
    ds = None if day_starts is None else np.asarray(day_starts, float).tolist()
    return key_of(t, c, w, model.betas, model.n_types, float(T), model.solver, model.max_iter,
                  model.tol, bl_desc, ds)


def cached_fit(model, t, c, T=None, marks=None, day_starts=None, init=None):
    """Fit ``model`` (a :class:`MultiScaleHawkes`) through the disk cache.

    On a hit the fitted attributes are restored without computing anything.
    On a miss the excitation sums come from :func:`cached_excitation` and the
    fit is stored. Returns ``{"mu", "alpha", "loglik", "n_iter", "cached"}``
    and leaves ``model`` fitted."""
    t, c, w = _core.validate_events(t, c, marks, model.n_types)
    T = float(t[-1]) if T is None else float(T)
    path = CACHE_DIR / f"fit_{_fit_key(model, t, c, None if marks is None else w, T, day_starts)}.pkl"
    attrs = _MEMO.get(str(path))
    if attrs is None and path.exists():
        try:
            attrs = pickle.loads(path.read_bytes())
        except Exception:
            attrs = None
    if attrs is not None:
        try:
            for k, v in attrs.items():
                setattr(model, k, v.copy() if isinstance(v, np.ndarray) else v)
            model._M_cache = {}
            STATS["fit_hits"] += 1
            if len(_MEMO) < _MEMO_MAX:
                _MEMO[str(path)] = attrs
            return {"mu": model.mu_, "alpha": model.alpha_, "loglik": model.loglik_,
                    "n_iter": model.n_iter_, "cached": True}
        except Exception:
            pass
    R, tail = cached_excitation(t, c, w, model.betas, model.n_types, T)
    model.fit(t, c, T=T, marks=marks, day_starts=day_starts, init=init, R=R, tail=tail)
    STATS["fit_computed"] += 1
    keep = ("mu_", "alpha_", "loglik_", "n_iter_", "mean_mark_", "mark_rates_", "baseline_", "warm_used_")
    attrs = {k: getattr(model, k) for k in keep if hasattr(model, k)}
    _atomic_write(path, lambda p: p.write_bytes(pickle.dumps(attrs)))
    if len(_MEMO) < _MEMO_MAX:
        _MEMO[str(path)] = attrs
    return {"mu": model.mu_, "alpha": model.alpha_, "loglik": model.loglik_, "n_iter": model.n_iter_,
            "cached": False}


def _pin_threads():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    try:  # optional
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass


def _fit_chunk(params, chunk, warm):
    from .model import MultiScaleHawkes
    _pin_threads()
    out, prev = [], None
    for day in chunk:
        t, c = day["t"], day["c"]
        m = MultiScaleHawkes(**params)
        r = cached_fit(m, t, c, T=day.get("T"), marks=day.get("marks"),
                       day_starts=day.get("day_starts"), init=prev if warm else None)
        prev = (r["mu"], r["alpha"])
        out.append({"mu": np.asarray(r["mu"]), "alpha": np.asarray(r["alpha"]),
                    "loglik": float(r["loglik"]), "n_iter": int(r["n_iter"]), "cached": r["cached"],
                    "branching_ratio": float(m.branching_ratio()), "mean_mark": float(m.mean_mark_)})
    return out


def fit_many(days, n_workers=1, warm=True, chunk_size=None, **model_params):
    """Fit one :class:`MultiScaleHawkes` per day, in order, over a process pool.

    ``days``: a list of dicts with ``t``, ``c`` and optionally ``T``, ``marks``,
    ``day_starts``. ``model_params`` go to ``MultiScaleHawkes`` (``n_types``,
    ``betas``, ``solver``, ...). Days are split into contiguous chunks (default:
    about four per worker); within a chunk each fit warm-starts from the
    previous day's parameters. Workers pin BLAS threads to 1. Every fit goes
    through :func:`cached_fit`. Returns one dict per day, in input order.
    """
    days = list(days)
    if not days:
        return []
    if n_workers <= 1:
        return _fit_chunk(model_params, days, warm)
    if chunk_size is None:
        chunk_size = max(1, int(np.ceil(len(days) / (4 * n_workers))))
    chunks = [days[i:i + chunk_size] for i in range(0, len(days), chunk_size)]
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(_fit_chunk, [model_params] * len(chunks), chunks, [warm] * len(chunks)))
    return [r for chunk in results for r in chunk]
