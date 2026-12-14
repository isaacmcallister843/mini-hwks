"""E1/E2: rebuild every MBO day with per-print detail (needed by LadderQuoter).

    .venv-arm\\Scripts\\python experiments/e1_quote_depth/prepare_days.py --workers 10

Writes data/e1cache/<SYM>/<date>.pkl = {events, prints, timeline, trade_stats}.
Progress: experiments/e1_quote_depth/results/prepare_days.log
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.style import setup_logging  # noqa: E402

from minihawks import book_timeline, load_mbo_csv, reconstruct_top_of_book  # noqa: E402
from minihawks.events.mbo import build_event_table  # noqa: E402

SYMS = ["ATAT", "VITL", "ZLAB", "DRS", "WSBC", "SRRK", "CRNX", "FORM"]
SRC = Path("data/mbo/XNAS.ITCH")
DST = Path("data/e1cache")
LOG = Path(__file__).resolve().parent / "results" / "prepare_days.log"


def prepare(sym, path):
    out = DST / sym / (path.name.split(".")[0] + ".pkl")
    if out.exists():
        return sym, path.name, "cached", 0.0
    t0 = time.time()
    mbo = load_mbo_csv(path)
    tr = mbo[mbo.action == "T"]
    trade_stats = {"t_volume": int(tr["size"].sum()), "t_volume_side_N": int(tr.loc[tr.side == "N", "size"].sum()),
                   "t_count": int(len(tr)), "t_count_side_N": int((tr.side == "N").sum())}
    book = reconstruct_top_of_book(mbo)
    ev, prints = build_event_table(book, return_prints=True)
    tl = book_timeline(book)
    t0ns = book["ts"].iloc[0]
    ev["t"] = (ev["ts"] - t0ns) / 1e9
    tl["t"] = (tl["ts"] - t0ns) / 1e9
    # N-side trades (against hidden orders): keep them separately for E2's realised spread
    hid = book[(book.action == "T") & (book.side == "N")][["ts", "price", "size"]].copy()
    hid["t"] = (hid["ts"] - t0ns) / 1e9
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps({"events": ev, "prints": prints, "timeline": tl, "hidden_trades": hid,
                                  "trade_stats": trade_stats, "t0_ns": int(t0ns)}))
    return sym, path.name, f"{len(ev)} events", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--symbols", nargs="*", default=SYMS)
    a = ap.parse_args()
    log = setup_logging(LOG, "prep")
    jobs = [(s, p) for s in a.symbols for p in sorted((SRC / s).glob("*.mbo.csv.zst"))]
    log.info("%d symbol-days to prepare", len(jobs))
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(prepare, s, p) for s, p in jobs]
        for k, fu in enumerate(as_completed(futs), 1):
            sym, name, msg, dt = fu.result()
            log.info("[%d/%d] %s %s: %s (%.0fs)", k, len(jobs), sym, name[:10], msg, dt)


if __name__ == "__main__":
    main()
