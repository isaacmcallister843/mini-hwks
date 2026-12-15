"""Task 0 Databento purchases (run with .venv-x64). Quote first through dbget; caps from the spec.

    .venv-x64\\Scripts\\python experiments/r5_task0_daily/fetch.py quote
    .venv-x64\\Scripts\\python experiments/r5_task0_daily/fetch.py buy
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import dbget  # noqa: E402

D = Path("data/r5/db")
EXP = "r5_task0"
REQS = [
    (D / "xnas_ohlcv1d_2018-05-01_2026-11-28.dbn.zst", 0.15,
     dict(dataset="XNAS.ITCH", schema="ohlcv-1d", symbols=["SPY", "QQQ", "IWM", "IEF", "TLT", "SGOV", "BIL"],
          start="2018-05-01", end="2026-11-28")),
    (D / "eqsum_ohlcv1d_2024-07-02_2026-11-28.dbn.zst", 0.05,
     dict(dataset="EQUS.SUMMARY", schema="ohlcv-1d", symbols=["QQQ", "IWM", "IEF", "TLT", "SGOV", "BIL"],
          start="2024-07-02", end="2026-11-28")),
    (D / "QQQ_ohlcv1m_2019-01-02_2026-11-28.dbn.zst", 1.10,
     dict(dataset="XNAS.ITCH", schema="ohlcv-1m", symbols=["QQQ"], start="2019-01-02", end="2026-11-28")),
    (D / "IEF_ohlcv1m_2023-03-01_2026-11-28.dbn.zst", 0.50,
     dict(dataset="XNAS.ITCH", schema="ohlcv-1m", symbols=["IEF"], start="2023-03-01", end="2026-11-28")),
]

if __name__ == "__main__":
    dry = sys.argv[1] != "buy"
    tot = 0.0
    for path, cap, req in REQS:
        try:
            tot += dbget.get(path, cap, EXP, dry_run=dry, **req)
        except SystemExit as e:
            print(e)
    print(f"total ${tot:.4f}")

# Added after check T2: the XNAS.ITCH daily close is the last print of the UTC day (after-hours included), 9-13 bp
# from the official close. For the Nasdaq-listed ETFs the official close is Nasdaq's closing cross, published in
# XNAS.ITCH `statistics` (stat_type 11), as round 3 found.
REQS2 = [
    (D / "xnas_statistics_QQQ_IEF_TLT_2018-05-01_2026-11-28.dbn.zst", 0.30,
     dict(dataset="XNAS.ITCH", schema="statistics", symbols=["QQQ", "IEF", "TLT"], start="2018-05-01",
          end="2026-11-28")),
]
if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "stats":
    for path, cap, req in REQS2:
        print(dbget.get(path, cap, EXP, dry_run=sys.argv[1] != "buy", **req))
