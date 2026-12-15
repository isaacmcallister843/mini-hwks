"""Task 0 (round 6) Databento purchases (run with .venv-x64). Quote first through dbget; caps from the spec.

    .venv-x64\\Scripts\\python experiments/r6_task0/fetch_db.py quote
    .venv-x64\\Scripts\\python experiments/r6_task0/fetch_db.py buy
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import dbget  # noqa: E402

D = Path("data/r6/db")
D.mkdir(parents=True, exist_ok=True)
EXP = "r6_task0"
SYMS = ["SHY", "IEI", "VGIT", "VGLT", "BND", "VCIT", "VCLT", "MBB", "EMB", "BNDX"]
REQS = [
    (D / "xnas_statistics_bondetfs_2018-05-01_2026-11-28.dbn.zst", 0.15,
     dict(dataset="XNAS.ITCH", schema="statistics", symbols=SYMS, start="2018-05-01", end="2026-11-28")),
    (D / "eqsum_ohlcv1d_bondetfs_2024-07-02_2026-11-28.dbn.zst", 0.05,
     dict(dataset="EQUS.SUMMARY", schema="ohlcv-1d", symbols=SYMS, start="2024-07-02", end="2026-11-28")),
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
