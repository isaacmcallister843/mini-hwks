"""E3 stage A data: SPY one-minute bars from Nasdaq, 2019-01-02 to 2026-11-30 (cap $0.94 quoted; cap $0.94).

    .venv-x64\\Scripts\\python experiments/e3_intraday_momentum/get_bars.py [--dry-run]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import dbget  # noqa: E402

dbget.get("data/e3/spy_ohlcv1m.dbn.zst", cap=0.94, experiment="E3", dry_run="--dry-run" in sys.argv,
          dataset="XNAS.ITCH", schema="ohlcv-1m", symbols=["SPY"],
          start="2019-01-02", end="2026-12-01")
