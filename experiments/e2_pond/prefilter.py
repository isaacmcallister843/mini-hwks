"""E2 step 1c (analysis): keep candidates whose median one-minute Nasdaq spread between
10:00 and 15:30 on 2025-03-11 is at least 3 ticks. Writes results/prefilter.csv."""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.style import setup_logging  # noqa: E402

RES = HERE / "results"
log = setup_logging(RES / "prefilter.log", "e2p")
c = pd.read_csv(RES / "candidates.csv").set_index("symbol")
b = pd.read_csv("data/e2/prefilter_bbo1m.csv.zst")
ts = pd.to_datetime(b.ts_recv, utc=True).dt.tz_convert("America/New_York")
hm = ts.dt.hour * 100 + ts.dt.minute
b = b[(hm >= 1000) & (hm < 1530)]
b["spread_ticks"] = (b.ask_px_00 - b.bid_px_00) / 0.01
b = b[b.spread_ticks > 0]
c["med_spread_ticks"] = b.groupby("symbol").spread_ticks.median()
c["pass_prefilter"] = c.med_spread_ticks >= 3 - 1e-6
c.to_csv(RES / "prefilter.csv")
log.info("pass: %d of %d", c.pass_prefilter.sum(), len(c))
log.info("\n%s", pd.crosstab(c[c.pass_prefilter].category, c[c.pass_prefilter].dv_bucket, margins=True))
