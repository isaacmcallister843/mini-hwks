"""E2 validity check (beyond the spec, inside the E2 cap): top of book on every other US
venue for the 8 pre-registered names over W2, to rebuild a national best bid and offer.

    .venv-x64\\Scripts\\python experiments/e2_pond/get_nbbo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import dbget  # noqa: E402

PRE = ["DJCO", "QVCGP", "DHIL", "OBT", "BFC", "PLPC", "UTF", "BHFAL"]
VENUES = ["XNYS.PILLAR", "ARCX.PILLAR", "BATS.PITCH", "BATY.PITCH", "EDGA.PITCH", "EDGX.PITCH", "IEXG.TOPS",
          "MEMX.MEMOIR", "XBOS.ITCH", "XPSX.ITCH", "XCHI.PILLAR", "XASE.PILLAR", "EPRL.DOM", "XCIS.TRADESBBO"]
for v in VENUES:
    p = Path(f"data/e2/nbbo/{v}.mbp1.dbn.zst")
    dbget.get(p, cap=0.01, experiment="E2-nbbo", dataset=v, schema="mbp-1", symbols=PRE,
              start="2025-03-17", end="2025-03-29")
print("E2 spend", dbget.spent("E2"))
