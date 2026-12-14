"""E1 stage 1 optional extras (spec: $0.07 + $0.17, inside the $1.30 E1 cap).

* other venues' mbp-1 for the 8 names, 2025-03-03..07 (03-10..21 already on disk);
* IWM bbo-1s from XNAS.ITCH, 2025-03-03..21 (index features).

    .venv-x64\\Scripts\\python experiments/e1_quote_depth/get_extras.py [--dry-run]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import dbget  # noqa: E402

DRY = "--dry-run" in sys.argv
SYMS = ["ATAT", "VITL", "ZLAB", "DRS", "WSBC", "SRRK", "CRNX", "FORM"]
for v in ["ARCX.PILLAR", "BATS.PITCH", "XNYS.PILLAR"]:
    p = Path(f"data/raw/{v}/mbp1_early.dbn.zst")
    dbget.get(p, cap=0.04, experiment="E1", dry_run=DRY, dataset=v, symbols=SYMS, schema="mbp-1",
              start="2025-03-03", end="2025-03-08")
    if not DRY:
        import databento as db
        df = db.DBNStore.from_file(p).to_df(pretty_ts=False).reset_index()
        df[["ts_recv", "symbol", "bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00"]].to_csv(
            f"data/raw/{v}/mbp1_top_early.csv.zst", index=False, compression="zstd")
p = Path("data/raw/XNAS.ITCH/IWM.bbo1s.dbn.zst")
dbget.get(p, cap=0.20, experiment="E1", dry_run=DRY, dataset="XNAS.ITCH", symbols=["IWM"],
          schema="bbo-1s", start="2025-03-03", end="2025-03-22")
if not DRY:
    import databento as db
    df = db.DBNStore.from_file(p).to_df(pretty_ts=False).reset_index()
    df[["ts_recv", "bid_px_00", "ask_px_00"]].to_csv("data/raw/XNAS.ITCH/IWM_bbo1s.csv.zst",
                                                       index=False, compression="zstd")
print("E1 spend so far", dbget.spent("E1"))
