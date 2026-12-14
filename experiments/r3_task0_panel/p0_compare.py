"""P0: compare S1 (EQUS.SUMMARY ohlcv-1d) and S2 (XNAS.ITCH ohlcv-1s) with R2-C's identified cross prints.

    .venv-x64\\Scripts\\python experiments/common/dbn_to_csv.py "data/r3/panel/p0/**/*.dbn.zst"   (and p0/*.dbn.zst)
    .venv-arm\\Scripts\\python experiments/r3_task0_panel/p0_compare.py

Price checks only (R2-C's files lie in the round 3 test period): no returns are computed here.
S3 = R2-C's own rule on its trades files, i.e. the reference itself (agreement 100% by construction;
its missing share is the share of name-days where R2-C found no cross print).
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
D = Path("data/r3/panel/p0")
R2C = HERE.parent / "r2c_close_auction" / "results"
NY = "America/New_York"


def ref():
    x = pd.concat([pd.read_csv(R2C / f"{w}_namedays.csv", usecols=["date", "next", "symbol", "P", "O"]) for w in ("dev", "test")])
    close = x[["date", "symbol", "P"]].rename(columns={"P": "ref"})
    opn = x[["next", "symbol", "O"]].rename(columns={"next": "date", "O": "ref"})
    return {"close": close, "open": opn}


def s1():
    f = sorted(glob.glob(str(D / "s1_*.csv.zst")))
    o = pd.concat([pd.read_csv(p) for p in f])
    o["date"] = pd.to_datetime(o.ts_event, utc=True).dt.strftime("%Y-%m-%d")
    o = o.drop_duplicates(["symbol", "date"])
    return {"open": o[["date", "symbol", "open"]].rename(columns={"open": "px"}),
            "close": o[["date", "symbol", "close"]].rename(columns={"close": "px"})}


def s2():
    out = {}
    for tag in ("open", "close"):
        rows = []
        for p in sorted(glob.glob(str(D / f"s2_{tag}" / "*.csv.zst"))):
            b = pd.read_csv(p)
            if not len(b):
                continue
            b["date"] = Path(p).name[:10]
            i = b.groupby("symbol").volume.idxmax()
            k = b.loc[i]
            flat = (k.open == k.high) & (k.low == k.close) & (k.open == k.close)
            rows.append(pd.DataFrame({"date": k.date, "symbol": k.symbol, "px": np.where(flat, k.close, np.nan),
                                      "amb": ~flat.values}))
        out[tag] = pd.concat(rows)
    return out


def s4():
    f = sorted(glob.glob(str(D / "s4_*.csv.zst")))
    o = pd.concat([pd.read_csv(p) for p in f])
    o["date"] = pd.to_datetime(o.ts_event, utc=True).dt.tz_convert(NY).dt.strftime("%Y-%m-%d")
    out = {}
    for tag, st in (("open", 1), ("close", 11)):
        x = o[o.stat_type == st].sort_values("ts_recv").drop_duplicates(["date", "symbol"], keep="last")
        out[tag] = x[["date", "symbol", "price"]].rename(columns={"price": "px"})
    return out


def compare(r, s, tag):
    m = r.merge(s, on=["date", "symbol"], how="left")
    m = m[m.ref.notna()]
    n = len(m)
    amb = m["amb"].fillna(False).astype(bool) if "amb" in m else pd.Series(False, index=m.index)
    miss = m.px.isna() & ~amb
    ok = (m.px - m.ref).abs() <= 0.005 + 1e-9
    bp = ((m.px / m.ref - 1) * 1e4).dropna()
    return {"n": n, "agree": float(ok.mean()), "agree_of_present": float(ok[m.px.notna()].mean()),
            "missing": float(miss.mean()), "ambiguous": float(amb.mean()),
            "mismatch_bp": {q: float(bp.abs().quantile(q)) for q in (0.5, 0.9, 0.99, 1.0)},
            "n_mismatch": int((~ok & m.px.notna()).sum()),
            "examples": m[~ok & m.px.notna()].head(8).to_dict("records")}


def main():
    r = ref()
    res = {"S1": {}, "S2": {}, "S3": {}, "S4": {}}
    a, b, c = s1(), s2(), s4()
    for tag in ("open", "close"):
        res["S1"][tag] = compare(r[tag], a[tag], tag)
        res["S2"][tag] = compare(r[tag], b[tag], tag)
        res["S4"][tag] = compare(r[tag], c[tag], tag)
        res["S3"][tag] = {"n": len(r[tag]), "agree": 1.0, "missing": float(r[tag].ref.isna().mean())}
    (RES / "p0_compare.json").write_text(json.dumps(res, indent=1, default=str))
    for s in res:
        for tag in res[s]:
            v = res[s][tag]
            print(s, tag, {k: v[k] for k in v if k != "examples"})


if __name__ == "__main__":
    main()
