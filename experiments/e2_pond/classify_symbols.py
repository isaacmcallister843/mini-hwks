"""E2 steps 1a-1b: candidate list and instrument categories ($0).

    .venv-arm\\Scripts\\python experiments/e2_pond/classify_symbols.py

Candidates (from Nasdaq daily bars 2025-03-03..07 already on disk): median price
$5-500, median Nasdaq dollar volume >= $0.2M, traded all 5 days. Categories from
the Nasdaq Trader symbol directory (nasdaqlisted.txt / otherlisted.txt, fetched
2026-12-13, so names delisted since March 2025 come out as 'unknown'):
common, etf, cef (closed-end fund), pref_note (preferred share or exchange-traded
note/debenture), adr, other. Warrants, rights, units and test issues are dropped.
Writes results/candidates.csv.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.style import setup_logging  # noqa: E402

RES = HERE / "results"
BUCKETS = [(0.2e6, 1e6, "$0.2-1M"), (1e6, 3e6, "$1-3M"), (3e6, 15e6, "$3-15M"), (15e6, np.inf, ">$15M")]


def directory():
    nq = pd.read_csv("data/e2/nasdaqlisted.txt", sep="|", dtype=str)
    nq = nq[~nq.Symbol.str.startswith("File Creation", na=True)]
    a = pd.DataFrame({"symbol": nq.Symbol, "name": nq["Security Name"], "etf": nq.ETF == "Y",
                      "test": nq["Test Issue"] == "Y", "listing": "Nasdaq"})
    ot = pd.read_csv("data/e2/otherlisted.txt", sep="|", dtype=str)
    ot = ot[~ot["ACT Symbol"].str.startswith("File Creation", na=True)]
    b = pd.DataFrame({"symbol": ot["NASDAQ Symbol"], "name": ot["Security Name"], "etf": ot.ETF == "Y",
                      "test": ot["Test Issue"] == "Y", "listing": ot.Exchange})
    return pd.concat([a, b], ignore_index=True).drop_duplicates("symbol")


def category(name: str, etf: bool) -> str:
    n = (name or "").lower()
    if re.search(r"\bwarrants?\b|\brights?\b|\bunits?\b", n):
        return "drop"
    if etf:
        return "etf"
    if re.search(r"preferred|depositary shares? .*series|\bnotes? due\b|senior notes|debentures|% notes|"
                 r"subordinated notes|baby bond", n):
        return "pref_note"
    if "american depositary" in n or re.search(r"\badss?\b", n):
        return "adr"
    if re.search(r"\bfund\b|closed[- ]end|municipal|income trust|opportunit(y|ies) trust", n) and \
            "common stock" not in n.replace("fund, inc. common stock", ""):
        return "cef"
    if re.search(r"\bfund\b", n):
        return "cef"
    if re.search(r"common stock|ordinary shares|class [a-z] |common shares|shares of beneficial interest", n):
        return "common"
    return "other"


def main():
    log = setup_logging(RES / "classify.log", "e2c")
    d = pd.read_csv("data/screen/xnas_ohlcv1d.csv").dropna(subset=["symbol"])
    d["dv"] = d.close * d.volume
    agg = d.groupby("symbol").agg(px=("close", "median"), dv=("dv", "median"), days=("close", "size"),
                                  vol=("volume", "median"))
    cand = agg[(agg.px >= 5) & (agg.px <= 500) & (agg.dv >= 0.2e6) & (agg.days == 5)].copy()
    dr = directory().set_index("symbol")
    cand = cand.join(dr, how="left")
    cand["category"] = [category(n, e) if isinstance(n, str) else "unknown"
                        for n, e in zip(cand.name, cand.etf.fillna(False))]
    # names with no fund, preferred, note or ADR wording are operating companies
    cand.loc[cand.category == "other", "category"] = "common"
    cand = cand[(cand.category != "drop") & ~cand.test.fillna(False).astype(bool)]
    cand["dv_bucket"] = pd.cut(cand.dv, [b[0] for b in BUCKETS] + [np.inf], labels=[b[2] for b in BUCKETS],
                               right=False)
    cand.to_csv(RES / "candidates.csv")
    log.info("candidates: %d", len(cand))
    log.info("\n%s", pd.crosstab(cand.category, cand.dv_bucket, margins=True).to_string())


if __name__ == "__main__":
    main()
