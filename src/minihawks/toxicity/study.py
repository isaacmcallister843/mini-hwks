"""Direction 1 study: walk-forward evaluation of a toxicity scorer.

For each test day d: clone the scorer, fit it on the ``train_days`` days
before d, set the calm/toxic cut at the median score of the training days'
fills, then score d's fills. Nothing from day d is used before scoring it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..base import BaseEstimator, clone

__all__ = ["DayData", "WalkForwardStudy", "summarise_fills"]


@dataclass
class DayData:
    """Everything the study needs about one symbol-day (all on one ``t`` clock, seconds)."""
    events: pd.DataFrame      # from MBOEventEncoder, plus column t
    timeline: pd.DataFrame    # from book_timeline, plus column t
    fills: pd.DataFrame       # from InsideSpreadQuoter + add_markouts


def summarise_fills(fills: pd.DataFrame, groups: dict, horizons=(5, 30, 120)) -> pd.DataFrame:
    """Per group and horizon, mean per-share components in cents, plus a t-stat on net."""
    rows = []
    for h in horizons:
        for name, mask in groups.items():
            f = fills[mask].dropna(subset=[f"net_{h}"])
            net = f[f"net_{h}"].to_numpy() * 100
            se = net.std(ddof=1) / np.sqrt(len(net)) if len(net) > 1 else np.nan
            rows.append({
                "horizon_s": h, "group": name, "n": len(f),
                "spread_capture_c": f["spread_capture"].mean() * 100,
                "adverse_c": f[f"adverse_{h}"].mean() * 100,
                "rebate_c": f["rebate"].mean() * 100,
                "fees_c": f["fees"].mean() * 100,
                "net_c": net.mean() if len(net) else np.nan,
                "net_t_stat": net.mean() / se if se and se > 0 else np.nan,
                "mean_spread_ticks": (f["spread_at_fill"] / 0.01).mean(),
            })
    return pd.DataFrame(rows)


class WalkForwardStudy(BaseEstimator):
    def __init__(self, scorer=None, train_days: int = 5, horizons=(5, 30, 120)):
        self.scorer = scorer
        self.train_days = train_days
        self.horizons = horizons

    def run(self, days: dict):
        """``days``: {date: DayData}. Returns (scored test fills, summary frame)."""
        dates = sorted(days)
        scored = []
        for k in range(self.train_days, len(dates)):
            train = [days[d] for d in dates[k - self.train_days:k]]
            sc = clone(self.scorer).fit(train)
            train_scores = [sc.score(d, d.fills) for d in train if len(d.fills)]
            thr = float(np.median(np.concatenate(train_scores))) if train_scores else 0.0
            test = days[dates[k]]
            if not len(test.fills):
                continue
            f = test.fills.copy()
            f["tox"] = sc.score(test, f)
            f["threshold"] = thr
            f["is_toxic"] = f["tox"] > thr
            f["date"] = dates[k]
            scored.append(f)
        self.fills_ = pd.concat(scored, ignore_index=True) if scored else pd.DataFrame()
        if not scored:
            self.summary_ = pd.DataFrame()
        else:
            tox = self.fills_["is_toxic"].to_numpy()
            self.summary_ = summarise_fills(self.fills_, {"all": np.ones(len(tox), bool),
                                                          "calm": ~tox, "toxic": tox},
                                            self.horizons)
        return self.fills_, self.summary_
