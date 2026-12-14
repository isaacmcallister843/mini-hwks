"""E1 1c challenger: gradient-boosted trees on the full feature set (spec: only if ridge's
out-of-sample rank correlation exceeds 0.03, which it does).

Training features were not stored for the ridge training windows, so the challenger
walks forward over the stored test-day features: for test day k (6th..10th test day per
name, 2025-03-17..21) it trains on the 5 previous test days of the same name, pooled
over names (one model per test date), and is compared with ridge on the same 40
stock-days. Lag 0.5 s, target net at 120 s.

    .venv-arm\\Scripts\\python experiments/e1_quote_depth/xgb_challenger.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common.style import mean_se_t, setup_logging  # noqa: E402
from e1lib import day_clustered  # noqa: E402

RES = HERE / "results"
log = setup_logging(RES / "xgb.log", "xgb")
p = pd.read_pickle(RES / "model_preds.pkl")
p = p[p.lag == 0.5]
X = [c for c in p.columns if c.startswith("x_") and not c.endswith("_onl")]
ds = sorted(p.date.unique())
out = []
for delta, g in p.groupby("delta"):
    for k in range(5, len(ds)):
        tr = g[g.date.isin(ds[k - 5:k])].dropna(subset=["net_120"])
        te = g[g.date == ds[k]].copy()
        y = np.clip(tr.net_120, *np.quantile(tr.net_120, [0.01, 0.99]))
        m = xgb.XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=50, n_jobs=8, verbosity=0)
        m.fit(tr[X], y)
        te["pred_xgb"] = m.predict(te[X])
        trp = m.predict(tr[X])
        for q in (0.5, 0.25, 0.1):
            te[f"keep_xgb_{q}"] = te.pred_xgb > np.quantile(trp, 1 - q)
            te[f"keep_ridge_{q}"] = te["pred_120_F4 +index"] > te[f"thr_120_F4 +index_{q}"]
        out.append(te)
o = pd.concat(out)
res = {}
for delta, g in o.groupby("delta"):
    rc = {}
    for col in ("pred_xgb", "pred_120_F4 +index"):
        r = g.groupby(["symbol", "date"]).apply(lambda x: x[col].rank().corr(x.net_120.rank()), include_groups=False)
        rc[col] = mean_se_t(r)
    rules = {}
    for q in (0.5, 0.25, 0.1):
        for mdl in ("xgb", "ridge"):
            k = g[g[f"keep_{mdl}_{q}"]]
            m_, se, t, nd = day_clustered(k, "net_120")
            rules[f"{mdl}_{q}"] = {"net_c": m_ * 100, "t": t, "fills_per_stock_day": len(k) / 40}
    res[f"delta{delta:+d}"] = {"rank_corr": rc, "rules": rules}
log.info(json.dumps(res, indent=1, default=float))
(RES / "xgb_challenger.json").write_text(json.dumps(res, indent=1, default=float))
