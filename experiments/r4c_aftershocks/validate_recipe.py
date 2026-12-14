"""Checks of the pooled-fit recipe on the frozen engine (spec R4-C section 4). Writes results/validate_recipe.json.

    .venv-arm\\Scripts\\python experiments/r4c_aftershocks/validate_recipe.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from minihawks.hawkes import core  # noqa: E402

B = np.log(2) / np.array([0.25, 1.0, 5.0])
out = {}
# 1. three events in one slot, ordered own, peer, market: the own event's state excludes the other two
t = np.array([1.0, 1.0, 1.0, 2.0]); c = np.array([0, 2, 4, 0]); w = np.array([1.0, 0.1, 0.05, 1.0])
R = core.excitation_sums(t, c, w, B, 6)
out["toy_own_first_state_zero"] = bool(np.allclose(R[0], 0))
out["toy_later_own_sees_all_three"] = bool(np.allclose(R[3][[0, 2, 4], 0], w[:3] * np.exp(-B[0])))
# 2. pooled log-likelihood of two simulated stocks = sum of the engine's per-stock log-likelihoods
rng = np.random.default_rng(1)
mu = np.array([0.3, 0.25]); al = np.zeros((2, 2, 3)); al[0, 0] = [0.2, 0.1, 0.05]; al[1, 0] = [0.05, 0.05, 0.0]; al[1, 1] = [0.1, 0.1, 0.1]
seqs = []
for s in range(2):
    ts, cs, _ = core.simulate(mu, al, B, 200.0, rng=rng)
    seqs.append((np.asarray(ts, float), np.asarray(cs, np.int64)))
T = 200.0
ll_sum = sum(core.log_likelihood(mu, al, B, ts, cs, np.ones(len(ts)), T) for ts, cs in seqs)
Rs = np.concatenate([core.excitation_sums(ts, cs, np.ones(len(ts)), B, 2) for ts, cs in seqs])
cc = np.concatenate([cs for _, cs in seqs])
tail = sum(core.compensator_tail(ts, cs, np.ones(len(ts)), B, 2, T) for ts, cs in seqs)
lam = mu[cc] + np.einsum("njk,njk->n", al[cc], Rs * B)
ll_pool = np.log(lam).sum() - (mu * 2 * T).sum() - np.einsum("ijk,jk->", al, tail)
out["pooled_ll"], out["sum_of_per_stock_ll"] = float(ll_pool), float(ll_sum)
out["ll_match"] = bool(abs(ll_pool - ll_sum) < 1e-6 * abs(ll_sum))
# 3. mle_fit with R, tail, s_int supplied ignores t (garbage t gives the same estimate)
f1 = core.mle_fit(np.zeros(len(cc)), cc, np.ones(len(cc)), B, 2, 1.0, R=Rs, tail=tail, s_int=np.array([2 * T, 2 * T]))
f2 = core.mle_fit(rng.uniform(0, 1e6, len(cc)), cc, np.ones(len(cc)), B, 2, 1.0, R=Rs, tail=tail, s_int=np.array([2 * T, 2 * T]))
out["mle_ignores_t"] = bool(np.allclose(f1[0], f2[0]) and np.allclose(f1[1], f2[1]))
out["mle_mu"], out["true_mu"] = f1[0].tolist(), mu.tolist()
out["mle_alpha_sum"], out["true_alpha_sum"] = f1[1].sum(axis=2).tolist(), al.sum(axis=2).tolist()
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "validate_recipe.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
