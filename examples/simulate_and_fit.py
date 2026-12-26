"""Simulate a two-type Hawkes process, fit it, check the fit, and draw docs/img/simulate_and_fit.png.

    pip install -e ".[examples]"
    python examples/simulate_and_fit.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from minihawks import MultiScaleHawkes, rescaled_intervals

OUT = Path(__file__).resolve().parents[1] / "docs" / "img" / "simulate_and_fit.png"
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
BETAS = (2.0, 0.1)          # memories of 0.5 s and 10 s
T = 20_000.0

# alpha[target, source, scale]: type 0 excites itself and type 1; type 1 excites itself
alpha = np.zeros((2, 2, 2))
alpha[0, 0] = [0.30, 0.20]
alpha[1, 0] = [0.05, 0.25]
alpha[1, 1] = [0.20, 0.10]
true = MultiScaleHawkes.from_params(mu=[0.10, 0.08], alpha=alpha, betas=BETAS)

t, c, _ = true.simulate(T, random_state=1)
fit = MultiScaleHawkes(n_types=2, betas=BETAS).fit(t, c, T=T)

np.set_printoptions(precision=3, suppress=True)
print(f"{len(t)} events")
print("mu               true", true.mu_, " fitted", fit.mu_)
print("branching matrix true", true.branching_matrix().tolist(), "\n               fitted",
      fit.branching_matrix().round(3).tolist())
print(f"branching ratio  true {true.branching_ratio():.3f}  fitted {fit.branching_ratio():.3f}")

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#cccccc",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titlelocation": "left"})
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 3.8), width_ratios=[1.7, 1.2, 1])

# 1. intensity on the busiest minute
start = max(np.arange(0, T - 60, 10), key=lambda s: np.sum((t >= s) & (t < s + 60)))
grid = np.linspace(start, start + 60, 3000)
lam = fit.intensity(fit.states_at(t, c, grid))
for k, col in enumerate((BLUE, ORANGE)):
    a1.plot(grid - start, lam[:, k], color=col, lw=1.6, label=f"type {k}")
    ev = t[(c == k) & (t >= start) & (t < start + 60)] - start
    a1.plot(ev, np.full(len(ev), -0.25 - 0.25 * k), "|", color=col, ms=7)
a1.set(title="Fitted intensity, with events as ticks", xlabel="seconds", ylabel="events per second")
a1.legend(frameon=False)

# 2. kernels, true against fitted
x = np.linspace(0, 6, 300)
decay = np.array(BETAS) * np.exp(-np.outer(x, BETAS))
for (i, j), col in (((0, 0), BLUE), ((1, 0), ORANGE)):
    a2.plot(x, decay @ fit.alpha_[i, j], color=col, lw=2, label=f"type 0 excites type {i}: fitted")
    a2.plot(x, decay @ true.alpha_[i, j], color=INK, lw=1, ls=(0, (4, 3)),
            label="true" if i == 1 else None)
a2.set(title="Excitation kernels", xlabel="seconds since the event", ylabel="extra events per second")
a2.legend(frameon=False)

# 3. time-rescaling check
top = 0.0
for k, (gaps, col) in enumerate(zip(rescaled_intervals(fit, t, c), (BLUE, ORANGE))):
    q = -np.log(1 - (np.arange(len(gaps)) + 0.5) / len(gaps))
    a3.plot(q, np.sort(gaps), ".", color=col, ms=4, label=f"type {k}")
    top = max(top, q[-1])
a3.plot([0, top], [0, top], color=INK, lw=1, ls=(0, (4, 3)), label="perfect fit")
a3.set(title="Residual check (Q-Q)", xlabel="Exp(1) quantile", ylabel="rescaled interval")
a3.legend(frameon=False)

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=160)
print("wrote", OUT)
