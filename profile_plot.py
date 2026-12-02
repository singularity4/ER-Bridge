"""profile_plot.py - the profile plot (Fig. 4 of the paper): cross section of the extremal surface Sigma through
y = 0, for k = 0.2 and y_0 = 1.5, 2.5, 3.5. Solid lines are the numerical solution v(y) of the Euler-Lagrange equation
(74), dashed lines the approximation (76), v = v_1 sqrt(tanh^2 y_0 cosh^2 y - sinh^2 y), and the dotted line the
horizon v = v_1. Uses the solver of ER_bridge.py. Another k can be given as an argument: python profile_plot.py 0.5"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from ER_bridge import find_vc, _surface, v_horizon

k = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
v_cutoff = 1e-4
v1 = v_horizon(k)
colours = {1.5: "#1baf7a", 2.5: "#d62728", 3.5: "#2a78d6"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.5, "legend.frameon": False})
figure, axis = plt.subplots(figsize=(6.4, 2.9))
for y0, colour in colours.items():
    vc = find_vc(y0, k, v_cutoff)
    surface = _surface(vc, k, v_cutoff)
    near_top = vc * (1 - np.geomspace(1e-10, 1 - v_cutoff / vc, 600))      # dense near the turning point v_c
    v = np.unique(np.concatenate([np.geomspace(v_cutoff, vc, 400), near_top]))[::-1]
    y = surface.sol(v)[0]
    axis.plot(np.concatenate([-y[::-1], y]), np.concatenate([v[::-1], v]), color=colour, linewidth=1.4,
              label=f"$y_0 = {y0:g}$")
    y_approx = np.linspace(-y0, y0, 801)
    v_approx = v1 * np.sqrt(np.clip(np.tanh(y0) ** 2 * np.cosh(y_approx) ** 2 - np.sinh(y_approx) ** 2, 0, None))
    axis.plot(y_approx, v_approx, "--", color=colour, linewidth=0.9)
    print(f"k={k} y0={y0}: v_c={vc:.6f} v_c/v_1={vc / v1:.5f}, approximation v_1 tanh y_0={v1 * np.tanh(y0):.6f}")
axis.axhline(v1, linestyle=":", color="#52514e", linewidth=1)
axis.text(-3.95, v1 + 0.015, "$v_1$", fontsize=8)
axis.set_xlim(-4, 4)
axis.set_ylim(0, 1)
axis.set_xlabel("$y$")
axis.set_ylabel("$v$")
axis.legend(loc="upper center", fontsize=7, ncol=3, bbox_to_anchor=(0.5, 1.02))
figure.tight_layout()
for suffix in ("pdf", "png"):
    figure.savefig(f"profile_k{k:g}.{suffix}", dpi=200, bbox_inches="tight")
print(f"v_1 = {v1:.6f}")
