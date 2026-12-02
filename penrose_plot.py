"""penrose_plot.py - the conformal diagram (Fig. 2 of the paper): the bulk geometry as the hyperbolic
AdS-Schwarzschild black hole, with the region covered by the Fefferman-Graham coordinates (tau, z), drawn at k = 1.

With the transverse radius R = sqrt(B)/v (l = 1), the static form of the metric is F dt^2 - dR^2/F - R^2 dH_3^2,
F = R^2 - 1 - 4k/R^2. The horizon is at R_h^2 = (1 + sqrt(1 + 16k))/2, the throat at R_* = sqrt(2) k^(1/4) < R_h, and
the surface gravity is kappa = (R_h^2 + a^2)/R_h with a^2 = R_h^2 - 1. In Kruskal coordinates

    U V = -(R - R_h)/(R + R_h) exp[(2a/R_h)(arctan(R/a) - pi/2)],

so the boundary is U V = -1 and the singularity R = 0 is U V = exp(-pi a/R_h). In terms of v = z/tau and ln tau,
with s = (1 - k v^4)/sqrt(1 + k v^4),

    V = +-exp[ kappa (ln tau - I_1(v))],   I_1 = PV Int_0^v dv'/(s - v'),   sign change at v_1,
    U = -+exp[-kappa (ln tau + I_2(v))],   I_2 = PV Int_0^v dv'/(s + v'),   sign change at v_2.

The diagram uses X = arctan V - arctan U and T = arctan V + arctan U, for which the boundaries are straight lines.
The script prints U V computed from (ln tau, v) next to the closed form, as a check. Output: penrose.pdf, penrose.png.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import brentq

# geometry, in the notation of the paper
k = 1.0
v_throat = k ** -0.25                                    # throat, z_* = tau k^(-1/4)
radius_horizon = np.sqrt((1 + np.sqrt(1 + 16 * k)) / 2)  # R_h
radius_throat = np.sqrt(2) * k**0.25                     # R_*
a = np.sqrt(radius_horizon**2 - 1)
kappa = (radius_horizon**2 + a**2) / radius_horizon      # surface gravity, equal to |kappa_i| of the paper


def s(v):
    """Signed square root of A(v); it changes sign at the throat."""
    return (1 - k * v**4) / np.sqrt(1 + k * v**4)


def radius(v):
    """Transverse radius R = sqrt(B(v)) / v."""
    return np.sqrt(1 + k * v**4) / v


v_1 = brentq(lambda v: s(v) - v, 1e-6, v_throat)         # horizons, an inversion pair about the throat
v_2 = 1 / (np.sqrt(k) * v_1)


def principal_value(integrand, pole, v):
    """Principal-value integral from 0 to v of a function with a simple pole of residue -1/kappa."""
    residue = -1 / kappa
    regular = lambda x: integrand(x) - residue / (x - pole) if abs(x - pole) > 1e-9 else 0.0
    return quad(regular, 0, v, points=[pole] if pole < v else None, limit=400)[0] + residue * np.log(abs(v - pole) / pole)


def kruskal(log_tau, v):
    """Kruskal coordinates (U, V) of the point (ln tau, v)."""
    V = (1 if v < v_1 else -1) * np.exp(kappa * (log_tau - principal_value(lambda x: 1 / (s(x) - x), v_1, v)))
    U = (-1 if v < v_2 else 1) * np.exp(-kappa * (log_tau + principal_value(lambda x: 1 / (s(x) + x), v_2, v)))
    return U * boost, V / boost


def kruskal_product(R):
    """U V as a function of the transverse radius."""
    return -(R - radius_horizon) / (R + radius_horizon) * np.exp(2 * a / radius_horizon * (np.arctan(R / a) - np.pi / 2))


def diagram(U, V):
    """Coordinates (X, T) of the diagram."""
    return np.arctan(V) - np.arctan(U), np.arctan(V) + np.arctan(U)


def interior_curve(product, sign):
    """The curve U V = product in the past (sign = -1) or future (sign = +1) interior."""
    chi = np.linspace(-14, 14, 1201)
    return diagram(sign * np.sqrt(product) * np.exp(chi), sign * np.sqrt(product) * np.exp(-chi))


boost = 1.0
U_throat, V_throat = kruskal(0.0, v_throat)
boost = np.sqrt(V_throat / U_throat)                     # the surface tau = 1 is drawn symmetric
product_singularity = np.exp(-np.pi * a / radius_horizon)
product_throat = kruskal_product(radius_throat)

# check: U V from (ln tau, v) against the closed form
print(f"k = {k}: v_1 = {v_1:.6f}, v_2 = {v_2:.6f}, R_h = {radius_horizon:.6f}, R_* = {radius_throat:.6f}, "
      f"kappa = {kappa:.6f}")
print("     v      U V from (ln tau, v)    U V from R(v)")
for v in (0.2, 0.5, 0.8, 1.0, 1.2, 1.6, 3.0):
    U, V = kruskal(0.3, v)
    print(f"   {v:4.1f}   {U * V:+.8f}             {kruskal_product(radius(v)):+.8f}")

# colours: boundaries, horizons, throat, surfaces of constant tau, covered region
boundary_colour, horizon_colour, throat_colour = "#2b4a6f", "#a5482f", "#1b7f5a"
slice_colour, covered_colour = "#6b6b6b", "#e6edf3"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "mathtext.fontset": "cm"})
figure, axis = plt.subplots(figsize=(5.6, 3.6))
edge = np.pi / 2
throat_X, throat_T = interior_curve(product_throat, -1)

# region covered by the Fefferman-Graham coordinates: both exteriors and the interior between horizons and throat
axis.fill([0, edge, edge], [0, -edge, edge], color=covered_colour, linewidth=0)
axis.fill([0, -edge, -edge], [0, -edge, edge], color=covered_colour, linewidth=0)
axis.fill(np.concatenate([[0], throat_X]), np.concatenate([[0], throat_T]), color=covered_colour, linewidth=0)

# surfaces of constant tau
for log_tau in (-0.15, 0.0, 0.15):
    v_values = np.concatenate([np.geomspace(1e-3, v_1 * (1 - 1e-6), 160),
                               np.linspace(v_1 * (1 + 1e-6), v_2 * (1 - 1e-6), 240),
                               np.geomspace(v_2 * (1 + 1e-6), 1e3, 160)])
    points = np.array([diagram(*kruskal(log_tau, v)) for v in v_values])
    axis.plot(points[:, 0], points[:, 1], color=slice_colour, linewidth=0.6)

# horizons v_1 and v_2 (solid), and the horizons reached for tau -> infinity and tau -> 0 (dashed)
axis.plot([0, edge], [0, -edge], color=horizon_colour, linewidth=1.5)
axis.plot([0, -edge], [0, -edge], color=horizon_colour, linewidth=1.5)
axis.plot([0, edge], [0, edge], color=horizon_colour, linewidth=0.8, linestyle="--")
axis.plot([0, -edge], [0, edge], color=horizon_colour, linewidth=0.8, linestyle="--")

# boundaries, singularities, throat
axis.plot([edge, edge], [-edge, edge], color=boundary_colour, linewidth=1.8)
axis.plot([-edge, -edge], [-edge, edge], color=boundary_colour, linewidth=1.8)
for sign in (-1, 1):
    X, T = interior_curve(product_singularity, sign)
    axis.plot(X, T + 0.018 * np.sin(48 * X), color="black", linewidth=0.9)
axis.plot(throat_X, throat_T, color=throat_colour, linewidth=1.8)

# labels
singularity_T = abs(interior_curve(product_singularity, 1)[1]).min()
axis.text(edge + 0.08, 0, "boundary I\n$v\\to 0$", color=boundary_colour, ha="left", va="center")
axis.text(-edge - 0.08, 0, "boundary II\n$v\\to\\infty$", color=boundary_colour, ha="right", va="center")
axis.text(1.2, 0.6, "exterior I\n$0<v<v_1$", ha="center", va="center", fontsize=7)
axis.text(-1.2, 0.6, "exterior II\n$v>v_2$", ha="center", va="center", fontsize=7)
axis.text(1.08, -1.0, "$v_1$", color=horizon_colour, ha="left", va="center")
axis.text(-1.08, -1.0, "$v_2$", color=horizon_colour, ha="right", va="center")
axis.text(1.08, 0.98, "$\\tau\\to\\infty$", color=horizon_colour, ha="left", va="center", fontsize=7)
axis.text(-1.08, 0.98, "$\\tau\\to 0$", color=horizon_colour, ha="right", va="center", fontsize=7)
axis.text(0, singularity_T + 0.08, "$\\mathcal{R}=0$", ha="center", va="bottom")
axis.text(-0.5, -1.02, "$\\mathcal{R}=0$", ha="center", va="center")
axis.annotate("throat $v=v_*$, $\\mathcal{R}=\\mathcal{R}_*$", xy=(0.0, throat_T.max()), xytext=(0.0, -1.28),
              color=throat_colour, ha="center", va="center",
              arrowprops={"arrowstyle": "-", "color": throat_colour, "linewidth": 0.6, "shrinkA": 2, "shrinkB": 0})
axis.text(0, 0.36, "not\ncovered", color=slice_colour, ha="center", va="center", fontsize=6)
axis.set_xlim(-edge - 1.0, edge + 1.0)
axis.set_ylim(-edge - 0.3, edge + 0.3)
axis.set_aspect("equal")
axis.axis("off")
for suffix in ("pdf", "png"):
    figure.savefig(f"penrose.{suffix}", dpi=250, bbox_inches="tight", pad_inches=0.03)
