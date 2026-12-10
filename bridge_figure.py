"""bridge_figure.py - the Einstein-Rosen bridge (Fig. 1 of the paper), drawn at k = 1 (l = 1).

(a) The transverse radius R(lambda) = sqrt(2 sqrt(k) cosh(2 lambda)), eq. (9), against the proper distance
    lambda = ln(z/z_*) from the throat z_* = tau k^(-1/4), with the two trapping horizons v_1, v_2 of eq. (24), an
    inversion pair about the throat.
(b) The same profile as a surface of revolution.

The panels have no titles: the paper prints (a) and (b) above the figure. The top strip is left blank and the PDF
page is 443.676 x 209.514 pt, so the paper includes it with trim=0 0 0 20.63. Output: bridge.pdf, bridge.png.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from pypdf import PdfReader, PdfWriter

k = 1.0
v_throat = k ** -0.25                                                    # throat, z_* = tau k^(-1/4)
v_1 = brentq(lambda v: (1 - k * v**4) / np.sqrt(1 + k * v**4) - v, 1e-6, v_throat)   # inner horizon
lambda_horizon = abs(np.log(v_1 / v_throat))                             # horizons at lambda = -/+ 0.3664 for k = 1
blue, fill, green, red = "#577a99", "#dde6ee", "#13704f", "#a23b2c"


def radius(lam):
    """Transverse radius R/l at proper distance lambda/l from the throat, eq. (9)."""
    return np.sqrt(2.0 * np.sqrt(k) * np.cosh(2.0 * lam))


def profile_panel(axis):
    lam = np.linspace(-1.36, 1.36, 600)
    r = radius(lam)
    axis.fill_between(lam, -r, r, color=fill, linewidth=0)
    axis.plot(lam, r, color=blue, linewidth=1.85)
    axis.plot(lam, -r, color=blue, linewidth=1.85)
    axis.axvline(0.0, color="0.85", linewidth=0.8, zorder=0)
    axis.axhline(0.0, color="0.92", linewidth=0.8, zorder=0)
    r_throat = radius(0.0)
    axis.plot([0, 0], [-r_throat, r_throat], color=green, linewidth=2.3)
    axis.plot(0, 0, "o", color=green, markersize=4)
    for side, name in ((-1, "v_1"), (1, "v_2")):
        lam_h = side * lambda_horizon
        r_h = radius(lam_h)
        axis.plot([lam_h, lam_h], [-r_h, r_h], color=red, linewidth=1.5, linestyle=(0, (4, 2.5)))
        axis.text(lam_h, -2.2, f"${name}$", color=red, ha="center", va="center", fontsize=10.1)
    axis.text(0.0, 3.33, r"throat:  $z_*=\tau k^{-1/4}$", color=green, fontsize=10.1, ha="center", va="center")
    axis.annotate("", xy=(-1.33, 0), xytext=(-1.0, 0),
                  arrowprops=dict(arrowstyle="-|>", color="0.1", lw=1.2, mutation_scale=12))
    axis.annotate("", xy=(1.33, 0), xytext=(1.0, 0),
                  arrowprops=dict(arrowstyle="-|>", color="0.1", lw=1.2, mutation_scale=12))
    axis.text(-1.30, 0.45, "boundary I", ha="left", va="center", fontsize=9.6, color="0.1")
    axis.text(1.30, 0.45, "boundary II", ha="right", va="center", fontsize=9.6, color="0.1")
    axis.text(-1.29, 4.55, r"$z\to0$", fontsize=10.7, va="center")
    axis.text(1.29, 4.55, r"$z\to\infty$", fontsize=10.7, va="center", ha="right")
    axis.text(0.0, -3.85, r"horizons:  $k^2v^8 - kv^6 - 2kv^4 - v^2 + 1 = 0$", color=red, fontsize=10.1,
              ha="center", va="center")
    axis.set_xlim(-1.35, 1.35)
    axis.set_ylim(-5.0, 5.3)
    axis.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    axis.set_yticks([-4, -2, 0, 2, 4])
    axis.set_yticklabels(["4", "2", "0", "2", "4"])
    axis.tick_params(direction="in", top=True, right=True, labelsize=10.9)
    axis.set_xlabel(r"proper distance from throat  $\lambda/\ell=\ln(z/z_*)$", fontsize=11.4)
    axis.set_ylabel(r"transverse radius  $\mathcal{R}/\ell$", fontsize=11.4)


def surface_panel(axis):
    lam, phi = np.meshgrid(np.linspace(-1.25, 1.25, 41), np.linspace(0, 2 * np.pi, 61))
    r = radius(lam)
    axis.plot_surface(r * np.cos(phi), r * np.sin(phi), lam, color="#b8c6d3", edgecolor="#5f7f9f", linewidth=0.25,
                      alpha=0.95, shade=True, rstride=1, cstride=1)
    ring = np.linspace(0, 2 * np.pi, 200)
    for lam_ring, colour, style, width in ((0.0, green, "-", 2.6), (lambda_horizon, red, "--", 1.8),
                                           (-lambda_horizon, red, "--", 1.8)):
        r_ring = radius(lam_ring)
        axis.plot(r_ring * np.cos(ring), r_ring * np.sin(ring), lam_ring, color=colour, linestyle=style,
                  linewidth=width, zorder=10)
    axis.set_box_aspect((1, 1, 1.24))
    axis.view_init(elev=18, azim=-60)
    axis.set_axis_off()


plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif"})
figure = plt.figure(figsize=(9.12, 4.307), dpi=150)
profile_axis = figure.add_axes([0.092, 0.155, 0.492, 0.745])
surface_axis = figure.add_axes([0.622, 0.158, 0.34, 0.74], projection="3d")
figure.text(0.798, 0.841, "boundary II", ha="center", va="center", fontsize=9.6, color="0.1")
figure.text(0.798, 0.241, "boundary I", ha="center", va="center", fontsize=9.6, color="0.1")
profile_panel(profile_axis)
surface_panel(surface_axis)
figure.savefig("bridge.png", dpi=150)
figure.savefig("bridge_unscaled.pdf")
page = PdfReader("bridge_unscaled.pdf").pages[0]       # the page size the paper's trim expects
page.scale_to(443.676, 209.514)
writer = PdfWriter()
writer.add_page(page)
with open("bridge.pdf", "wb") as handle:
    writer.write(handle)
os.remove("bridge_unscaled.pdf")
print(f"k = {k}: v_1 = {v_1:.6f}, horizons at lambda/l = -/+ {lambda_horizon:.4f}")
