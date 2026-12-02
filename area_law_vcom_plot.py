"""area_law_vcom_plot.py - the area-law plot (Fig. 5 of the paper): excess area of the extremal surface against the
comoving volume V_com of the region (left), and their ratio against y_0 (right). The dashed lines are the first-order
value dA / V_com = 2k, eq. (69). Reads area_law_data.csv written by area_law_data.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

data = pd.read_csv("area_law_data.csv")
# The solver fails at k = 1, y_0 = 3.5 (the surface lies too close to the horizon); such points are left out.
failed = (data.dA <= 0) | (data.dA > 2 * data.A_T)
if failed.any():
    print("left out (solver failure):", data.loc[failed, ["k", "y0"]].to_dict("records"))
data = data[~failed]
colours = {0.2: "#2a78d6", 0.5: "#eb6834", 1.0: "#1baf7a"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.5, "legend.frameon": False})
figure, (left, right) = plt.subplots(1, 2, figsize=(6.4, 2.7))
low, high = data.V_com.min() * 0.8, data.V_com.max() * 1.2
for k, part in data.groupby("k"):
    left.plot(part.V_com, part.dA, "-o", color=colours[k], markersize=3.5, linewidth=1.4, label=f"$k = {k:g}$")
    left.plot([low, high], [2 * k * low, 2 * k * high], "--", color=colours[k], linewidth=0.9)
    right.plot(part.y0, part.dA / part.V_com, "-o", color=colours[k], markersize=3.5, linewidth=1.4,
               label=f"$k = {k:g}$")
    right.axhline(2 * k, linestyle="--", color=colours[k], linewidth=0.9)
left.set_xscale("log")
left.set_yscale("log")
left.set_xlabel("comoving volume $V_{\\rm com}(y_0)$  [$\\ell^3$]")
left.set_ylabel("excess area $\\Delta\\mathcal{A}$  [$\\ell^3$]")
left.legend(loc="upper left", fontsize=7)
right.set_xlabel("$y_0$")
right.set_ylabel("$\\Delta\\mathcal{A}\\,/\\,V_{\\rm com}$")
right.set_ylim(0, 2.1)
figure.tight_layout()
for suffix in ("pdf", "png"):
    figure.savefig(f"area_law_vcom.{suffix}", dpi=200, bbox_inches="tight")
print(data.assign(ratio=data.dA / data.V_com)[["k", "y0", "v_c", "dA", "V_com", "ratio"]].round(4)
      .to_string(index=False))
