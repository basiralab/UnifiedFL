"""Publication figures: unified-model ablations vs public-data-free baselines,
per dataset. FedMD excluded (needs an external public pool — not like-for-like).
Bars on a focused y-axis so the differences are visible; every bar carries its
value and an sd whisker, and the axis floor is drawn explicitly so the scaling
is never hidden."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

import numpy as np
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#5a6469", "axes.linewidth": 1.0,
    "axes.grid": True, "grid.color": "#e6ebec", "grid.linewidth": 0.9,
    "axes.axisbelow": True, "figure.dpi": 130,
})
C_BASE = "#9aa8ad"   # individual / nofed
C_OURS = "#2a78d6"   # unified / conditioner (ours)
C_PROT = "#1c8c3b"   # FedProto
C_CEIL = "#0d3a6b"   # centralized ceiling
OUT = "figures"
os.makedirs(OUT, exist_ok=True)


def barpanel(ax, names, vals, sds, cols, ylo, yhi, ceiling=None, ceil_lab="centralized",
             title="", ylabel=""):
    x = np.arange(len(names))
    bars = ax.bar(x, vals, width=0.72, color=cols, edgecolor="white", linewidth=0.8, zorder=3)
    ax.errorbar(x, vals, yerr=sds, fmt="none", ecolor="#33393c", elinewidth=1.2,
                capsize=3.5, zorder=4)
    for xi, v, s in zip(x, vals, sds):
        ax.text(xi, v + s + (yhi - ylo) * 0.018, f"{v:.3f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color="#1a2225", zorder=5)
    if ceiling is not None:
        if ceiling <= yhi:
            ax.axhline(ceiling, ls=(0, (5, 3)), color=C_CEIL, lw=1.8, zorder=2)
            ax.text(len(names) - 0.5, ceiling, f"  {ceil_lab} {ceiling:.3f}", va="center",
                    ha="left", fontsize=9, color=C_CEIL, fontweight="bold")
        else:
            # ceiling above the focused range — annotate rather than draw off-panel
            ax.text(0.985, 0.965, f"▲ {ceil_lab} {ceiling:.3f}  (off scale, +{ceiling-max(vals):.2f})",
                    transform=ax.transAxes, ha="right", va="top", fontsize=9,
                    color=C_CEIL, fontweight="bold")
    ax.set_ylim(ylo, yhi)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=28, ha="right", fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_title(title, fontsize=12.5, fontweight="bold", loc="left", pad=8)
    # explicit "axis starts at ylo" marker
    ax.text(0.0, -0.015, f"y-axis floor = {ylo:.2f}", transform=ax.transAxes,
            fontsize=8, color="#b03030", style="italic", va="top")
    ax.margins(x=0.02)


# ══════════════════════ FIGURE 1 — PathMNIST ══════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.35, 1]})

# (a) full ablation ladder + baselines, alpha=0.3
names = ["individual", "nofed", "unified", "unified\n+proto", "u3 fn+ff",
         "u3 +eq.rnd", "u3final\n(ours)", "FedProto"]
vals  = [0.610, 0.608, 0.622, 0.621, 0.629, 0.636, 0.639, 0.626]
sds   = [0.038, 0.016, 0.023, 0.036, 0.028, 0.053, 0.057, 0.036]
cols  = [C_BASE, C_BASE, C_OURS, C_OURS, C_OURS, C_OURS, C_OURS, C_PROT]
barpanel(axes[0], names, vals, sds, cols, 0.56, 0.72, ceiling=0.880,
         title="a  PathMNIST · α=0.3 — ablation ladder vs baselines",
         ylabel="global-test accuracy")

# (b) alpha sweep, grouped
alphas = ["α=0.1", "α=0.3", "α=1.0", "α=10"]
ind = [0.421, 0.610, 0.768, 0.839]
u3  = [0.410, 0.639, 0.787, 0.844]
fp  = [0.429, 0.626, 0.775, 0.844]
xx = np.arange(len(alphas)); w = 0.26
ax = axes[1]
ax.bar(xx - w, ind, w, label="individual", color=C_BASE, edgecolor="white", lw=.6, zorder=3)
ax.bar(xx,     u3,  w, label="u3final (ours)", color=C_OURS, edgecolor="white", lw=.6, zorder=3)
ax.bar(xx + w, fp,  w, label="FedProto", color=C_PROT, edgecolor="white", lw=.6, zorder=3)
for xi, a, b, c in zip(xx, ind, u3, fp):
    for dx, v in ((-w, a), (0, b), (w, c)):
        ax.text(xi + dx, v + 0.006, f"{v:.2f}"[1:], ha="center", va="bottom", fontsize=7.5)
ax.set_ylim(0.38, 0.90); ax.set_xticks(xx); ax.set_xticklabels(alphas)
ax.set_ylabel("global-test accuracy", fontsize=10.5)
ax.set_title("b  PathMNIST — across heterogeneity regimes", fontsize=12.5,
             fontweight="bold", loc="left", pad=8)
ax.text(0.0, -0.012, "y-axis floor = 0.38", transform=ax.transAxes, fontsize=8,
        color="#b03030", style="italic", va="top")
ax.legend(frameon=False, fontsize=9, loc="upper left")
# Direction of heterogeneity: Dirichlet concentration = alpha·fracs·K, so
# alpha->0 concentrates each class on few clients (max skew) and alpha->inf is IID.
ax.annotate("", xy=(0.97, -0.15), xytext=(0.03, -0.15), xycoords="axes fraction",
            arrowprops=dict(arrowstyle="<|-|>", color="#4d5a5f", lw=1.4))
ax.text(0.5, -0.135, "Dirichlet α  =  label concentration", transform=ax.transAxes,
        ha="center", va="bottom", fontsize=9, color="#4d5a5f")
ax.text(0.03, -0.185, "LOWER α → more heterogeneity\n(label skew, non-IID)",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
        color="#b03030", fontweight="bold")
ax.text(0.97, -0.185, "HIGHER α → less heterogeneity\n(near-IID)",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
        color="#2a6a2a", fontweight="bold")

fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.suptitle("Dataset 1 — PathMNIST (9-class histopathology) · public-data-free methods · mean of 3 seeds (α=1.0: 8) · whiskers = sd",
             fontsize=10.5, y=0.98, color="#4d5a5f")
fig.savefig(f"{OUT}/fig1_pathmnist.png", bbox_inches="tight", facecolor="white")
print("wrote fig1_pathmnist.png")

# ══════════════════════ FIGURE 2 — HAM10000 ══════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
hnames = ["individual", "nofed", "u3final\n(ours)", "FedProto"]
hcols  = [C_BASE, C_BASE, C_OURS, C_PROT]

# plain
barpanel(axes[0], hnames, [0.560, 0.556, 0.495, 0.512], [0.014, 0.022, 0.024, 0.024],
         hcols, 0.44, 0.72, ceiling=0.664,
         title="a  HAM10000 · α=1.0 — plain cross-entropy", ylabel="macro-F1")
# balanced
barpanel(axes[1], hnames, [0.588, 0.597, 0.520, 0.573], [0.024, 0.025, 0.069, 0.048],
         hcols, 0.44, 0.72, ceiling=0.696,
         title="b  HAM10000 · α=1.0 — balanced softmax", ylabel="")

fig.suptitle("Dataset 2 — HAM10000 (binary malignant/benign dermatoscopy) · macro-F1 · mean of 3 seeds · whiskers = sd",
             fontsize=10.5, y=1.005, color="#4d5a5f")
# shared legend
handles = [Patch(fc=C_BASE, label="individual training / nofed"),
           Patch(fc=C_OURS, label="unified / conditioner (ours)"),
           Patch(fc=C_PROT, label="FedProto"),
           plt.Line2D([0], [0], color=C_CEIL, ls=(0, (5, 3)), lw=1.8, label="centralized (ceiling)")]
fig.legend(handles=handles, frameon=False, fontsize=9.5, ncol=4,
           loc="lower center", bbox_to_anchor=(0.5, -0.06))
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_ham10000.png", bbox_inches="tight", facecolor="white")
print("wrote fig2_ham10000.png")
