"""Plot the two panels of Table 4 (break-even grid + gradient probe).

Numbers come straight from runs/ under the same recipe as
experiments/paper_numbers.py, so the figures cannot drift from the tables.

Writes, into paper/figures/:
    breakeven.pdf   -- GFL - Individual against DH, one line per AH level
    probe.pdf       -- the architecture term against AH
    table4.pdf      -- both panels side by side, LNCS text width

Usage:
    python experiments/plot_table4.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "paper" / "figures"
SEEDS = [42, 43, 44]

# Okabe-Ito, colorblind safe
BLUE, VERM, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#666666"

# E-D grid: roster -> (AH, the E-A roster that supplies the alpha=1000 column)
GRID = {"D0": (0.00, "E0"), "D1": (0.36, "E3"), "D2": (0.60, "E5")}
ALPHAS = [("0.1", "strong\n" + r"$\alpha=0.1$"),
          ("1.0", "moderate\n" + r"$\alpha=1$"),
          ("1000.0", "weak\n" + r"$\alpha=1000$")]
# E-A axis: roster -> AH
EA = {"E0": 0.0000, "E1": 0.1057, "E2": 0.2959,
      "E3": 0.3572, "E4": 0.4799, "E5": 0.6042}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})


def client_mean(key: str) -> float | None:
    """Mean over clients of pooled-test accuracy at the selected round."""
    p = RUNS / key / "results" / "summary.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return float(np.mean([d["clients"][str(i)]["global_test"]["accuracy"]
                          for i in range(len(d["clients"]))]))


def paired_delta(cell: str) -> list[float]:
    """Per-seed GFL - Individual for one experiment cell."""
    out = []
    for s in SEEDS:
        a, b = client_mean(f"{cell}_u3final_s{s}"), client_mean(f"{cell}_local_s{s}")
        if a is not None and b is not None:
            out.append(a - b)
    return out


def probe(roster: str) -> tuple[list[float], list[float]]:
    """(zeta_arch, zeta_arch / mean gradient norm) per seed."""
    z, r = [], []
    for s in SEEDS:
        p = RUNS / f"ea_{roster}_u3final_s{s}" / "zeta_probe.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        z.append(d["zeta_arch"])
        r.append(d["zeta_arch"] / d["mean_grad_norm"])
    return z, r


# --------------------------------------------------------------- panels
def panel_breakeven(ax):
    x = np.arange(3)
    styles = [(BLUE, "o", "-"), (VERM, "s", "--"), (GREEN, "^", "-.")]
    for (D, (ah, ea)), (c, mk, ls) in zip(GRID.items(), styles):
        mu, sd = [], []
        for a, _ in ALPHAS:
            cell = f"ea_{ea}" if a == "1000.0" else f"{'ed_'}{D}_a{a}"
            d = paired_delta(cell)
            mu.append(np.mean(d))
            sd.append(np.std(d))
        # line + markers carry the legend; a translucent stroke keeps the three
        # combinations readable where they cross
        ax.plot(x, mu, color=c, ls=ls, marker=mk, ms=4.5, lw=1.6, alpha=0.75,
                label=f"{ah:.2f}", zorder=2)
        ax.errorbar(x, mu, yerr=sd, fmt="none", ecolor=c, capsize=2.5,
                    elinewidth=0.8, alpha=0.65, zorder=2)
    ax.axhline(0, color=GREY, lw=0.9, ls=":", zorder=0)
    ax.annotate("break-even", xy=(2.26, 0), xytext=(2.26, -0.0018), color=GREY,
                fontsize=7, ha="right", va="top")
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in ALPHAS])
    ax.set_xlim(-0.28, 2.28)
    ax.set_xlabel("data heterogeneity (DH)")
    ax.set_ylabel(r"$\Delta$ accuracy")
    leg = ax.legend(loc="lower right", fontsize=7, handlelength=2.0,
                    borderpad=0.25, labelspacing=0.3, title="AH")
    leg.get_title().set_fontsize(7)
    ax.spines[["top", "right"]].set_visible(False)


def _probe_panel(ax, which):
    """which = 0 -> raw zeta_arch, 1 -> zeta_arch / mean gradient norm."""
    ah = np.array(list(EA.values()))
    vals = [probe(r)[which] for r in EA]
    mu = np.array([np.mean(v) for v in vals])
    sd = np.array([np.std(v) for v in vals])
    ax.errorbar(ah, mu, yerr=sd, color=BLUE, marker="o", ls="none", ms=4.5,
                capsize=2.5, elinewidth=0.8, zorder=3)
    k, b = np.polyfit(ah, mu, 1)                    # trend, for the eye only
    xs = np.linspace(-0.02, 0.64, 50)
    ax.plot(xs, k * xs + b, color=BLUE, lw=1.0, alpha=0.45, zorder=1)
    if which == 1:
        ax.axhline(1.0, color=GREY, lw=0.9, ls=":", zorder=0)
        ax.annotate("independent directions", xy=(0.0, 1.0), xytext=(0.0, 1.03),
                    color=GREY, fontsize=7, ha="left", va="bottom")
        ax.set_ylabel(r"$\zeta_{\mathrm{arch}}\,/\,\|\bar g\|$")
    else:
        ax.set_ylabel(r"$\zeta_{\mathrm{arch}}$")
    ax.set_xlim(-0.04, 0.66)
    ax.set_xlabel("architectural heterogeneity (AH)")
    ax.spines[["top", "right"]].set_visible(False)


def panel_probe(ax):
    _probe_panel(ax, 1)


def panel_zarch(ax):
    _probe_panel(ax, 0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, panel, size in [("breakeven", panel_breakeven, (3.1, 2.6)),
                              ("probe_ratio", panel_probe, (3.1, 2.6)),
                              ("probe_zarch", panel_zarch, (3.1, 2.6))]:
        fig, ax = plt.subplots(figsize=size)
        panel(ax)
        fig.tight_layout(pad=0.3)
        fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("wrote", OUT / f"{name}.pdf")

    for name, right in [("table4", panel_zarch), ("table4_ratio", panel_probe)]:
        fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.3))
        panel_breakeven(axes[0])
        right(axes[1])
        fig.tight_layout(pad=0.4, w_pad=1.8)
        fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("wrote", OUT / f"{name}.pdf")

    # echo the plotted values so they can be checked against the tables
    print("\n-- break-even panel --")
    for D, (ah, ea) in GRID.items():
        row = []
        for a, _ in ALPHAS:
            cell = f"ea_{ea}" if a == "1000.0" else f"ed_{D}_a{a}"
            d = paired_delta(cell)
            row.append(f"{np.mean(d):+.3f}")
        print(f"  AH={ah:.2f}: " + "  ".join(row))
    print("-- probe panel --")
    for r, ah in EA.items():
        z, ratio = probe(r)
        print(f"  AH={ah:.4f}: zeta_arch={np.mean(z):.3f} "
              f"ratio={np.mean(ratio):.2f}+-{np.std(ratio):.2f}")


if __name__ == "__main__":
    main()
