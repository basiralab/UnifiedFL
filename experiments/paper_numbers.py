"""Regenerate every number in paper/main.tex from runs/, under ONE recipe.

Recipe (fixed, applied everywhere):
  * split  = global_test  -- each client's model scored on the pooled test
             distribution, so a client cannot win by predicting its own
             majority classes;
  * round  = the client's validation-selected round (summary["clients"][k][split],
             not [...]["final"]), i.e. the checkpoint a deployment would use;
  * metric = accuracy for PathMNIST, macro-F1 for the two binary medical tasks;
  * seeds  = 42/43/44, paired: every method sees identical data splits.

Only runs with public_size=0 are used. The earlier public_size=4500 runs
(u3final_a*, localv2_a*, u3e3d*, loce3d*) are a different protocol and are
excluded; --audit reports them side by side.

Usage:
    python experiments/paper_numbers.py              # every block
    python experiments/paper_numbers.py alpha wins   # selected blocks
    python experiments/paper_numbers.py --audit      # old vs new protocol
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent.parent / "runs"
SEEDS = [42, 43, 44]
SPLIT = "global_test"
FINAL = False

METHOD = {"local": "Individual", "nofed": "GL", "u3final": "GFL",
          "fedproto": "FedProto", "fedgh": "FedGH", "fedtgp": "FedTGP"}
BENCH = ["fedproto", "fedgh", "fedtgp"]

# E-A roster -> (paper label, architectural-heterogeneity AH, #families)
EA = {"E0": ("5 identical CNNs", 0.0000, 1),
      "E1": ("4 CNNs + ResNet", 0.1057, 2),
      "E2": ("4 CNNs + Mixer", 0.2959, 2),
      "E3": ("CNN + MLP + 3 Mixers", 0.3572, 3),
      "E4": ("CNN + 2 VGG + 2 ViT", 0.4799, 3),
      "E5": ("CNN + 2 ResNet + ViT + MLP", 0.6042, 4)}
EB = {"N2": 2, "N3": 3, "N4": 4, "N5": 5, "N6": 6}
ED_ALIAS = {"D0": "E0", "D1": "E3", "D2": "E5"}   # alpha=1000 row of the E-D grid


# ------------------------------------------------------------------ readers
def client_mean(key, metric="accuracy", split=SPLIT, final=FINAL):
    p = RUNS / key / "results" / "summary.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    vals = []
    for k in range(len(d["clients"])):
        c = d["clients"][str(k)]
        if final:
            c = c.get("final", {})
        b = c.get(split)
        if b is None or metric not in b:
            return None
        vals.append(b[metric])
    return float(np.mean(vals))


def seeds(fmt, metric="accuracy", split=SPLIT, final=FINAL, ss=SEEDS):
    out = [client_mean(fmt.format(s=s), metric, split, final) for s in ss]
    return [v for v in out if v is not None]


def paired(a_fmt, b_fmt, metric="accuracy", split=SPLIT, final=FINAL):
    d = []
    for s in SEEDS:
        x = client_mean(a_fmt.format(s=s), metric, split, final)
        y = client_mean(b_fmt.format(s=s), metric, split, final)
        if x is not None and y is not None:
            d.append(x - y)
    return d


def tex(v, prec=3):
    """LaTeX cell: mean +- sd, leading zero of the sd dropped (paper style)."""
    if not v:
        return "--"
    m, sd = np.mean(v), np.std(v)
    return f"${m:.{prec}f}{{\\pm}}{('%.3f' % sd)[1:]}$"


def plain(v, prec=4):
    return f"{np.mean(v):.{prec}f}+-{np.std(v):.{prec}f}(n={len(v)})" if v else "--"


# ------------------------------------------------------------------- blocks
def block_arch():
    """E-A: the architecture axis. Table: benchmarks + our method per mix."""
    print("\n### TABLE: architecture axis (E-A, alpha=1000, PathMNIST) ###")
    order = ["local", "fedproto", "fedgh", "fedtgp", "nofed", "u3final"]
    print(f"{'mix':>28s} {'AH':>7s} " +
          " ".join(f"{METHOD[m]:>18s}" for m in order) + "  best")
    wins = {m: 0 for m in order}
    for r, (lab, ah, nf) in EA.items():
        row = {m: seeds(f"ea_{r}_{m}_s{{s}}") for m in order}
        best = max(order, key=lambda m: np.mean(row[m]) if row[m] else -1)
        wins[best] += 1
        print(f"{lab:>28s} {ah:>7.4f} " +
              " ".join(f"{plain(row[m], 3):>18s}" for m in order) +
              f"  {METHOD[best]}")
    print("  most accurate per mix:",
          {METHOD[m]: w for m, w in wins.items() if w})
    print("  LaTeX rows:")
    for r, (lab, ah, nf) in EA.items():
        cells = [tex(seeds(f"ea_{r}_{m}_s{{s}}"))
                 for m in ["local", "fedproto", "fedgh", "fedtgp", "u3final"]]
        mx = max(range(5), key=lambda i: float(cells[i][1:6]))
        cells[mx] = cells[mx].replace("$", "$\\mathbf{", 1).replace("{\\pm}",
                                                                   "}{\\pm}", 1)
        print(f"    {lab} & {nf} & " + " & ".join(cells) + r" \\")
    g = {r: np.mean(paired(f"ea_{r}_u3final_s{{s}}", f"ea_{r}_local_s{{s}}"))
         for r in EA}
    print("  GFL - Individual per mix:",
          {r: f"{v:+.4f}" for r, v in g.items()},
          f" -> positive in {sum(v > 0 for v in g.values())}/6")


def block_clients():
    """E-B: number of clients."""
    print("\n### TABLE: client count (E-B, alpha=1000, PathMNIST) ###")
    order = ["local", "fedproto", "fedgh", "fedtgp", "nofed", "u3final"]
    print(f"{'N':>3s} " + " ".join(f"{METHOD[m]:>18s}" for m in order))
    g = {}
    for n, nc in EB.items():
        row = {m: seeds(f"eb_{n}_{m}_s{{s}}") for m in order}
        print(f"{nc:>3d} " + " ".join(f"{plain(row[m], 3):>18s}" for m in order))
        g[n] = np.mean(paired(f"eb_{n}_u3final_s{{s}}", f"eb_{n}_local_s{{s}}"))
    print("  GFL - Individual:", {k: f"{v:+.4f}" for k, v in g.items()},
          f" -> positive in {sum(v > 0 for v in g.values())}/5")


def block_alpha():
    """E-C: the Dirichlet sweep at one fixed set of backbones."""
    print("\n### TABLE: data heterogeneity sweep (E-C, PathMNIST) ###")
    order = ["local", "nofed", "u3final", "fedproto", "fedgh", "fedtgp"]
    print(f"{'alpha':>8s} " + " ".join(f"{METHOD[m]:>18s}" for m in order) +
          f" {'GFL-Ind':>10s}")
    for a in ["0.1", "0.3", "1.0", "10.0", "1000.0"]:
        row = {m: seeds(f"ec_a{a}_{m}_s{{s}}") for m in order}
        d = paired(f"ec_a{a}_u3final_s{{s}}", f"ec_a{a}_local_s{{s}}")
        print(f"{a:>8s} " + " ".join(f"{plain(row[m], 3):>18s}" for m in order) +
              f" {np.mean(d):>+10.4f}")


def block_grid():
    """E-D: the AH x DH grid -- the break-even evidence."""
    print("\n### TABLE: AH x DH grid (E-D + E-A alpha=1000 row) ###")
    print(f"{'roster':>6s} {'AH':>7s} {'alpha':>8s} {'Individual':>18s} "
          f"{'GL':>18s} {'GFL':>18s} {'GFL-Ind':>10s}")
    grid = {}
    for D, E in ED_ALIAS.items():
        ah = EA[E][1]
        for a in ["0.1", "1.0", "1000.0"]:
            cell = f"ea_{E}" if a == "1000.0" else f"ed_{D}_a{a}"
            d = paired(f"{cell}_u3final_s{{s}}", f"{cell}_local_s{{s}}")
            grid[(D, a)] = np.mean(d)
            print(f"{D:>6s} {ah:>7.4f} {a:>8s} "
                  f"{plain(seeds(f'{cell}_local_s{{s}}'), 3):>18s} "
                  f"{plain(seeds(f'{cell}_nofed_s{{s}}'), 3):>18s} "
                  f"{plain(seeds(f'{cell}_u3final_s{{s}}'), 3):>18s} "
                  f"{np.mean(d):>+10.4f}")
    mono = all(grid[(D, "0.1")] < grid[(D, "1.0")] < grid[(D, "1000.0")]
               for D in ED_ALIAS)
    print(f"  gain increases with alpha at ALL three AH levels: {mono}")
    print("  LaTeX rows (GFL - Individual):")
    for D, E in ED_ALIAS.items():
        print(f"    {EA[E][0]} & {EA[E][1]:.2f} & " + " & ".join(
            f"${grid[(D, a)]:+.3f}$" for a in ["0.1", "1.0", "1000.0"]) + r" \\")


def block_probe():
    """Gradient probe over the E-A axis (needs zeta_probe.json per run)."""
    print("\n### TABLE: gradient probe over the architecture axis ###")
    print(f"{'mix':>28s} {'AH':>7s} {'pair cos':>16s} {'zeta_arch':>16s} "
          f"{'zeta_data':>16s}")
    for r, (lab, ah, nf) in EA.items():
        pr = []
        for s in SEEDS:
            p = RUNS / f"ea_{r}_u3final_s{s}" / "zeta_probe.json"
            if p.exists():
                pr.append(json.loads(p.read_text()))
        if not pr:
            print(f"{lab:>28s} {ah:>7.4f} {'-- not yet probed --':>16s}")
            continue
        cos = [z["mean_pairwise_cos"] for z in pr]
        za = [z["zeta_arch"] for z in pr]
        zd = [z["zeta_data_mean"] for z in pr]
        print(f"{lab:>28s} {ah:>7.4f} {plain(cos, 3):>16s} "
              f"{plain(za, 3):>16s} {plain(zd, 3):>16s}")


def block_main():
    """Three imaging types."""
    print("\n### TABLE: three medical imaging types ###")
    rows = [("PathMNIST (alpha=0.3)", "fair_{m}_pathmnist_a0.3_s{s}",
             "accuracy", "fair_centralized_pathmnist_a0.3_s{s}"),
            ("HAM10000 (alpha=1.0)", "fair_{m}_ham10000_a1.0_bal_s{s}",
             "macro_f1", "fair_centralized_ham10000_a1.0_bal_s{s}"),
            ("MIMIC-CXR (alpha=1.0)", "mimic_{m}_a1.0_bal_s{s}",
             "macro_f1", "mimic_centralized_a1.0_bal_s{s}")]
    for lab, fmt, met, cf in rows:
        cells = {m: seeds(fmt.replace("{m}", m), met)
                 for m in ["local", "nofed", "u3final", "fedproto"]}
        cen = seeds(cf, met)
        print(f"{lab:>24s} " + " ".join(
            f"{METHOD[m]}={plain(cells[m], 3)}" for m in cells) +
            f" Cent={plain(cen, 3)}")
        print(f"{'':>24s} LaTeX: " + " & ".join(
            [tex(cells[m]) for m in ["local", "nofed", "u3final"]] +
            [f"${np.mean(cen):.3f}$"]))


def block_wins():
    """How often each method beats Individual, over every completed cell."""
    print("\n### WIN COUNTS over the full campaign ###")
    cells = ([f"ea_{r}" for r in EA] + [f"eb_{n}" for n in EB] +
             [f"ec_a{a}" for a in ["0.1", "0.3", "1.0", "10.0", "1000.0"]] +
             [f"ed_{d}_a{a}" for d in ED_ALIAS for a in ["0.1", "1.0"]])
    ms = ["u3final", "nofed", "fedproto", "fedgh", "fedtgp"]
    n = 0
    w = {m: 0 for m in ms}
    for c in cells:
        base = seeds(f"{c}_local_s{{s}}")
        row = {m: seeds(f"{c}_{m}_s{{s}}") for m in ms}
        if len(base) < 3 or any(len(v) < 3 for v in row.values()):
            print(f"  incomplete: {c}")
            continue
        n += 1
        for m in ms:
            w[m] += np.mean(row[m]) > np.mean(base)
    print(f"  complete cells: {n}/{len(cells)}")
    for m in ms:
        print(f"    {METHOD[m]:>10s} beats Individual in {w[m]:>2d}/{n}")
    # near-IID subset (alpha=1000): the regime the framework targets
    iid = [f"ea_{r}" for r in EA] + [f"eb_{x}" for x in EB] + ["ec_a1000.0"]
    n2 = 0
    w2 = {m: 0 for m in ms}
    for c in iid:
        base = seeds(f"{c}_local_s{{s}}")
        row = {m: seeds(f"{c}_{m}_s{{s}}") for m in ms}
        if len(base) < 3 or any(len(v) < 3 for v in row.values()):
            continue
        n2 += 1
        for m in ms:
            w2[m] += np.mean(row[m]) > np.mean(base)
    print(f"  -- comparable-data subset (alpha=1000): {n2} cells")
    for m in ms:
        print(f"    {METHOD[m]:>10s} beats Individual in {w2[m]:>2d}/{n2}")
    # head to head
    print("  -- GFL head-to-head, seed-averaged per cell --")
    for m in BENCH + ["nofed"]:
        n3 = w3 = 0
        for c in cells:
            a, b = seeds(f"{c}_u3final_s{{s}}"), seeds(f"{c}_{m}_s{{s}}")
            if len(a) < 3 or len(b) < 3:
                continue
            n3 += 1
            w3 += np.mean(a) > np.mean(b)
        print(f"    GFL beats {METHOD[m]:>9s} in {w3:>2d}/{n3}")
    # per-seed granularity for the architecture axis (the headline claim)
    tot = win = 0
    for r in EA:
        for s in SEEDS:
            x = client_mean(f"ea_{r}_u3final_s{s}")
            y = client_mean(f"ea_{r}_local_s{s}")
            if x is None or y is None:
                continue
            tot += 1
            win += x > y
    print(f"  -- E-A per (mix, seed): GFL > Individual in {win}/{tot}")


def block_gates():
    """The learned gate values alpha_k, quoted in the theory subsection."""
    print("\n### GATE VALUES (alpha_k) ###")
    import torch
    for r in ["E0", "E5"]:
        for s in [42]:
            d = RUNS / f"ea_{r}_u3final_s{s}" / "fed_final"
            vals = []
            for k in range(5):
                p = d / f"client_{k}" / "snapshot.pt"
                if not p.exists():
                    continue
                snap = torch.load(p, map_location="cpu", weights_only=True)
                a = snap.get("film", {})
                g = [v.abs().mean().item() for kk, v in a.items()
                     if "alpha" in kk or "gate" in kk]
                vals.append(np.mean(g) if g else None)
            print(f"  ea_{r}_s{s}: {vals}")


def audit():
    """Old (public_size=4500) vs new (public_size=0) protocol, side by side."""
    print("\n### PROTOCOL AUDIT: old runs vs new campaign ###")
    print("alpha |          old (public=4500)          |        new ec_* (public=0)")
    for a in ["0.1", "0.3", "1.0", "10.0"]:
        o = paired(f"u3final_a{a}_s{{s}}", f"localv2_a{a}_s{{s}}", final=True)
        nw = paired(f"ec_a{a}_u3final_s{{s}}", f"ec_a{a}_local_s{{s}}")
        print(f"{a:>5s} | GFL-Ind {np.mean(o):+.4f} (n={len(o)}) "
              f"| GFL-Ind {np.mean(nw):+.4f} (n={len(nw)})")
    print("  old zeta probe (u3e3d*, public=4500):")
    for d, nf in [("d1", 1), ("d2", 2), ("d3", 3), ("d5", 5)]:
        pr = [json.loads((RUNS / f"u3e3{d}_a1000_s{s}" /
                          "zeta_probe.json").read_text()) for s in SEEDS]
        print(f"    families={nf}: cos={np.mean([p['mean_pairwise_cos'] for p in pr]):+.4f} "
              f"zeta_arch={np.mean([p['zeta_arch'] for p in pr]):.4f}")


BLOCKS = {"arch": block_arch, "clients": block_clients, "alpha": block_alpha,
          "grid": block_grid, "probe": block_probe, "main": block_main,
          "wins": block_wins, "gates": block_gates}

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--audit" in args:
        audit()
        args = [a for a in args if a != "--audit"]
    for b in (args or list(BLOCKS)):
        if b in BLOCKS:
            BLOCKS[b]()
