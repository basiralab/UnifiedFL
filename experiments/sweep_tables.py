"""E2 (Dirichlet) + E3 (roster-diversity) sweep tables and the zeta traces.

E2: for each alpha, paired Delta(method - local) over shared-seed partitions,
    final-snapshot global accuracy (head; and proto-inference where present).
E3: for each diversity level, unified gain over local + the measured zeta_arch
    (per-round update dispersion and pairwise cosine of the shared-GAT updates).

Usage:
    python experiments/sweep_tables.py e2
    python experiments/sweep_tables.py e3
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RUNS = Path("runs")
SEEDS = [42, 43, 44]


def final_mean(name, alpha, s, proto=False):
    p = RUNS / f"{name}_a{alpha}_s{s}" / "results" / "summary.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    key = "global_test_proto" if proto else "global_test"
    vals = []
    for k in range(len(d["clients"])):
        c = d["clients"][str(k)].get("final", {}).get(key)
        if c is None:
            return None
        vals.append(c["accuracy"])
    return float(np.mean(vals))


def paired(name, base, alpha, proto=False):
    ds = []
    for s in SEEDS:
        a = final_mean(name, alpha, s, proto)
        b = final_mean(base, alpha, s)
        if a is not None and b is not None:
            ds.append(a - b)
    return ds


def paired_two(a_name, a_proto, b_name, b_proto, alpha):
    """Same-seed delta between two methods (not against local)."""
    ds = []
    for s in SEEDS:
        x = final_mean(a_name, alpha, s, a_proto)
        y = final_mean(b_name, alpha, s, b_proto)
        if x is not None and y is not None:
            ds.append(x - y)
    return ds


def e2():
    alphas = ["0.1", "0.3", "1.0", "10.0"]
    print(f"{'alpha':>6s} | {'local':>7s} | {'u3final head Δ':>15s} | "
          f"{'u3final PI Δ':>14s} | {'fedproto PI Δ':>14s} | {'fedmd Δ':>14s} | "
          f"{'u3final-fedproto (PI)':>21s}")
    for a in alphas:
        loc = [final_mean("localv2", a, s) for s in SEEDS]
        loc = [x for x in loc if x is not None]
        cells = [f"{np.mean(loc):.3f}" if loc else "--"]
        for name, proto in [("u3final", False), ("u3final", True),
                            ("fedprotov2", True), ("fedmdv2", False)]:
            ds = paired(name, "localv2", a, proto)
            cells.append(f"{np.mean(ds):+.3f}±{np.std(ds):.3f}" if ds else "--")
        # the deciding number: conditioner vs plain FedProto, same seed, both PI
        dd = paired_two("u3final", True, "fedprotov2", True, a)
        cells.append(f"{np.mean(dd):+.3f}±{np.std(dd):.3f}" if dd else "--")
        print(f"{a:>6s} | {cells[0]:>7s} | {cells[1]:>15s} | {cells[2]:>14s} | "
              f"{cells[3]:>14s} | {cells[4]:>14s} | {cells[5]:>21s}")
    print("\n(Prop 3: u3final gain should GROW as alpha rises / skew relaxes;\n"
          " fedmd's label-transfer edge should shrink. Zero-gain crossing = break-even.)\n"
          "(LAST COLUMN decides headline-vs-ablation: it is the GNN conditioner's edge\n"
          " over plain FedProto, same seed, both using prototype inference. Negative at\n"
          " every alpha = the conditioner adds nothing and belongs in an ablation.\n"
          " On HAM it was -0.037 (a0.3) and -0.063 (a1.0).)")


def zeta_trace(name, alpha, s):
    p = RUNS / f"{name}_a{alpha}_s{s}" / "training_log.json"
    if not p.exists():
        return None, None
    log = json.loads(p.read_text())
    disp = [r["zeta"]["update_dispersion"] for r in log if "zeta" in r]
    cos = [r["zeta"]["mean_pairwise_cos"] for r in log if "zeta" in r]
    # late-training average (rounds 25+)
    return (float(np.mean(disp[24:])) if len(disp) > 24 else float(np.mean(disp)),
            float(np.mean(cos[24:])) if len(cos) > 24 else float(np.mean(cos)))


def probe(name, alpha, s):
    p = RUNS / f"{name}_a{alpha}_s{s}" / "zeta_probe.json"
    return json.loads(p.read_text()) if p.exists() else None


def e3():
    print(f"{'families':>8s} | {'gain vs local':>16s} | {'zeta_arch (probe)':>17s} | "
          f"{'pair cos (probe)':>16s}")
    for d in ["d1", "d2", "d3", "d5"]:
        nfam = {"d1": 1, "d2": 2, "d3": 3, "d5": 5}[d]
        ds = paired(f"u3e3{d}", f"loce3{d}", 1000)
        gain = f"{np.mean(ds):+.3f}±{np.std(ds):.3f}" if ds else "--"
        za = [probe(f"u3e3{d}", 1000, s) for s in SEEDS]
        za = [z for z in za if z is not None]
        zarch = f"{np.mean([z['zeta_arch'] for z in za]):.3f}" if za else "--"
        zcos = f"{np.mean([z['mean_pairwise_cos'] for z in za]):+.3f}" if za else "--"
        print(f"{nfam:>8d} | {gain:>16s} | {zarch:>17s} | {zcos:>16s}")
    print("\n(Prop 2: zeta_arch RISES and pairwise-cos FALLS as #families grows;\n"
          " gain-vs-local may be floor-limited at near-IID — the probe is the\n"
          " robust deliverable. Run measure_zeta.py on each u3e3* run first.)")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "e2"
    {"e2": e2, "e3": e3}[mode]()
