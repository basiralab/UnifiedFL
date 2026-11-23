"""Aggregate run results into method x client tables (mean +/- std over seeds).

Scans runs/<method>_a<alpha>_s<seed>/results/summary.json and prints, for each
metric and test split, a table: rows = clients (+ MEAN), columns = methods.
With >1 seed per (method, alpha), cells show mean +/- std.

Usage:
    python experiments/aggregate_results.py [--alpha 0.3] [--split global_test]
        [--metric accuracy] [--runs-dir runs] [--markdown]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

METHOD_ORDER = ["local", "nofed", "unified", "fedproto", "fedmd", "centralized"]


def collect(runs_dir: Path, alpha: str):
    """-> {method: {seed: summary}}, {client_id: family}, {client_id: n_train}"""
    out: dict = defaultdict(dict)
    fams: dict = {}
    ns: dict = {}
    pat = re.compile(rf"^(\w+)_a{re.escape(alpha)}_s(\d+)$")
    for d in sorted(runs_dir.iterdir()):
        m = pat.match(d.name)
        sj = d / "results" / "summary.json"
        if not m or not sj.exists():
            continue
        method, seed = m.group(1), int(m.group(2))
        s = json.loads(sj.read_text())
        out[method][seed] = s
        for cid, c in s["clients"].items():
            fams[cid] = c["family"]
            ns.setdefault(cid, c["n_train"])
    return out, fams, ns


def cell(vals):
    if not vals:
        return "--"
    if len(vals) == 1:
        return f"{vals[0]:.4f}"
    return f"{np.mean(vals):.4f}±{np.std(vals):.4f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--alpha", default="0.3")
    p.add_argument("--split", default="global_test",
                   choices=["global_test", "test",
                            "global_test_proto", "test_proto"])
    p.add_argument("--metric", default="accuracy",
                   choices=["accuracy", "macro_f1", "macro_auc"])
    p.add_argument("--snapshot", default="best", choices=["best", "final"],
                   help="'final' reads the last-round snapshot metrics "
                        "(present only on runs evaluated with the dual-eval code)")
    p.add_argument("--markdown", action="store_true")
    p.add_argument("--paired", metavar="BASE",
                   help="report per-seed paired deltas (method - BASE) instead "
                        "of absolute values; same-seed runs share partitions, "
                        "so this removes partition-draw variance")
    args = p.parse_args()

    data, fams, ns = collect(Path(args.runs_dir), args.alpha)
    methods = [m for m in METHOD_ORDER if m in data] + \
              [m for m in sorted(data) if m not in METHOD_ORDER]
    if not methods:
        print(f"no completed runs found for alpha={args.alpha}")
        return

    seeds = {m: sorted(data[m]) for m in methods}
    print(f"# alpha={args.alpha}  split={args.split}  metric={args.metric}")
    print("# seeds per method: " +
          ", ".join(f"{m}:{seeds[m]}" for m in methods))

    def get(summary, cid):
        c = summary["clients"][cid]
        if args.snapshot == "final":
            c = c.get("final")
            if c is None:
                return None
        sec = c.get(args.split)
        return None if sec is None else sec[args.metric]

    # value(method, seed, cid) -> metric, or paired delta vs the base method.
    if args.paired:
        base = args.paired
        assert base in data, f"paired base '{base}' has no completed runs"
        methods = [m for m in methods if m != base]
        print(f"# paired deltas vs {base} (same-seed partitions)")

        def value(m, s, cid):
            if s not in data[base]:
                return None
            a, b = get(data[m][s], cid), get(data[base][s], cid)
            return None if a is None or b is None else a - b
    else:
        def value(m, s, cid):
            return get(data[m][s], cid)

    sep = " | " if args.markdown else "  "
    header = ["client(n_train)"] + methods
    rows = []
    for cid in sorted(fams):
        row = [f"c{cid} {fams[cid]}({ns[cid]})"]
        for m in methods:
            vals = [v for s in seeds[m] if (v := value(m, s, cid)) is not None]
            row.append(cell(vals))
        rows.append(row)
    mean_row = ["MEAN"]
    for m in methods:
        per_seed = []
        for s in seeds[m]:
            vs = [value(m, s, c) for c in fams]
            if all(v is not None for v in vs):
                per_seed.append(np.mean(vs))
        mean_row.append(cell(per_seed))
    rows.append(mean_row)

    widths = [max(len(r[i]) for r in [header] + rows) for i in range(len(header))]
    def fmt(r):
        line = sep.join(x.ljust(w) for x, w in zip(r, widths))
        return ("| " + line + " |") if args.markdown else line
    print(fmt(header))
    if args.markdown:
        print("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    for r in rows:
        print(fmt(r))


if __name__ == "__main__":
    main()
