"""Summarize NMI runs: per-arm metrics, paired tests against a reference arm, interventions.

Run names must look like <prefix>_<arm>_f<fold>. Usage:
  python experiments/nmi_report.py runs/pilot path --ref indiv
Pairs are (fold, client): the same client architecture and data shard in both arms.
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np


def load(root, prefix):
    runs = defaultdict(dict)       # arm -> fold -> summary
    iv = defaultdict(dict)
    for d in sorted(glob.glob(os.path.join(root, f"{prefix}_*_f*"))):
        m = re.match(rf"{prefix}_(.+)_f(\d+)$", os.path.basename(d))
        s = os.path.join(d, "results", "summary.json")
        if not m or not os.path.exists(s):
            continue
        arm, fold = m.group(1), int(m.group(2))
        runs[arm][fold] = json.load(open(s))
        p = os.path.join(d, "results", "interventions.json")
        if os.path.exists(p):
            iv[arm][fold] = json.load(open(p))
    return runs, iv


def vec(summ, split, metric):
    out = {}
    for fold, s in summ.items():
        for cid, c in s["clients"].items():
            out[(fold, int(cid))] = c[split][metric]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("prefix")
    ap.add_argument("--ref", default="indiv")
    ap.add_argument("--metric", default="macro_f1")
    a = ap.parse_args()
    from scipy.stats import ttest_rel, wilcoxon
    runs, iv = load(a.root, a.prefix)
    arms = sorted(runs, key=lambda k: (k != a.ref, k))
    for split in ("global_test", "test"):
        print(f"\n== {split} {a.metric} (mean over clients, then mean +- sd over folds; paired vs {a.ref})")
        ref = vec(runs[a.ref], split, a.metric) if a.ref in runs else {}
        for arm in arms:
            v = vec(runs[arm], split, a.metric)
            per_fold = [np.mean([x for (f, _), x in v.items() if f == fold]) for fold in sorted(runs[arm])]
            line = f"{arm:22s} {np.mean(per_fold):.4f} +- {np.std(per_fold):.4f} (folds={len(per_fold)})"
            keys = sorted(set(v) & set(ref))
            if arm != a.ref and len(keys) > 2:
                d = np.array([v[k] - ref[k] for k in keys])
                t = ttest_rel([v[k] for k in keys], [ref[k] for k in keys])
                w = wilcoxon(d) if np.any(d != 0) else None
                line += (f"  delta {d.mean():+.4f}  wins {int((d > 0).sum())}/{len(d)}  "
                         f"t-test p={t.pvalue:.3g}  wilcoxon p={w.pvalue if w else float('nan'):.3g}")
            print(line)
    print("\n== per-client global-test macro-F1 (mean over folds)")
    fams = None
    for arm in arms:
        v = vec(runs[arm], "global_test", a.metric)
        ids = sorted({c for _, c in v})
        if fams is None:
            s0 = next(iter(runs[arm].values()))
            fams = [s0["clients"][str(i)]["family"] for i in ids]
            print(" " * 23 + " ".join(f"{f:>8s}" for f in fams))
        print(f"{arm:22s} " + " ".join(f"{np.mean([v[(f, i)] for f in runs[arm] if (f, i) in v]):8.4f}" for i in ids))
    if iv:
        print("\n== interventions: global-test macro-F1 change vs no intervention (mean over clients and folds)")
        for arm in sorted(iv):
            acc = defaultdict(list)
            alpha = []
            for fold, r in iv[arm].items():
                for cid, x in r.items():
                    base = x["none"]["global_test"]["macro_f1"]
                    for k in ("film_off", "z_zero", "phi_global", "phi_swap", "dyn_mean", "dyn_shuffle"):
                        if k in x:
                            acc[k].append(x[k]["global_test"]["macro_f1"] - base)
                    alpha.append(x["alpha_abs_mean"])
            print(f"{arm:22s} |alpha|={np.mean(alpha):.4f} " + " ".join(
                f"{k}={np.mean(v):+.4f}({int((np.array(v) < 0).sum())}/{len(v)} hurt)" for k, v in acc.items()))


if __name__ == "__main__":
    main()
