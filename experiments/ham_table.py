"""HAM10000 results + equity tables (binary malignant/benign, alpha=0.3).

main:   per-method global-test accuracy / macro-F1 / macro-AUC (head; final
        snapshot, mean over clients then seeds) and prototype-distance inference
        where present. Paired Delta vs local for the headline column.
equity: malignant sensitivity (recall of the malignant class) stratified by sex,
        head vs prototype inference, plus the male-female gap. This is the angle
        PathMNIST cannot tell (no protected attribute). Metrics come straight
        from `global_test_by_sex` / `global_test_proto_by_sex` in each summary.

Usage:
    python experiments/ham_table.py main [alpha]
    python experiments/ham_table.py equity [alpha]

alpha defaults to 1.0. Note alpha=0.3 (the PathMNIST operating point) is broken
for this BINARY task: 9/15 client shards end up >95% one class, so every head
collapses to a constant predictor. Binary needs a higher alpha than 9-class
PathMNIST for equivalent per-client label diversity.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RUNS = Path("runs")
SEEDS = [42, 43, 44]
METHODS = ["local", "nofed", "u3final", "centralized", "fedproto", "fedmd"]
PROTO_METHODS = {"u3final", "fedproto"}   # emit a prototype channel
ALPHA = "1.0"
PREFIX = "ham"     # "hambal" = Tier-1 balanced-softmax campaign


def _summary(method, seed):
    p = RUNS / f"{PREFIX}_{method}_a{ALPHA}_s{seed}" / "results" / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def _client_final(d, key):
    """List of per-client `final` sub-dicts under `key`, or None if any missing."""
    vals = []
    for k in range(len(d["clients"])):
        c = d["clients"][str(k)].get("final", {}).get(key)
        if c is None:
            return None
        vals.append(c)
    return vals


def _metric_mean(method, seed, metric, key="global_test"):
    """Mean across clients of one scalar metric for one run."""
    d = _summary(method, seed)
    if d is None:
        return None
    cs = _client_final(d, key)
    if cs is None:
        return None
    return float(np.mean([c[metric] for c in cs]))


def _over_seeds(method, metric, key="global_test"):
    xs = [_metric_mean(method, s, metric, key) for s in SEEDS]
    xs = [x for x in xs if x is not None]
    return xs


def main():
    print("HAM10000 — global-test (head; final snapshot; mean over clients, "
          "then over seeds)\n")
    print(f"{'method':>12s} | {'acc':>13s} | {'macro-F1':>13s} | {'macro-AUC':>13s} | "
          f"{'proto F1':>13s} | {'FUSED F1':>13s}")
    loc_acc = _over_seeds("local", "accuracy")
    loc_mean = np.mean(loc_acc) if loc_acc else None
    for m in METHODS:
        cells = []
        for metric in ("accuracy", "macro_f1", "macro_auc"):
            xs = _over_seeds(m, metric)
            cells.append(f"{np.mean(xs):.3f}±{np.std(xs):.3f}" if xs else "--")
        # paired delta vs local on accuracy, annotated on the head-acc cell
        if m != "local" and loc_mean is not None and _over_seeds(m, "accuracy"):
            d = np.mean(_over_seeds(m, "accuracy")) - loc_mean
            cells[0] += f" ({d:+.3f})"
        pcells = []
        for key in ("global_test_proto", "global_test_fused"):
            xs = _over_seeds(m, "macro_f1", key=key) if m in PROTO_METHODS else []
            pcells.append(f"{np.mean(xs):.3f}±{np.std(xs):.3f}" if xs else "--")
        print(f"{m:>12s} | {cells[0]:>13s} | {cells[1]:>13s} | {cells[2]:>13s} | "
              f"{pcells[0]:>13s} | {pcells[1]:>13s}")
    print("\n(Head shows whether conditioning helps on real dermatoscopy; the proto\n"
          " columns show missing-support recovery on the malignant minority class.)")


def _sex_recall(method, seed, key):
    """(female_recall, male_recall, |gap|) averaged over clients for one run."""
    d = _summary(method, seed)
    if d is None:
        return None
    fr, mr, gp = [], [], []
    for k in range(len(d["clients"])):
        bs = d["clients"][str(k)].get("final", {}).get(key)
        if bs is None or bs.get("female") is None or bs.get("male") is None:
            return None
        fr.append(bs["female"]["pos_recall"])
        mr.append(bs["male"]["pos_recall"])
        gp.append(bs.get("pos_recall_gap", abs(bs["male"]["pos_recall"]
                                               - bs["female"]["pos_recall"])))
    return float(np.nanmean(fr)), float(np.nanmean(mr)), float(np.nanmean(gp))


def equity():
    print("HAM10000 — malignant sensitivity (recall) by sex, mean over clients "
          "then seeds\n")
    print(f"{'method':>12s} | {'chan':>5s} | {'female':>7s} | {'male':>7s} | "
          f"{'|gap|':>7s}")
    for m in METHODS:
        rows = [("head", "global_test_by_sex")]
        if m in PROTO_METHODS:
            rows.append(("proto", "global_test_proto_by_sex"))
            rows.append(("fused", "global_test_fused_by_sex"))
        for chan, key in rows:
            vals = [_sex_recall(m, s, key) for s in SEEDS]
            vals = [v for v in vals if v is not None]
            if not vals:
                print(f"{m:>12s} | {chan:>5s} | {'--':>7s} | {'--':>7s} | {'--':>7s}")
                continue
            f = np.mean([v[0] for v in vals])
            ma = np.mean([v[1] for v in vals])
            g = np.mean([v[2] for v in vals])
            print(f"{m:>12s} | {chan:>5s} | {f:>7.3f} | {ma:>7.3f} | {g:>7.3f}")
    print("\n(Sensitivity gap between sexes = the equity signal. Compare head vs\n"
          " proto: does prototype inference lift malignant recall AND narrow the\n"
          " sex gap? That is HAM's contribution over PathMNIST.)")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "main"
    if len(sys.argv) > 2:
        ALPHA = sys.argv[2]
    if len(sys.argv) > 3:
        PREFIX = sys.argv[3]
    print(f"[alpha={ALPHA} prefix={PREFIX}]")
    {"main": main, "equity": equity}[mode]()
