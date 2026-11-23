"""One row per evaluation, client, source and variant of the own-class evaluation (runs/ownclass/*/results/own_class_eval.json): the fed_best
snapshot on the client's own test. source: client, prototype (FedProto, FedTGP), proxy (v2p), global_head (FedMRL). variant: standard, or
masked to the classes the client has training images of. No training. Same split_name as the run export. macro_f1 also counts predicted classes
absent from the client's test, as zeros; own_f1 averages only the classes present in that test, as in the run export (empty when the source run's config cannot be found).

Usage on a cluster: python experiments/export_ownclass_csv.py <root> <out.csv> [run dir name, default ownclass]
"""
import csv
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_runs_csv import find_split, find_test_labels, mean_of, own_classes, split_name

COLS = ["setting", "arm", "fold", "client", "source", "variant", "macro_f1", "accuracy", "n_test", "n_held", "own_f1"]
STUDIES = ("skew2", "skew", "mrl", "cohort", "grid")      # where the evaluated run lives, in the order the plans prefer


def source_config(root, name):
    for study in STUDIES:
        p = os.path.join(root, "runs", study, name, "config.json")
        if os.path.exists(p):
            return json.load(open(p))
    return {}


def main():
    root, out = sys.argv[1], sys.argv[2]
    n = skipped = 0
    cache, label_cache = {}, {}
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for d in sorted(glob.glob(os.path.join(root, "runs", sys.argv[3] if len(sys.argv) > 3 else "ownclass", "*"))):
            m = re.match(r"(.+)_f(\d)$", os.path.basename(d))
            p = os.path.join(d, "results", "own_class_eval.json")
            if not m or not os.path.exists(p):
                skipped += 1
                continue
            setting, arm = split_name(m.group(1))
            n += 1
            cfg = source_config(root, os.path.basename(d))
            split = find_split(root, cfg.get("splits") or "", cache)
            labels = find_test_labels(root, cfg.get("npz") or "", label_cache)
            for cid, entry in json.load(open(p)).items():
                if entry is None:              # no snapshot for this client
                    continue
                present = own_classes(labels, split, int(m.group(2)), int(cid), entry["n_test"])
                for source in ("client", "prototype", "proxy", "global_head"):
                    for variant, r in entry.get(source, {}).items():
                        own = mean_of(r["per_class_f1"], present) if present else ""
                        w.writerow([setting, arm, m.group(2), cid, source, variant, r["macro_f1"], r["accuracy"], entry["n_test"], entry["n_held"], own])
    print(n, "evaluations,", skipped, "without results ->", out)


if __name__ == "__main__":
    main()
