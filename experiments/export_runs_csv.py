"""One row per run, client, snapshot and test set, the only source of numbers for the paper.

A run counts only if run.log ends with the final line of the trainer and summary.json parses; every other run with a
directory is listed in the skipped file with the reason. seen_f1 and unseen_f1 average the F1 of the classes the client
has or lacks training images of (from the split's f<fold>_held_c<k>); own_domain_f1 averages the classes of the client's
domain in a multi-dataset federation. proxy_f1 is the proxy of v2p alone on the global test. own_f1 averages, on the
client's own test only, the F1 of the classes present in that test; macro_f1 also counts predicted classes that are absent
from it, as zeros. own_f1 stays empty when the split or the labels of the run cannot be matched to its test.
FedProto and FedTGP also get an arm <arm>_pi: inference by distance to the global prototypes, as their papers do; clients
whose selected round came before any prototype existed keep the head's result there (column pi_fallback = 1).

Usage on a cluster: python experiments/export_runs_csv.py <root> <out.csv> <run dir name> ...   e.g. skew cohort grid mrl oracle
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

COLS = ["study", "setting", "arm", "fold", "client", "family", "snapshot", "test_set", "macro_f1", "accuracy", "seen_f1",
        "unseen_f1", "own_domain_f1", "proxy_f1", "best_round", "n_train", "pi_fallback", "own_f1"]


def finished(d):
    try:
        with open(os.path.join(d, "run.log")) as f:
            return f.read().rstrip().splitlines()[-1].startswith(("DONE ", "done -> "))
    except (OSError, IndexError):
        return False


def find_split(root, path, cache):
    name = os.path.basename(path)
    if name not in cache:
        for sub in ("splits", "multidomain"):
            p = os.path.join(root, "data", sub, name)
            if os.path.exists(p):
                z = np.load(p)
                cache[name] = {k: z[k] for k in z.files if "_held_c" in k or "_noniid_test_c" in k or k in ("client_domain", "class_domain")}
                break
        else:
            cache[name] = {}
    return cache[name]


def find_test_labels(root, path, cache):
    """Test labels of a run's npz; its config holds the path on the cluster that ran it, so only the part after /data/ counts."""
    rel = path.replace("\\", "/").rpartition("/data/")[2]
    if rel not in cache:
        p = os.path.join(root, "data", rel)
        cache[rel] = np.load(p)["test_labels"].ravel().astype(np.int64) if rel and os.path.exists(p) else None
    return cache[rel]


def own_classes(labels, split, fold, k, n):
    """Classes in client k's own test, or None if the split does not give a test of the n images the run evaluated."""
    idx = split.get(f"f{fold}_noniid_test_c{k}")
    if labels is None or idx is None or len(idx) != n:
        return None
    return np.unique(labels[idx]).tolist()


def mean_of(per_class, classes):
    vals = [per_class[c] for c in classes if c < len(per_class) and per_class[c] is not None]
    return float(np.mean(vals)) if vals else ""


def main():
    root, out = sys.argv[1], sys.argv[2]
    rows, skipped, cache, label_cache = [], [], {}, {}
    for study in sys.argv[3:]:
        for d in sorted(glob.glob(os.path.join(root, "runs", study, "*"))):
            name = os.path.basename(d)
            m = re.match(r"(.+)_f(\d)$", name)
            if not m:
                skipped.append((study, name, "name"))
                continue
            if not finished(d):
                skipped.append((study, name, "not finished"))
                continue
            try:
                s = json.load(open(os.path.join(d, "results", "summary.json")))
                cfg = json.load(open(os.path.join(d, "config.json")))
            except (OSError, ValueError) as e:
                skipped.append((study, name, f"unreadable: {e}"))
                continue
            stem, fold = m.group(1), int(m.group(2))
            setting, arm = split_name(stem)
            arm = "oracle_train" if arm == "v2d_r_pool" else arm
            split = find_split(root, cfg.get("splits") or "", cache)
            labels = find_test_labels(root, cfg.get("npz") or "", label_cache)
            proxy = {}
            for fn in ("proxy_eval.json",):      # FedMRL's global head reads the client's projector: not a network alone
                p = os.path.join(d, "results", fn)
                if os.path.exists(p):
                    proxy = json.load(open(p))
                    break
            for cid, c in s["clients"].items():
                k = int(cid)
                for snapshot, block, variant in [(sn, b, v) for sn, b in (("best", c), ("final", c.get("final", {})))
                                                 for v in (("", "_pi") if arm in ("fedproto", "fedtgp") else ("",))]:
                    for test_set in ("global_test", "test"):
                        r = block.get(test_set + "_proto") if variant else block.get(test_set)
                        fallback = 0
                        if variant and not r:
                            r, fallback = block.get(test_set), 1
                        if not r:
                            continue
                        pc = r.get("per_class_f1")
                        seen = unseen = own = ""
                        if pc and f"f{fold}_held_c{k}" in split:
                            held = set(split[f"f{fold}_held_c{k}"].tolist())
                            seen = mean_of(pc, [i for i in range(len(pc)) if i in held])
                            unseen = mean_of(pc, [i for i in range(len(pc)) if i not in held])
                            if "client_domain" in split:
                                dom = split["client_domain"][k]
                                own = mean_of(pc, np.flatnonzero(split["class_domain"] == dom).tolist())
                        px = proxy.get(cid, {}).get("macro_f1", "") if snapshot == "final" and test_set == "global_test" else ""
                        own_f1 = ""
                        if pc and test_set == "test":
                            present = own_classes(labels, split, fold, k, r.get("n", -1))
                            own_f1 = mean_of(pc, present) if present else ""
                        rows.append([study, setting, arm + variant, fold, k, c.get("family", ""), snapshot, test_set, r["macro_f1"],
                                     r.get("accuracy", ""), seen, unseen, own, px, c.get("best_round", ""), c.get("n_train", ""), fallback, own_f1])
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)
    with open(out + ".skipped", "w") as f:
        f.writelines(f"{a}/{b}: {r}\n" for a, b, r in skipped)
    print(len(rows), "rows,", len({tuple(r[:4]) for r in rows}), "runs,", len(skipped), "skipped ->", out)
    blank = {r[1] for r in rows if r[7] == "test" and r[-1] == ""}
    print("own_f1 empty in settings:", sorted(blank) or "none")


ARMS = ("v2pg_nocond", "v2pg_staticcode", "v2pg_onegroup", "v2pg_randomgroups", "v2pg_frozen", "v2pg_noedge", "v2pg_nofed", "v2pg_nophi", "v2pg_noprox", "v2pg","v2p_frozen", "v2p_noedge", "v2pj_ng", "oracle_init_shared", "oracle_frozen", "oracle_init", "v2d_r_pool", "v2p_nofed", "v2p_nophi", "v2p_noprox", "v2s_r_nofed", "v2s_r_nophi", "v2s_r_noprox", "v2s_r","gfl_static_fedavg", "fedavg_si", "fedavg_full", "fedproto", "fedtgp", "fedgh", "fedmrl", "indiv", "centralized", "v2p_r_noprox",
        "v2p_r_nophi", "v2p_r_nofed", "v2p_r_frozen", "v2p_r_noedge", "v2p_r_within", "v2d_r_within", "v2p_r", "v2d_r_nofed",
        "v2d_r", "v2p", "v2e_nofed", "v2e", "v2d_nofed", "v2d_frozen", "v2d_noedge", "v2d", "ufl_nofed", "ufl_frozen",
        "ufl_noedge", "unifiedfl")


def split_name(stem):
    """setting_arm -> (setting, arm); the longest known arm name at the end wins."""
    for arm in sorted(ARMS, key=len, reverse=True):
        if stem.endswith("_" + arm):
            return stem[:-len(arm) - 1], arm
    return stem.rsplit("_", 1)[0], stem.rsplit("_", 1)[1]


if __name__ == "__main__":
    main()
