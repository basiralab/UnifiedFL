"""Dump every finished run under the given roots into one compact JSON (for plots and reports).

Usage: python experiments/nmi_export.py <out.json> <runs_root>/pilot <runs_root>/smoke ...
Per run: meta fields, per-client metrics (best round and final), interventions, cluster history.
"""
import glob
import json
import os
import re
import sys

KEYS = ("accuracy", "macro_f1", "macro_auc", "macro_precision", "macro_recall")


def pick(m):
    return {k: m[k] for k in KEYS if k in m}


def run(d):
    s = json.load(open(os.path.join(d, "results", "summary.json")))
    out = {k: v for k, v in s.items() if k != "clients"}
    out["clients"] = {}
    for cid, c in s["clients"].items():
        out["clients"][cid] = {"family": c["family"], "n_train": c.get("n_train"), "best_round": c.get("best_round"),
                               "test": pick(c["test"]), "global_test": pick(c["global_test"]),
                               "final": {k: pick(v) for k, v in c.get("final", {}).items()}}
    p = os.path.join(d, "results", "interventions.json")
    if os.path.exists(p):
        out["interventions"] = {cid: {k: (pick(v["global_test"]) if isinstance(v, dict) and "global_test" in v else v)
                                      for k, v in x.items()} for cid, x in json.load(open(p)).items()}
    log = os.path.join(d, "run.log")
    if os.path.exists(log):
        out["clusters"] = [[int(r), c] for r, c in re.findall(r"round\s+(\d+)/\d+ .*clusters=(\[.*\])", open(log).read())]
    tl = os.path.join(d, "training_log.json")
    if os.path.exists(tl):                       # update clustering: partition, ARI vs architecture, cosines
        out["reclusters"] = [{k: x[k] for k in ("round", "clusters", "ari_vs_arch", "update_cos") if k in x}
                             for x in json.load(open(tl)) if "update_clusters" in x or "ari_vs_arch" in x and x["round"] % 20 == 0]
    return out


def finished(d):
    """summary.json is written before the intervention tests; a run is complete once run.log ends
    with the final DONE (train_nmi) or 'done ->' (train_baselines) line."""
    try:
        last = open(os.path.join(d, "run.log")).read().rstrip().splitlines()[-1]
    except (OSError, IndexError):
        return False
    return last.startswith(("DONE ", "done -> "))


def main():
    res = {}
    for root in sys.argv[2:]:
        for d in sorted(glob.glob(os.path.join(root, "*"))):
            if os.path.exists(os.path.join(d, "results", "summary.json")) and finished(d):
                res[f"{os.path.basename(root)}/{os.path.basename(d)}"] = run(d)
    json.dump(res, open(sys.argv[1], "w"))
    print(len(res), "runs ->", sys.argv[1])


if __name__ == "__main__":
    main()
