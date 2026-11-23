"""Summaries and paired tests from the run export (experiments/export_runs_csv.py); the paper's numbers come from these files.
Rules: paired by client and fold; the validation-selected snapshot is primary and the final snapshot is reported next to it; the
no-harm margin only decides the "no harm" wording, and every difference is reported with its one-sided interval whatever the
outcome; Holm correction of the paired t-test p-values within a family (t_p_holm). The paper calls a difference significant when
t_p_holm and the Wilcoxon p-value are both below 0.05. The column "significant" of paired_tests.csv uses the uncorrected t-test
p-value (t_p) and is not used in the paper.

Usage: python experiments/analyze_runs.py <export.csv> [out dir]
Writes: arm_summary.csv, paired_tests.csv, coverage.csv
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

MARGIN = 0.02
METRICS = ("macro_f1", "own_f1", "accuracy", "seen_f1", "unseen_f1", "own_domain_f1")
# (name of the family, comparison arm, reference arm): every comparison the paper uses
COMPARISONS = [
    ("sharing", "v2d", "v2d_nofed"), ("sharing", "v2e", "v2e_nofed"), ("sharing", "v2d_r", "v2d_r_nofed"), ("sharing", "v2p", "v2p_nofed"),
    ("proxy_factorial", "v2p", "v2p_nophi"), ("proxy_factorial", "v2p", "v2p_noprox"),
    ("sharing", "v2p_r", "v2p_r_nofed"), ("sharing", "v2s_r", "v2s_r_nofed"), ("proxy_factorial", "v2s_r", "v2s_r_nophi"),
    ("proxy_factorial", "v2s_r", "v2s_r_noprox"), ("variants", "v2s_r", "v2p_r"), ("variants", "v2s_r", "v2d_r"), ("proxy_factorial", "v2p_r", "v2p_r_nophi"), ("proxy_factorial", "v2p_r", "v2p_r_noprox"),
    ("controls", "v2d", "v2d_frozen"), ("controls", "v2d", "v2d_noedge"), ("controls", "v2p_r", "v2p_r_frozen"),
    ("controls", "v2p_r", "v2p_r_noedge"), ("variants", "v2d_r", "v2d"), ("variants", "v2p_r", "v2d_r"), ("variants", "v2p_r", "v2p"),
    ("variants", "v2e", "v2d"), ("mixing", "v2d_r", "v2d_r_within"), ("mixing", "v2p_r", "v2p_r_within"),
]
# the paper's method, UnifiedFL, is the arm v2pg: it joins every family v2p_r is in, its own ablations beside v2p_r's; v2p (no gate)
# and v2p_r (restricted head) are its variants. The family "baselines" holds the method alone against the baselines; our other arms
# keep their baseline tests in "baselines_variants", so the method's Holm p-values do not depend on them
MAIN = "v2pg"
BASELINES = ("indiv", "fedproto", "fedproto_pi", "fedtgp", "fedtgp_pi", "fedgh", "fedmrl", "gfl_static_fedavg", "fedavg_si")
COMPARISONS += [("sharing", MAIN, MAIN + "_nofed"), ("proxy_factorial", MAIN, MAIN + "_nophi"), ("proxy_factorial", MAIN, MAIN + "_noprox"),
                ("controls", MAIN, MAIN + "_frozen"), ("controls", MAIN, MAIN + "_noedge"), ("variants", MAIN, "v2p"), ("variants", MAIN, "v2p_r")]
COMPARISONS += [("baselines", MAIN, b) for b in BASELINES]
# the grouping controls (one group, random groups): their own family per setting
COMPARISONS += [("grouping", MAIN, MAIN + "_onegroup"), ("grouping", MAIN, MAIN + "_randomgroups")]
COMPARISONS += [("baselines_variants", ours, b) for ours in ("v2d", "v2e", "v2d_r", "v2p", "v2p_r", "v2s_r") for b in BASELINES]
PROXY_ARMS = ("v2p", "v2p_r", MAIN)
# the method's runs on these ten settings come from fusion_export.csv next to the export (study fusion)
FUSION_SETTINGS = {"tiny": "cohort", "tiny30": "cohort", "cls2": "cohort", "mdom": "cohort", "nette": "cohort", "agri3": "cohort", "cifar": "cohort",
                   "pvil_ext_conv4": "grid", "pvil_ext_same_cnn": "grid", "path_med_zoo1": "grid"}
COMPARISONS += [("proxy_alone", a, a + "_proxy") for a in PROXY_ARMS]
# the upper-bound GNN runs (study oracle: a GNN trained on every client's images, then frozen or trained further); their comparators
# come from the label-skew study (testA)
COMPARISONS += [("oracle", a, b) for a in ("oracle_frozen", "oracle_init", "oracle_init_shared") for b in ("v2d_r", "v2d_r_nofed")]
COMPARISONS += [("oracle", "oracle_init", "oracle_frozen"), ("oracle", "oracle_init_shared", "oracle_frozen")]
# the method against the model trained on the pooled data (an upper bound, its own family so the baselines' Holm is unchanged); the
# export holds no pooled classification model, so the pooled-model bound exists for the segmentation clients only
COMPARISONS += [("bounds", MAIN, "oracle_train")]
# the method without the shared network: v2d's runs are v2pg's without --proxy and --proxy-fusion; a family of its own. In the
# label-skew study the v2d runs of cassD, weedD and pvilD choose their round before the averaging (no --select-after-sync), so those
# three settings stay out
COMPARISONS += [("shared_network", MAIN, "v2d")]
# training controls of two parts, no conditioning and static code, in one family; the cohorts' no-edge runs join the family
# "controls" above
COMPARISONS += [("parts", MAIN, MAIN + "_nocond"), ("parts", MAIN, MAIN + "_staticcode")]
COMPARISON_SKIP = {("shared_network", "testA", s) for s in ("cassD", "weedD", "pvilD")}
ORACLE_COMPARATORS = ("v2d_r", "v2d_r_nofed", "indiv", MAIN)


def load(path):
    """The label-skew study (testA) lives in three run directories. Arms rerun in skew2 (best round chosen after averaging)
    replace their skew runs, which stay readable as study testA_oldorder; never-shared arms and FedMRL join them as testA.
    Pseudo-arms v2p_proxy and v2p_r_proxy, the shared network alone: global test only at final (proxy_f1, the one network of that
    fold, so every client of a fold holds the same value); own test only at the client's selected round, from ownclass_export.csv
    next to the export, where the proxy has no selection of its own and the gap to the client is an upper bound. The method's runs on
    ten settings come from fusion_export.csv next to the export (arm v2pg only), under the study of their setting."""
    rows = [r for r in csv.DictReader(open(path)) if r["arm"] != "fedavg_full"]   # averaged separate initializations: superseded by fedavg_si
    fusion = Path(path).with_name("fusion_export.csv")
    if fusion.exists():
        assert not any(r["arm"] == MAIN and r["setting"] in FUSION_SETTINGS and r["study"] == FUSION_SETTINGS[r["setting"]] for r in rows)
        for r in csv.DictReader(open(fusion)):
            if r["study"] == "fusion" and r["arm"] == MAIN:
                rows.append({**r, "study": FUSION_SETTINGS[r["setting"]]})
    rerun = {(r["setting"], r["arm"]) for r in rows if r["study"] == "skew2"}
    cells = defaultdict(dict)    # (study, setting, arm, snapshot, test set, metric) -> {(fold, client): value}
    for r in rows:
        study = r["study"]
        if study == "skew":
            study = "testA_oldorder" if (r["setting"], r["arm"]) in rerun else "testA"
        elif study == "skew2":
            study = "testA"
        setting = r["setting"]
        if study == "mrl":                # FedMRL's runs join the study of their setting
            if setting.startswith("grid_"):
                study, setting = "grid", setting[len("grid_"):]
            else:
                study = "testA" if setting[-1] in "PD" and setting[:-1] in ("pvil", "weed", "cass") else "cohort"
        for m in METRICS:
            if r[m] != "":
                cells[(study, setting, r["arm"], r["snapshot"], r["test_set"], m)][(int(r["fold"]), int(r["client"]))] = float(r[m])
        if r["arm"] in PROXY_ARMS and r["proxy_f1"] != "":
            cells[(study, setting, r["arm"] + "_proxy", r["snapshot"], r["test_set"], "macro_f1")][(int(r["fold"]), int(r["client"]))] = float(r["proxy_f1"])
    # FedAvg on PlantVillage at extreme DH: the label-skew study never ran its own copy; the
    # grid's run grid/pvil_ext_same_cnn_fedavg_si has the same command line (plantvillage_64, split plantvillage_pat10_m10, same_cnn,
    # --avg-model --select-after-sync), so it stands in for testA/pvilP fedavg_si, same clients and folds
    assert not any(k[:3] == ("testA", "pvilP", "fedavg_si") for k in cells)
    for k in [k for k in cells if k[:3] == ("grid", "pvil_ext_same_cnn", "fedavg_si")]:
        cells[("testA", "pvilP", "fedavg_si") + k[3:]] = cells[k]
    own = Path(path).with_name("ownclass_export.csv")
    if own.exists():
        for r in csv.DictReader(open(own)):
            if r["source"] == "proxy" and r["variant"] == "standard" and r["arm"] in PROXY_ARMS and r["setting"][:-1] in ("pvil", "weed", "cass"):
                for m in ("macro_f1", "own_f1", "accuracy"):
                    if r[m] != "":
                        cells[("testA", r["setting"], r["arm"] + "_proxy", "best", "test", m)][(int(r["fold"]), int(r["client"]))] = float(r[m])
    oracle_settings = {k[1] for k in cells if k[0] == "oracle"}
    for k in [k for k in cells if k[0] == "testA" and k[1] in oracle_settings and k[2] in ORACLE_COMPARATORS]:
        cells[("oracle",) + k[1:]] = cells[k]
    return cells


def paired(a, b):
    keys = sorted(set(a) & set(b))
    if len(keys) < 3:
        return None
    d = np.array([a[k] - b[k] for k in keys])
    t = stats.ttest_rel([a[k] for k in keys], [b[k] for k in keys]).pvalue if d.std() > 0 else float("nan")
    w = stats.wilcoxon(d).pvalue if np.any(d != 0) else float("nan")
    se = d.std(ddof=1) / math.sqrt(len(d))
    return {"diff": d.mean(), "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "n": len(d), "t_p": t, "wilcoxon_p": w,
            "ci95_low_onesided": d.mean() - stats.t.ppf(0.95, len(d) - 1) * se}


def holm(ps):
    """Holm-adjusted p-values of a list (nan stays nan)."""
    order = sorted((p, i) for i, p in enumerate(ps) if p == p)
    out, top = [float("nan")] * len(ps), 0.0
    for rank, (p, i) in enumerate(order):
        top = max(top, min(1.0, p * (len(order) - rank)))
        out[i] = top
    return out


def main():
    src = sys.argv[1]
    out = Path(sys.argv[2] if len(sys.argv) > 2 else Path(src).parent)
    cells = load(src)
    settings = sorted({k[:2] for k in cells})

    with open(out / "arm_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["study", "setting", "arm", "snapshot", "test_set", "metric", "folds", "pairs", "mean", "sd_over_folds"])
        for key, vals in sorted(cells.items()):
            by_fold = defaultdict(list)
            for (fold, _), v in vals.items():
                by_fold[fold].append(v)
            means = [np.mean(x) for x in by_fold.values()]
            w.writerow(list(key) + [len(by_fold), len(vals), f"{np.mean(means):.5f}",
                                    f"{np.std(means, ddof=1):.5f}" if len(means) > 1 else ""])

    rows = []
    scopes = [(s, [s]) for s in settings]                       # every setting, and pooled per study
    for study in sorted({s for s, _ in settings}):
        scopes.append(((study, "ALL"), [x for x in settings if x[0] == study]))
    for scope, members in scopes:
        for family, a, b in COMPARISONS:
            for snapshot in ("best", "final"):
                for test_set in ("global_test", "test"):
                    for metric in METRICS:
                        ca, cb = {}, {}
                        for s, st in members:
                            if (family, s, st) in COMPARISON_SKIP:
                                continue
                            for k, v in cells.get((s, st, a, snapshot, test_set, metric), {}).items():
                                ca[(st,) + k] = v
                            for k, v in cells.get((s, st, b, snapshot, test_set, metric), {}).items():
                                cb[(st,) + k] = v
                        p = paired(ca, cb)
                        if p:
                            rows.append({"study": scope[0], "setting": scope[1], "family": family, "arm": a, "reference": b, "snapshot": snapshot,
                                         "test_set": test_set, "metric": metric, **p})
    # Holm inside one family, snapshot, test set, metric and setting
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["study"], r["setting"], r["family"], r["snapshot"], r["test_set"], r["metric"])].append(i)
    for idx in groups.values():
        for i, p in zip(idx, holm([rows[i]["t_p"] for i in idx])):
            rows[i]["t_p_holm"] = p
    for r in rows:
        r["significant"] = bool(r["t_p"] < 0.05 and r["wilcoxon_p"] < 0.05)
        r["no_harm_at_margin"] = bool(r["ci95_low_onesided"] > -MARGIN) if r["metric"] != "accuracy" else ""   # the margin is set on F1
    cols = ["study", "setting", "family", "arm", "reference", "snapshot", "test_set", "metric", "diff", "wins", "losses", "n", "t_p", "wilcoxon_p",
            "t_p_holm", "ci95_low_onesided", "significant", "no_harm_at_margin"]
    with open(out / "paired_tests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: (f"{r[c]:.5g}" if isinstance(r[c], float) else r[c]) for c in cols})

    with open(out / "coverage.csv", "w", newline="") as f:      # which arms have all folds where
        w = csv.writer(f)
        w.writerow(["study", "setting", "arm", "folds", "clients_per_fold"])
        seen = {}
        for (s, st, a, snap, ts, m), vals in cells.items():
            if snap == "best" and m == "macro_f1" and (ts == "global_test" or a.endswith("_proxy")):   # the proxy has no global test at best
                folds = sorted({k[0] for k in vals})
                seen[(s, st, a)] = (len(folds), len(vals) // max(len(folds), 1))
        for k, v in sorted(seen.items()):
            w.writerow(list(k) + list(v))
    print(len(cells), "cells,", len(rows), "paired tests ->", out)


if __name__ == "__main__":
    main()
