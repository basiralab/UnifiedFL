"""Transfer test with the shared network (v2pg newcomers, 8 Nov 2026): on synthetic data (as tests/smoke_v2.py), the v2pg flags with
--late 1,3,7 write results/late.json with the starts shared (the federation's phi and shared network), fresh (both untrained) and
shared_gnn (the federation's phi, the untrained shared network), each with the three newcomers and their curves; shared and fresh
differ; the v2d line keeps its two starts.

Run: python tests/check_late_proxy.py <tmpdir>
"""
import json
import os
import subprocess
import sys

import numpy as np

tmp = sys.argv[1]
os.makedirs(tmp, exist_ok=True)
rng = np.random.default_rng(0)
y = rng.integers(0, 2, 360)
x = (rng.random((360, 28, 28)) * 80 + y.reshape(-1, 1, 1) * 100).astype(np.uint8)
np.savez(f"{tmp}/gray.npz", train_images=x[:240], train_labels=y[:240, None], val_images=x[240:300], val_labels=y[240:300, None],
         test_images=x[280:], test_labels=y[280:, None])
save = {"n_clients": 10, "n_folds": 1}
for split, base in (("train", np.arange(240)), ("val", np.arange(60)), ("test", np.arange(80))):
    for k, part in enumerate(np.array_split(base, 10)):
        save[f"f0_noniid_{split}_c{k}"] = part
np.savez(f"{tmp}/split_m10.npz", **save)

BASE = ["--graph", "v2", "--evidence", "--readout", "--film-port", "evidence", "--method", "twostage", "--cluster-by", "update"]
for name, extra, arms in (("v2pg", ["--proxy", "--select-after-sync", "--proxy-fusion"], ["shared", "fresh", "shared_gnn"]),
                          ("v2d", [], ["shared", "fresh"])):
    out = f"{tmp}/late_{name}"
    cmd = [sys.executable, "-m", "unifiedfl.train_nmi", "--npz", f"{tmp}/gray.npz", "--splits", f"{tmp}/split_m10.npz", "--zoo", "zoo1",
           "--out-dir", out, "--rounds", "4", "--t-ic", "1", "--t-bc", "2", "--t-init", "1", "--t-update", "2", "--batch-size", "8",
           "--device", "cpu", "--late", "1,3,7", "--late-rounds", "3", "--late-eval", "1,3"] + BASE + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print("FAIL", name, (r.stdout + r.stderr)[-3000:])
        sys.exit(1)
    res = json.load(open(f"{out}/results/late.json"))
    assert list(res) == arms, list(res)
    for arm in arms:
        assert sorted(res[arm]) == ["1", "3", "7"], (arm, sorted(res[arm]))
        assert all(sorted(v["curve"]) == ["1", "3"] for v in res[arm].values()), arm
    st = {arm: res[arm]["1"]["start"] for arm in arms}
    assert st["shared"]["gnn_l2"] != st["fresh"]["gnn_l2"], st
    if "shared_gnn" in arms:                       # phi from the federation, the shared network untrained
        assert st["shared"]["proxy_l2"] != st["fresh"]["proxy_l2"], st
        assert st["shared_gnn"]["gnn_l2"] == st["shared"]["gnn_l2"] and st["shared_gnn"]["proxy_l2"] == st["fresh"]["proxy_l2"], st
    curve1 = {arm: [res[arm][k]["curve"]["1"] for k in ("1", "3", "7")] for arm in arms}
    print(f"OK  {name}: starts {', '.join(arms)}; newcomers 1, 3, 7; start norms " + "; ".join(
        f"{a} " + "/".join(f"{k} {v:.2f}" for k, v in st[a].items()) for a in arms)
          + "; round-1 global-test macro-F1 " + "; ".join(f"{a} " + "/".join(f"{v:.3f}" for v in curve1[a]) for a in arms))
