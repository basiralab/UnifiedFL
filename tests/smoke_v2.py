"""CPU smoke test of train_nmi --graph v2 (models/model_graph.py) on synthetic data.

Run: python tests/smoke_v2.py <tmpdir> [run index ...]
"""
import os
import subprocess
import sys

import numpy as np

tmp = sys.argv[1]
os.makedirs(tmp, exist_ok=True)
rng = np.random.default_rng(0)


def fake(n, ch, k=3, px=28):
    shape = (n, px, px) if ch == 1 else (n, px, px, 3)
    y = rng.integers(0, k, n)
    x = (rng.random(shape) * 80 + y.reshape(-1, *[1] * (len(shape) - 1)) * 60).astype(np.uint8)
    return x, y.reshape(-1, 1)


for ch, name in ((1, "gray"), (3, "rgb")):
    tr, va, te = fake(300, ch), fake(60, ch), fake(80, ch)
    np.savez(f"{tmp}/{name}.npz", train_images=tr[0], train_labels=tr[1], val_images=va[0],
             val_labels=va[1], test_images=te[0], test_labels=te[1])
tr, va, te = fake(300, 3, px=64), fake(60, 3, px=64), fake(80, 3, px=64)      # the 64-px follow-up sets
np.savez(f"{tmp}/rgb64.npz", train_images=tr[0], train_labels=tr[1], val_images=va[0],
         val_labels=va[1], test_images=te[0], test_labels=te[1])
for m in (10, 3, 30):
    save = {"n_clients": m, "n_folds": 1}
    pool = rng.permutation(360)
    for kind in ("noniid", "iid"):
        for split, base in (("train", pool[:240]), ("val", pool[240:]), ("test", np.arange(80))):
            for k, part in enumerate(np.array_split(base, m)):
                save[f"f0_{kind}_{split}_c{k}"] = part
    np.savez(f"{tmp}/split_m{m}.npz", **save)

V2 = ["--graph", "v2"]
V2D = V2 + ["--evidence", "--readout", "--film-port", "evidence"]
runs = [
    ("gray", "zoo1", 10, V2 + ["--method", "twostage", "--cluster-by", "update", "--film-port", "mlp"]),
    ("gray", "zoo1", 10, V2 + ["--method", "twostage", "--cluster-by", "update"]),
    ("gray", "zoo1", 10, V2 + ["--method", "twostage", "--cluster-by", "update", "--evidence", "--readout"]),
    ("gray", "zoo1", 10, V2 + ["--method", "twostage", "--cluster-by", "static", "--graph-topo", "none",
                               "--evidence", "--readout"]),
    ("rgb", "zoo2", 3, V2 + ["--method", "fedavg", "--freeze-gnn", "--evidence", "--readout"]),
    ("gray", "zoo1", 10, V2 + ["--method", "twostage", "--cluster-by", "update", "--evidence", "--readout",
                               "--film-port", "evidence"]),
    ("rgb", "zoo2", 3, V2 + ["--method", "nofed", "--film-port", "linear", "--graph-topo", "flow"]),
    ("rgb64", "zoo1", 10, V2D),                                                          # follow-up settings
    ("rgb64", "zoo1x3", 30, V2D + ["--method", "twostage", "--cluster-by", "update"]),
    ("gray", "zoo1", 10, V2D + ["--protos", "--method", "twostage", "--cluster-by", "update"]),   # v2e
    ("rgb", "zoo2", 3, V2D + ["--protos", "--method", "nofed"]),
    ("rgb", "zoo2", 3, V2D + ["--protos", "--method", "fedavg", "--freeze-gnn"]),
    ("gray", "zoo1", 10, V2D + ["--protos", "--align", "--method", "twostage", "--cluster-by", "update"]),  # v2f
    ("rgb", "zoo2", 3, V2D + ["--protos", "--align", "--method", "nofed"]),
    ("rgb", "zoo2", 3, V2D + ["--protos", "--align", "--method", "twostage", "--freeze-gnn"]),
    ("gray", "zoo1", 10, V2D + ["--method", "twostage", "--late", "3,7", "--late-rounds", "3",       # transfer
                                "--late-eval", "1,3"]),
    ("rgb", "zoo1x3", 30, V2D + ["--protos", "--align", "--method", "twostage", "--late",
                                   "2,12,22,5,15,25", "--late-rounds", "2", "--late-eval", "2"]),
    ("gray", "zoo1", 10, V2D + ["--proxy", "--restricted", "--method", "twostage", "--cluster-by", "update"]),   # v2p
    ("rgb", "zoo2", 3, V2D + ["--proxy", "--restricted", "--method", "nofed", "--no-proxy-share"]),
    ("rgb", "zoo2", 3, V2D + ["--proxy", "--method", "twostage", "--freeze-gnn", "--graph-topo", "none"]),
    ("gray", "zoo1", 10, V2D + ["--proxy", "--restricted", "--select-after-sync", "--method", "twostage", "--cluster-by", "update"]),
    ("rgb64", "zoo1", 10, V2D + ["--proxy", "--proxy-family", "cnn_ap", "--restricted", "--select-after-sync", "--method", "twostage",
                                 "--cluster-by", "update"]),
    ("rgb64", "zoo1", 10, V2D + ["--proxy", "--proxy-fusion", "--select-after-sync", "--method", "twostage", "--cluster-by", "update"]),  # v2pg
    ("rgb64", "zoo1x3", 30, V2D + ["--proxy", "--proxy-fusion", "--select-after-sync", "--method", "twostage", "--cluster-by", "update"]),
    ("gray", "zoo1", 10, V2D + ["--proxy", "--proxy-adapter", "--select-after-sync", "--method", "twostage", "--cluster-by", "update"]),  # v2pa
    ("rgb64", "zoo1", 10, V2D + ["--proxy", "--proxy-family", "cnn_ap", "--proxy-adapter", "--proxy-joint", "--select-after-sync",
                                 "--method", "twostage", "--cluster-by", "update"]),                                                # v2pj
    ("gray", "zoo1x3", 30, V2D + ["--proxy", "--proxy-family", "cnn_ap", "--proxy-adapter", "--proxy-joint", "--gnn-off",
                                  "--select-after-sync", "--method", "twostage", "--cluster-by", "update"]),                        # v2pj_ng
]
only = {int(a) for a in sys.argv[2:]}             # optional run indices, e.g. the last three
for i, (data, zoo, m, extra) in enumerate(runs):
    if only and i not in only:
        continue
    out = f"{tmp}/v2run{i}"
    cmd = [sys.executable, "-m", "unifiedfl.train_nmi", "--npz", f"{tmp}/{data}.npz", "--splits",
           f"{tmp}/split_m{m}.npz", "--zoo", zoo, "--out-dir", out, "--rounds", "4",
           "--t-ic", "1", "--t-bc", "2", "--t-init", "1", "--t-update", "2", "--batch-size", "8",
           "--device", "cpu"] + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
    print("OK " if r.returncode == 0 else "FAIL", " ".join(extra), "|", " / ".join(tail)[-500:], flush=True)
    if r.returncode:
        print(r.stderr[-4000:])
        sys.exit(1)
    if i == 2:   # the interventions-only path reloads snapshots, probe state included
        r = subprocess.run(cmd + ["--interventions-only"], capture_output=True, text=True)
        print("OK " if r.returncode == 0 else "FAIL", "interventions-only |", (r.stdout + r.stderr).strip()[-300:])
        if r.returncode:
            sys.exit(1)
