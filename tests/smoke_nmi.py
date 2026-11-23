"""CPU smoke test of train_nmi on synthetic MedMNIST-shaped data (no downloads).

Run: python tests/smoke_nmi.py <tmpdir>
"""
import os
import subprocess
import sys

import numpy as np

tmp = sys.argv[1]
os.makedirs(tmp, exist_ok=True)
rng = np.random.default_rng(0)


def fake(n, ch):
    shape = (n, 28, 28) if ch == 1 else (n, 28, 28, 3)
    y = rng.integers(0, 2, n)
    x = (rng.random(shape) * 80 + y.reshape(-1, *[1] * (len(shape) - 1)) * 100).astype(np.uint8)
    return x, y.reshape(-1, 1)


for ch, name in ((1, "gray"), (3, "rgb")):
    tr, va, te = fake(300, ch), fake(60, ch), fake(80, ch)
    np.savez(f"{tmp}/{name}.npz", train_images=tr[0], train_labels=tr[1], val_images=va[0],
             val_labels=va[1], test_images=te[0], test_labels=te[1])

for m in (10, 3):
    save = {"n_clients": m, "n_folds": 1}
    pool = rng.permutation(360)
    tr, va = pool[:240], pool[240:]
    for kind in ("noniid", "iid"):
        for split, base in (("train", tr), ("val", va), ("test", np.arange(80))):
            for k, part in enumerate(np.array_split(base, m)):
                save[f"f0_{kind}_{split}_c{k}"] = part
    np.savez(f"{tmp}/split_m{m}.npz", **save)

runs = [
    ("gray", "zoo1", 10, ["--method", "twostage", "--cluster-by", "dynamic"]),
    ("gray", "zoo1", 10, ["--method", "twostage", "--cluster-by", "random"]),
    ("gray", "zoo1", 10, ["--method", "fedavg", "--node-feats", "static"]),
    ("gray", "zoo1", 10, ["--method", "local"]),
    ("rgb", "zoo2", 3, ["--method", "twostage", "--cluster-by", "static", "--graph-topo", "none"]),
    ("rgb", "zoo2", 3, ["--method", "nofed", "--freeze-gnn"]),
]
for i, (data, zoo, m, extra) in enumerate(runs):
    cmd = [sys.executable, "-m", "unifiedfl.train_nmi", "--npz", f"{tmp}/{data}.npz", "--splits",
           f"{tmp}/split_m{m}.npz", "--zoo", zoo, "--out-dir", f"{tmp}/run{i}", "--rounds", "4",
           "--t-ic", "1", "--t-bc", "2", "--t-init", "1", "--t-update", "2", "--batch-size", "8",
           "--device", "cpu"] + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-4:]
    print("OK " if r.returncode == 0 else "FAIL", " ".join(extra), "|", " / ".join(tail)[-400:])
    if r.returncode:
        print(r.stderr[-3000:])
        sys.exit(1)
