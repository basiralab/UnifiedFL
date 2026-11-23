"""Grouping controls of v2pg (8 Nov 2026): --cluster-by single (one group: phi averaged over all clients at every synchronization)
and --cluster-by random (the sizes of the update grouping, members drawn at random at every regrouping) against --cluster-by update.
Unit part: random_like keeps the sizes and covers every client once, and differs from its input. CPU part: the v2pg flags on synthetic
data (as tests/smoke_v2.py), 6 rounds, regrouping every 2, intra-group sync every round, no cross-group sync (--t-bc 1000), then
from training_log.json: single keeps one group in every round; random uses, from each regrouping on, a grouping of the same sizes
as that regrouping's update grouping; update uses the update grouping itself.

Run: python tests/check_grouping_controls.py <tmpdir>
"""
import json
import os
import subprocess
import sys

import numpy as np

from unifiedfl.federation.clustering import random_like

rng = np.random.default_rng(0)
for parts in ([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], [[0, 3], [1, 2, 4, 5, 6], [7, 8, 9]], [[i] for i in range(10)]):
    draws = [random_like(parts, rng) for _ in range(20)]
    for d in draws:
        assert [len(c) for c in d] == [len(c) for c in parts], (d, parts)
        assert sorted(i for c in d for i in c) == list(range(10)), d
    assert any(sorted(map(sorted, d)) != sorted(map(sorted, parts)) for d in draws) or all(len(c) == 1 for c in parts), parts
print("OK  random_like: same sizes, every client once, membership redrawn (3 partitions x 20 draws)")

tmp = sys.argv[1]
os.makedirs(tmp, exist_ok=True)
tr = rng.integers(0, 2, 360)
x = (rng.random((360, 28, 28)) * 80 + tr.reshape(-1, 1, 1) * 100).astype(np.uint8)
np.savez(f"{tmp}/gray.npz", train_images=x[:240], train_labels=tr[:240, None], val_images=x[240:300], val_labels=tr[240:300, None],
         test_images=x[280:], test_labels=tr[280:, None])
save = {"n_clients": 10, "n_folds": 1}
for split, base in (("train", np.arange(240)), ("val", np.arange(60)), ("test", np.arange(80))):
    for k, part in enumerate(np.array_split(base, 10)):
        save[f"f0_noniid_{split}_c{k}"] = part
np.savez(f"{tmp}/split_m10.npz", **save)

V2PG = ["--graph", "v2", "--evidence", "--readout", "--film-port", "evidence", "--proxy", "--method", "twostage",
        "--select-after-sync", "--proxy-fusion"]
logs = {}
for mode in ("update", "random", "single"):
    out = f"{tmp}/run_{mode}"
    cmd = [sys.executable, "-m", "unifiedfl.train_nmi", "--npz", f"{tmp}/gray.npz", "--splits", f"{tmp}/split_m10.npz", "--zoo", "zoo1",
           "--out-dir", out, "--rounds", "6", "--t-ic", "1", "--t-bc", "1000", "--t-init", "1", "--t-update", "2", "--batch-size", "8",
           "--device", "cpu", "--cluster-by", mode] + V2PG
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print("FAIL", mode, (r.stdout + r.stderr)[-3000:])
        sys.exit(1)
    logs[mode] = json.load(open(f"{out}/training_log.json"))

for rec in logs["single"]:
    assert rec["clusters"] == [list(range(10))], rec["clusters"]
    assert "update_clusters" not in rec
print("OK  single: one group of 10 in all 6 rounds, no regrouping")
for mode in ("update", "random"):
    ups = [rec for rec in logs[mode] if "update_clusters" in rec]
    assert [rec["round"] for rec in ups] == [2, 4, 6], [rec["round"] for rec in ups]
    for rec in logs[mode][:1]:
        assert rec["clusters"] == [list(range(10))], rec["clusters"]
    for rec in ups:
        same = [len(c) for c in rec["clusters"]] == [len(c) for c in rec["update_clusters"]]
        assert same and sorted(i for c in rec["clusters"] for i in c) == list(range(10)), rec
        if mode == "update":
            assert rec["clusters"] == rec["update_clusters"], rec
    print(f"OK  {mode}: regroupings at rounds 2, 4, 6; sizes " + "; ".join(
        "/".join(str(len(c)) for c in rec["clusters"]) + (" (= update)" if rec["clusters"] == rec["update_clusters"] else " (redrawn)")
        for rec in ups))
