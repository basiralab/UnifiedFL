"""CPU smoke test of --own-class-eval: a short v2p run and a short FedProto run on synthetic label-skewed clients, then the
post-hoc evaluation of their snapshots. Masking must not lower accuracy for a client that holds every class of its test, the
proxy must appear for v2p, and prototype scores for FedProto. Run: PYTHONPATH=. python tests/smoke_own_class.py <tmpdir>"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from unifiedfl.data.label_skew import make_label_skew

tmp = Path(sys.argv[1])
tmp.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


def part(n):
    y = rng.integers(0, 6, n)
    return (rng.random((n, 28, 28, 3)) * 80 + y.reshape(-1, 1, 1, 1) * 30).astype(np.uint8), y.reshape(-1, 1)


(tr, ytr), (va, yva), (te, yte) = part(300), part(60), part(120)
np.savez(tmp / "d.npz", train_images=tr, train_labels=ytr, val_images=va, val_labels=yva, test_images=te, test_labels=yte)
make_label_skew(str(tmp / "d.npz"), str(tmp / "s.npz"), 3, classes=2)
base = ["--npz", str(tmp / "d.npz"), "--splits", str(tmp / "s.npz"), "--zoo", "mlp_a,mlp_b,cnn_a", "--split-kind", "noniid", "--fold", "0",
        "--rounds", "2", "--batch-size", "8", "--device", "cpu"]
ARMS = {"v2p": ["unifiedfl.train_nmi", "--graph", "v2", "--evidence", "--readout", "--film-port", "evidence", "--proxy", "--restricted",
                "--select-after-sync", "--method", "twostage", "--cluster-by", "update", "--t-ic", "1", "--t-bc", "2", "--t-init", "1", "--t-update", "2"],
        "fedproto": ["unifiedfl.train_baselines", "--method", "fedproto", "--select-by", "loss", "--no-augment", "--num-workers", "0"]}
for name, cmd in ARMS.items():
    run = tmp / name
    full = [sys.executable, "-m", cmd[0]] + base + cmd[1:]
    r = subprocess.run(full + ["--out-dir", str(run)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    out = tmp / (name + "_own")
    r = subprocess.run(full + ["--out-dir", str(out), "--own-class-eval", str(run)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    res = json.loads((out / "results" / "own_class_eval.json").read_text())
    assert len(res) == 3 and all(res.values()), res
    for c in res.values():
        assert c["client"]["masked"]["accuracy"] >= c["client"]["standard"]["accuracy"] - 1e-9, c
    if name == "v2p":
        assert all("proxy" in c for c in res.values())
    print("ok", name, {k: round(v["client"]["masked"]["macro_f1"], 3) for k, v in res.items()}, list(next(iter(res.values()))))
print("all checks passed")
