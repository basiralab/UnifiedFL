"""Training controls of v2pg's parts:
--no-cond (v2pg_nocond: the FiLM gates stay at 0 and untrained, the GNN acts through its class scores only) and --static-code
(v2pg_staticcode: every node's six per-sample statistics at their running mean, 0 after standardization; class features per sample).
Unit part: GraphProbe.finish with static_code zeroes the statistics and passes the class features through unchanged, and leaves
both untouched without it. CPU part: v2pg, v2pg_nocond and v2pg_staticcode on synthetic data (as tests/check_grouping_controls.py),
4 rounds; from results/interventions.json: v2pg's gates moved from 0, v2pg_nocond's FiLM gates are exactly 0 on every client while
its GNN prediction gate moved, and switching the FiLM gates off changes none of its scores; config.json records each flag.

Run: python tests/check_comp_controls.py <tmpdir>
"""
import json
import os
import subprocess
import sys

import numpy as np
import torch

from unifiedfl.models.dynamic_graph import N_STATS
from unifiedfl.models.model_graph import GraphProbe

torch.manual_seed(0)
for static in (False, True):
    p = object.__new__(GraphProbe)                      # finish() only reads these attributes
    p.momentum, p.cls_mu, p.override, p.static_code = 0.99, None, None, static
    Z, C = torch.randn(5, 7, N_STATS), torch.rand(5, 7, 4)
    out = p.finish(Z.clone(), C.clone(), update=True)
    assert torch.equal(out[..., N_STATS:], C), "class features changed"
    assert torch.equal(out[..., :N_STATS], torch.zeros_like(Z) if static else Z), ("statistics", static)
print("OK  GraphProbe.finish: static_code zeroes the 6 statistics and keeps the class features; off, both pass unchanged")

rng = np.random.default_rng(0)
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
        "--cluster-by", "update", "--select-after-sync", "--proxy-fusion"]
res = {}
for arm, extra in (("v2pg", []), ("nocond", ["--no-cond"]), ("staticcode", ["--static-code"])):
    out = f"{tmp}/run_{arm}"
    cmd = [sys.executable, "-m", "unifiedfl.train_nmi", "--npz", f"{tmp}/gray.npz", "--splits", f"{tmp}/split_m10.npz", "--zoo", "zoo1",
           "--out-dir", out, "--rounds", "4", "--t-ic", "1", "--t-init", "1", "--t-update", "2", "--batch-size", "8",
           "--device", "cpu"] + V2PG + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print("FAIL", arm, (r.stdout + r.stderr)[-3000:])
        sys.exit(1)
    cfg = json.load(open(f"{out}/config.json"))
    assert cfg["no_cond"] == (arm == "nocond") and cfg["static_code"] == (arm == "staticcode"), (arm, cfg["no_cond"], cfg["static_code"])
    res[arm] = json.load(open(f"{out}/results/interventions.json"))

alpha = {arm: [float(v["alpha_abs_mean"]) for v in r.values()] for arm, r in res.items()}
fuse_w = {arm: [abs(float(v["fuse_w"])) for v in r.values()] for arm, r in res.items()}
assert min(alpha["v2pg"]) > 0 and min(alpha["staticcode"]) > 0, alpha
assert max(alpha["nocond"]) == 0.0, alpha["nocond"]
assert min(fuse_w["nocond"]) > 0, fuse_w["nocond"]
for k, v in res["nocond"].items():
    assert v["film_off"] == v["none"], ("film_off changed a score of a no-conditioning client", k)
print(f"OK  v2pg: FiLM gates moved (mean |alpha| {np.mean(alpha['v2pg']):.2e}); v2pg_staticcode trains with them "
      f"({np.mean(alpha['staticcode']):.2e})")
print(f"OK  v2pg_nocond: |alpha| exactly 0 on all {len(alpha['nocond'])} clients, GNN prediction gate moved "
      f"(mean |fuse_w| {np.mean(fuse_w['nocond']):.2e}), FiLM off changes no score")
print("OK  config.json records --no-cond and --static-code")
