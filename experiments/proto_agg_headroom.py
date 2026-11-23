"""Is there ANY headroom in architecture-aware prototype aggregation?

The decider for the graph-based unification direction. FedProto's Eq.7 aggregates
class prototypes by flat, sample-count-weighted averaging over all clients — it
has no architecture representation, so it cannot know a ViT prototype and a
SimpleCNN prototype live in differently-shaped feature geometries. Our proposal
is to let the shared GAT emit per-client architecture embeddings and aggregate
prototypes with attention over them, giving each client an architecture-tailored
view of the global prototypes.

Before building any of that, measure the CEILING. For each client we optimise the
aggregation weights DIRECTLY on the global test set — cheating, deliberately, to
get an upper bound on what any learned architecture-aware scheme could achieve:

    headroom = oracle(per-client tuned weights) - flat(Eq.7)

If headroom ~ 0, no GAT can ever help here and the direction is dead — an hour of
CPU instead of a week of GPU. If it is large, we know exactly what is on the table.

Key efficiency: a client's global-test FEATURES do not depend on the aggregation
weights; only the prototypes move. So features are computed once per client and
every candidate weighting is then just a cdist — hundreds of schemes in seconds.

Usage:
    python experiments/proto_agg_headroom.py [run_dir ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from unifiedfl.data.pathmnist import load_federated_pathmnist
from unifiedfl.evaluation.metrics import macro_f1
from unifiedfl.models.zoo import build_model
from unifiedfl.training.proto import ProtoModel
from unifiedfl.training.trainer import FederatedClient, TrainConfig

DATA = "data/pathmnist.npz"

# Hand-defined architecture classes: the structure a GAT over architecture graphs
# would have to discover. resnet18 should lean on vgg9 before vit_tiny.
ARCH_GROUP = {"simplecnn": "cnn", "vgg9": "cnn", "resnet18": "cnn",
              "vit_tiny": "attn", "mixer_s": "mlp"}


@torch.no_grad()
def client_features(model, ds, device, bs=256):
    """(N,d) features + (N,) labels on a dataset — computed ONCE."""
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2)
    model.eval()
    F, Y = [], []
    for x, y in loader:
        F.append(model.features(x.to(device)).float().cpu())
        Y.append(y)
    return torch.cat(F), torch.cat(Y)


@torch.no_grad()
def local_protos(model, ds, device, C, d, bs=256):
    """Per-client class sums + counts on its own TRAIN shard (clean pass)."""
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2)
    model.eval()
    sums = torch.zeros(C, d)
    counts = torch.zeros(C)
    for x, y in loader:
        f = model.features(x.to(device)).float().cpu()
        for c in y.unique():
            m = y == c
            sums[c] += f[m].sum(0)
            counts[c] += int(m.sum())
    return sums, counts


def aggregate(sums, counts, w):
    """Generalised Eq.7: client-weighted, count-weighted class means.
    w (K,) >= 0. w = 1 reproduces FedProto exactly."""
    K, C, d = sums.shape
    wc = (counts * w[:, None])                      # (K,C) effective weight
    num = (sums * w[:, None, None]).sum(0)          # (C,d)
    den = wc.sum(0)                                 # (C,)
    mask = den > 0
    proto = torch.zeros(C, d)
    proto[mask] = num[mask] / den[mask, None]
    return proto, mask


def proto_f1(F, Y, proto, mask, C):
    """Prototype-distance inference macro-F1 (argmin distance over present classes)."""
    d2 = torch.cdist(F, proto).pow(2)               # (N,C)
    d2[:, ~mask] = float("inf")
    pred = d2.argmin(1).numpy()
    return macro_f1(Y.numpy(), pred, C)


def run(run_dir: Path):
    cfgj = json.loads((run_dir / "config.json").read_text())
    families = [f.strip() for f in cfgj["clients"].split(",")]
    fracs = [float(x) for x in cfgj["fracs"].split(",")]
    alpha, seed = float(cfgj["alpha"]), int(cfgj["seed"])
    pdim, psize = int(cfgj["proto_dim"]), int(cfgj.get("public_size", 0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_federated_pathmnist(DATA, len(families), alpha, fracs, seed,
                                    public_size=psize)
    C = data.num_classes
    cfg = TrainConfig()
    gds = data.global_test_dataset()

    K = len(families)
    S = torch.zeros(K, C, pdim)
    N = torch.zeros(K, C)
    feats, labs = [], None
    for k, fam in enumerate(families):
        m = ProtoModel(build_model(fam, C), pdim, C).to(device)
        snap = torch.load(run_dir / "fed_best" / f"client_{k}" / "snapshot.pt",
                          map_location=device, weights_only=True)
        m.load_state_dict(snap["model"])
        S[k], N[k] = local_protos(m, data.client_dataset(k, "train"), device, C, pdim)
        f, y = client_features(m, gds, device)
        feats.append(f)
        labs = y
        del m
        torch.cuda.empty_cache()

    rng = np.random.default_rng(0)
    rows = []
    for k, fam in enumerate(families):
        F = feats[k]
        # 1) flat Eq.7 — FedProto's actual aggregation
        p, msk = aggregate(S, N, torch.ones(K))
        flat = proto_f1(F, labs, p, msk, C)
        # 2) architecture-group weighting: same arch class x3
        w = torch.tensor([3.0 if ARCH_GROUP[f2] == ARCH_GROUP[fam] else 1.0
                          for f2 in families])
        p, msk = aggregate(S, N, w)
        arch = proto_f1(F, labs, p, msk, C)
        # 3) ORACLE: tune weights on the test set = upper bound on any scheme
        best = flat
        for _ in range(400):
            w = torch.tensor(rng.dirichlet(np.ones(K)) * K, dtype=torch.float32)
            p, msk = aggregate(S, N, w)
            best = max(best, proto_f1(F, labs, p, msk, C))
        rows.append((fam, flat, arch, best))

    print(f"\n=== {run_dir.name} (alpha={alpha} seed={seed}) — proto-inference macro-F1 ===")
    print(f"{'client':>10} {'flat(Eq7)':>10} {'arch-group':>11} {'ORACLE':>8} {'headroom':>9}")
    for fam, flat, arch, best in rows:
        print(f"{fam:>10} {flat:>10.4f} {arch:>11.4f} {best:>8.4f} {best-flat:>+9.4f}")
    mf, ma, mo = (float(np.mean([r[i] for r in rows])) for i in (1, 2, 3))
    print(f"{'MEAN':>10} {mf:>10.4f} {ma:>11.4f} {mo:>8.4f} {mo-mf:>+9.4f}")
    return mf, ma, mo


if __name__ == "__main__":
    dirs = sys.argv[1:] or ["runs/fedprotov2_a0.3_s42"]
    agg = [run(Path(d)) for d in dirs]
    if len(agg) > 1:
        f, a, o = (float(np.mean([x[i] for x in agg])) for i in range(3))
        print(f"\n### ACROSS RUNS: flat={f:.4f}  arch-group={a:.4f}  oracle={o:.4f}"
              f"  HEADROOM={o-f:+.4f}")
    print("\nHEADROOM ~ 0  -> no learned architecture-aware aggregation can help; "
          "direction dead.\nHEADROOM large -> the GAT has something real to capture.")
