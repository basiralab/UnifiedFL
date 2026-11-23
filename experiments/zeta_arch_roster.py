"""Does gradient-level architecture disagreement separate the E-A rosters?

This is a GATE, not a result. The structural measure AH (mean pairwise JSD over
layer-type distributions, `unifiedfl/analysis/heterogeneity.py`) scores the
planned E-A rosters as

    A0 0.0000  A1 0.0005  A2 0.1055  A3 0.4061  A4 0.5613  A5 0.5841

so A0 and A1 land on top of each other even though A1 swaps a 0.37M-param
SimpleCNN for a 4.8M-param VGG9. Both are pure ConvBlock stacks, and the
layer-type histogram is normalised, so AH is blind to depth and width. If we
plot performance against AH with two rosters at the same x, the headline figure
has 4 usable points instead of 6.

The question this script answers: is A0-vs-A1 genuinely a null (the two rosters
really are equivalent to the shared module, so AH is right and the ROSTERS need
fixing), or does the mechanism see a difference AH misses (so the MEASURE needs
a depth/width component)?

The arbiter is zeta_arch: how much the clients' gradients w.r.t. the shared GAT
disagree. `experiments/measure_zeta.py` measures it from a trained run, which we
do not have for these rosters and which would cost the very GPU-days this gate
is meant to protect. So we measure the architecture pathway directly, with no
training at all:

  * one shared, randomly initialised GAT phi for every client in a roster;
  * every client gets the SAME data batches (the global mixture), so nothing
    but the architecture differs;
  * FiLM alpha is pinned OPEN at a fixed constant for every client.

That last point is the one that matters. Lemma 1 gives grad_phi = alpha_k * G_k,
and alpha is zero-initialised, so at a real init every gradient is exactly zero
and the probe would read 0 for every roster. Pinning alpha to one shared
constant both makes the gradient flow and removes the confound of clients having
learned different gate strengths -- what is left is purely the architecture
pathway, which is exactly what zeta_arch is defined to isolate and exactly what
AH claims to predict.

Reported per roster:
    disp   = sqrt(mean_k ||g_k - gbar||^2) / ||gbar||   (scale-free dispersion)
    cos    = mean pairwise cosine similarity between client gradients
Averaged over several probe seeds, since a single random phi/init is noisy.

Read the output as:
    disp(A1) > disp(A0) clearly  -> mechanism sees depth; AH needs a size term
    disp(A1) ~ disp(A0)          -> AH is right; respace the rosters instead

Usage:
    python experiments/zeta_arch_roster.py --seeds 3 --batches 4
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from unifiedfl.analysis.heterogeneity import arch_heterogeneity
from unifiedfl.data.pathmnist import load_federated_pathmnist
from unifiedfl.models.film_adapter import FiLMAdapter
from unifiedfl.models.gnn import ArchitectureGNN
from unifiedfl.models.graph_constructor import build_graph, refresh_graph_features
from unifiedfl.models.zoo import FAMILY_TARGETS, build_model, film_d_model
from unifiedfl.training.proto import ProtoModel

DATA = "data/pathmnist.npz"

ROSTERS = {
    "A0": ["simplecnn"] * 5,
    "A1": ["simplecnn"] * 4 + ["vgg9"],
    "A2": ["simplecnn"] * 3 + ["vgg9", "resnet18"],
    "A3": ["simplecnn"] * 2 + ["vgg9", "resnet18", "vit_tiny"],
    "A4": ["simplecnn", "vgg9", "resnet18", "vit_tiny", "mixer_s"],
    "A5": ["simplecnn", "vgg9", "resnet18", "vit_tiny", "mlp"],
}

PROTO_DIM = 128
FEAT_DIM = 20          # func_feats, matching the u3final config
ALPHA_OPEN = 0.1       # shared, non-zero FiLM gate (see module docstring)


def flat_grad(gnn) -> torch.Tensor:
    return torch.cat([p.grad.detach().flatten() for p in gnn.parameters()])


def client_grad(family, gnn, num_classes, batches, device):
    """Raw d(CE)/d(phi) for one client's architecture at the shared phi."""
    model = ProtoModel(build_model(family, num_classes), PROTO_DIM,
                       num_classes).to(device)
    graph = build_graph(model, family, device, feat_dim=FEAT_DIM,
                        normalize=True, topology="chain")
    n_alpha = sum(1 for m in model.modules()
                  if isinstance(m, FAMILY_TARGETS[family]))
    film = FiLMAdapter(d_model=film_d_model(model, family), model_family=family,
                       n_alpha=max(n_alpha, 1), alpha_init=ALPHA_OPEN).to(device)

    from unifiedfl.training.func_stats import FunctionalStats
    fs = FunctionalStats()
    refresh_graph_features(graph, fs)

    model.train()
    node, gemb = gnn(graph.data)
    film.update_embeddings(node, gemb, graph.layer_to_node_idx)
    film.register_hooks(model, node, graph.layer_to_node_idx, gemb)
    fs.register(model, FAMILY_TARGETS[family])

    acc, seen = None, 0
    try:
        for x, y in batches:
            for p in gnn.parameters():
                p.grad = None
            node, gemb = gnn(graph.data)       # fresh, so grad reaches phi
            film.update_embeddings(node, gemb, graph.layer_to_node_idx)
            loss = F.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            g = flat_grad(gnn)
            acc = g if acc is None else acc + g
            seen += 1
    finally:
        film.remove_hooks()
        fs.remove()
    return acc / max(seen, 1)


def probe_roster(families, batches, num_classes, device, seed):
    torch.manual_seed(seed)
    gnn = ArchitectureGNN(in_channels=FEAT_DIM).to(device)
    grads = [client_grad(f, gnn, num_classes, batches, device) for f in families]
    G = torch.stack(grads)
    gbar = G.mean(0)
    denom = float(gbar.norm()) + 1e-12
    disp = float(torch.sqrt(((G - gbar) ** 2).sum(1).mean())) / denom
    cos = [float(F.cosine_similarity(G[i], G[j], dim=0))
           for i, j in combinations(range(len(G)), 2)]
    return disp, float(np.mean(cos))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="runs/_zeta_roster.json")
    args = ap.parse_args()
    device = torch.device(args.device)

    # one common data source for every client and every roster: the global
    # mixture, so only architecture varies
    data = load_federated_pathmnist(DATA, 5, 1000.0, [0.2] * 5, 42, public_size=0)
    loader = DataLoader(data.client_dataset(0, "train", augment=False),
                        batch_size=64, shuffle=True, num_workers=2)
    it = iter(loader)
    batches = []
    for _ in range(args.batches):
        try:
            batches.append(next(it))
        except StopIteration:
            it = iter(loader); batches.append(next(it))

    rows = []
    print(f"{'roster':>7} {'AH':>7} {'zeta_disp':>20} {'mean_cos':>18}  families")
    for name, fams in ROSTERS.items():
        ds, cs = [], []
        for s in range(args.seeds):
            d, c = probe_roster(fams, batches, data.num_classes, device, 100 + s)
            ds.append(d); cs.append(c)
        ah = arch_heterogeneity(fams, data.num_classes)
        rows.append({"roster": name, "families": fams, "AH": ah,
                     "zeta_disp_mean": float(np.mean(ds)),
                     "zeta_disp_sd": float(np.std(ds)),
                     "cos_mean": float(np.mean(cs)),
                     "cos_sd": float(np.std(cs))})
        print(f"{name:>7} {ah:>7.4f} {np.mean(ds):>11.4f} +-{np.std(ds):<6.4f} "
              f"{np.mean(cs):>10.4f} +-{np.std(cs):<6.4f}  {len(set(fams))} fam")

    a0 = next(r for r in rows if r["roster"] == "A0")
    a1 = next(r for r in rows if r["roster"] == "A1")
    sep = (a1["zeta_disp_mean"] - a0["zeta_disp_mean"])
    pooled = a0["zeta_disp_sd"] + a1["zeta_disp_sd"] + 1e-12
    print(f"\nA1 - A0 dispersion gap = {sep:+.4f} "
          f"(sum of sds {pooled:.4f})")
    print("GATE:", "MEASURE needs a depth/width term (mechanism separates A0/A1)"
          if abs(sep) > pooled else
          "AH is right; A1 is genuinely redundant -> respace the ROSTERS")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
