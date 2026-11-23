"""Direct gradient probe for the heterogeneity constants zeta_arch / zeta_data
(Definition `zetas` in theory/theory.tex) — the assumption-free version of the
Lemma-2 estimator, which the logged per-round update dispersion only tracks
*under SGD*. Under Adam the update is not gradient-proportional, so the trained
dispersion reads the optimizer noise floor (empirically ~2.2 even at the
homogeneous IID anchor); this probe measures the gradient itself.

Method (instantiates Def zetas):
  * reconstruct ONE common phi = sample-size-weighted average of the run's
    per-client final GAT snapshots (each snapshot stores the client's LOCAL
    gnn, so we must average — probing at each client's own phi reintroduces the
    confound the theory removes);
  * for a common data source, backprop each client's OWN
    (backbone + FiLM + graph) at that common phi and read raw d(loss)/d(phi),
    averaged over a few fixed batches to cancel minibatch noise;
  * zeta_arch = weighted dispersion of ∇_phi across clients on MIXTURE data
    (global test distribution) — varies only architecture pathway;
  * zeta_data(k) = || ∇_phi F_k(own data) − ∇_phi F_k(mixture) || at fixed
    pathway — the classical non-IID term.

Honest caveat baked into the framing (Lemma 1: ∇_phi = alpha_k·G_k, zero at
init): even the homogeneous roster has a NONZERO baseline (private states
differ, and gradients are measured after alpha opens). The claim is
"zeta_arch RISES monotonically with roster diversity", not "≈0 when homogeneous".

Usage:
    python experiments/measure_zeta.py runs/u3e3d5_a1000_s42 [--batches 4]
    python experiments/measure_zeta.py runs/u3final_a1.0_s42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from unifiedfl.data.pathmnist import load_federated_pathmnist
from unifiedfl.models.film_adapter import FiLMAdapter
from unifiedfl.models.gnn import ArchitectureGNN
from unifiedfl.models.graph_constructor import build_graph, refresh_graph_features
from unifiedfl.models.zoo import FAMILY_TARGETS, build_model, film_d_model
from unifiedfl.training.proto import ProtoModel

DATA = "data/pathmnist.npz"


def flat_grad(gnn):
    return torch.cat([p.grad.detach().flatten() for p in gnn.parameters()])


def build_client(cfg, family, num_classes, device):
    model = build_model(family, num_classes)
    if cfg["method"] == "unifiedproto":
        model = ProtoModel(model, cfg["proto_dim"], num_classes)
    model = model.to(device)
    feat_dim = 20 if cfg.get("func_feats") else 16
    topo = cfg.get("graph_topo") or ("rich" if cfg.get("rich_edges") else "chain")
    graph = build_graph(model, family, device, feat_dim=feat_dim,
                        normalize=cfg.get("feat_norm", False), topology=topo)
    n_alpha = 1
    if cfg.get("alpha_per_block"):
        n_alpha = sum(1 for m in model.modules()
                      if isinstance(m, FAMILY_TARGETS[family]))
    film = FiLMAdapter(d_model=film_d_model(model, family), model_family=family,
                       n_alpha=n_alpha).to(device)
    edge_dim = 3 if topo == "dataflow" else None
    gnn = ArchitectureGNN(in_channels=feat_dim, edge_dim=edge_dim).to(device)
    return model, graph, film, gnn


@torch.enable_grad()
def client_phi_grad(model, graph, film, gnn, loader, n_batches, device, proto):
    """Mean raw d(CE)/d(phi) over n_batches at the gnn's current params."""
    # populate functional features (dims 16-18) with a warmup pass, then refresh
    from unifiedfl.models.zoo import FAMILY_TARGETS as FT
    fs = None
    if graph.feat_dim >= 20:
        from unifiedfl.training.func_stats import FunctionalStats
        fs = FunctionalStats()
    refresh_graph_features(graph, fs)

    model.train()
    for p in gnn.parameters():
        if p.grad is not None:
            p.grad = None
    node, gemb = gnn(graph.data)
    film.update_embeddings(node, gemb, graph.layer_to_node_idx)
    fam = graph.model_name
    film.register_hooks(model, node, graph.layer_to_node_idx, gemb)
    if fs is not None:
        fs.register(model, FT[fam])

    acc = None
    seen = 0
    try:
        it = iter(loader)
        for _ in range(n_batches):
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(loader); x, y = next(it)
            x, y = x.to(device), y.to(device)
            for p in gnn.parameters():
                if p.grad is not None:
                    p.grad = None
            # fresh GAT forward each batch so grad flows loss->FiLM->phi
            node, gemb = gnn(graph.data)
            film.update_embeddings(node, gemb, graph.layer_to_node_idx)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            g = flat_grad(gnn)
            acc = g if acc is None else acc + g
            seen += 1
    finally:
        film.remove_hooks()
        if fs is not None:
            fs.remove()
    return acc / max(seen, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    run = Path(args.run_dir)
    cfg = json.loads((run / "config.json").read_text())
    families = [f.strip() for f in cfg["clients"].split(",")]
    fracs = [float(x) for x in cfg["fracs"].split(",")]
    data = load_federated_pathmnist(DATA, len(families), cfg["alpha"], fracs,
                                    cfg["seed"], public_size=cfg.get("public_size", 0))
    proto = cfg["method"] == "unifiedproto"

    # rebuild clients + load snapshots; collect GAT snapshots + weights
    clients, gnn_states, weights = [], [], []
    for k, fam in enumerate(families):
        model, graph, film, gnn = build_client(cfg, fam, data.num_classes, device)
        snap = torch.load(run / "fed_final" / f"client_{k}" / "snapshot.pt",
                          map_location=device, weights_only=True)
        model.load_state_dict(snap["model"]); film.load_state_dict(snap["film"])
        gnn.load_state_dict(snap["gnn"])
        clients.append((model, graph, film, gnn))
        gnn_states.append(snap["gnn"]); weights.append(float(data.clients[k].train_idx.size))

    # common phi = sample-weighted average of client GAT snapshots
    tot = sum(weights)
    phi = {key: sum(gs[key].float() * (w / tot) for gs, w in zip(gnn_states, weights))
           for key in gnn_states[0]}
    for _, _, _, gnn in clients:
        gnn.load_state_dict(phi)

    mixture = DataLoader(data.global_test_dataset(), batch_size=cfg["batch_size"],
                         shuffle=True, num_workers=0)

    grads_mix, grads_own = [], []
    for k, (model, graph, film, gnn) in enumerate(clients):
        grads_mix.append(client_phi_grad(model, graph, film, gnn, mixture,
                                         args.batches, device, proto))
        own = DataLoader(data.client_dataset(k, "train", augment=False),
                         batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
        grads_own.append(client_phi_grad(model, graph, film, gnn, own,
                                         args.batches, device, proto))

    G = torch.stack(grads_mix)                       # [K, |phi|]
    w = torch.tensor(weights, device=G.device, dtype=G.dtype) / tot
    mean = (w[:, None] * G).sum(0)
    zeta_arch2 = float((w * (G - mean).pow(2).sum(1)).sum())
    norms = G.norm(dim=1)
    cos = []
    for i in range(len(clients)):
        for j in range(i + 1, len(clients)):
            cos.append(float(torch.dot(G[i], G[j]) / (norms[i] * norms[j] + 1e-12)))
    zeta_data = [float((grads_own[k] - grads_mix[k]).norm()) for k in range(len(clients))]

    out = {
        "run": run.name, "families": families, "batches": args.batches,
        "zeta_arch_sq": zeta_arch2, "zeta_arch": zeta_arch2 ** 0.5,
        "mean_grad_norm": float(norms.mean()),
        "mean_pairwise_cos": float(np.mean(cos)),
        "zeta_data_per_client": [round(z, 5) for z in zeta_data],
        "zeta_data_mean": float(np.mean(zeta_data)),
    }
    (run / "zeta_probe.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
