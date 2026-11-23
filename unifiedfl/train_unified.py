"""Unified federated training over heterogeneous vision backbones.

Methods
-------
unified : shared 3-layer GAT over architecture graphs, private FiLM, FedAvg
          on the GAT only (sample-size weighted) — the UniEdu mechanism
          ported to vision.
nofed   : identical mechanism but the GAT is never aggregated (ablation —
          isolates the *sharing*).
local   : plain per-client backbone training, no GNN/FiLM (Indiv baseline).

Instrumentation: per round, per-client GAT update vectors
Delta_k = phi_k - phi_broadcast are logged as pairwise cosine similarities
and L2 norms — the measured shared-gradient-dissimilarity (zeta) proxy for
the theory section.

Usage (smoke):
    python -m unifiedfl.train_unified --out-dir runs/smoke \
        --clients simplecnn,mixer_s --rounds 2 --max-train-per-client 200
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from unifiedfl.data.pathmnist import load_federated_pathmnist
from unifiedfl.models.film_adapter import FiLMAdapter
from unifiedfl.models.gnn import ArchitectureGNN
from unifiedfl.models.graph_constructor import build_graph
from unifiedfl.models.zoo import build_model, count_params, film_d_model
from unifiedfl.training.common import final_evaluation, save_snapshot
from unifiedfl.training.losses import balanced_ce, local_log_prior
from unifiedfl.training.proto import (
    ProtoModel,
    aggregate_prototypes,
    compute_local_prototypes,
    proto_regularizer,
)
from unifiedfl.training.trainer import FederatedClient, TrainConfig, train_round

DEFAULT_DATA = "data/pathmnist.npz"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["pathmnist", "ham10000", "mimiccxr"], default="pathmnist")
    p.add_argument("--mimic-target", default="cardiomegaly",
                   help="MIMIC-CXR binary target: a finding name or 'abnormal'.")
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--method",
                   choices=["unified", "nofed", "local", "unifiedproto"],
                   default="unified",
                   help="unifiedproto = unified + FedProto's class-prototype "
                        "channel (information-budget ablation: head-to-head "
                        "fair vs fedproto)")
    p.add_argument("--balanced-loss", action="store_true",
                   help="Balanced Softmax on the client's LOCAL class prior "
                        "(Ren et al. 2020): head learns the prior-free posterior "
                        "instead of collapsing to the local majority class. "
                        "Inference still uses raw logits.")
    p.add_argument("--proto-dim", type=int, default=128)
    p.add_argument("--proto-lambda", type=float, default=1.0)
    p.add_argument("--clients", default="simplecnn,vgg9,resnet18,vit_tiny,mixer_s",
                   help="comma-separated family list; order = client id")
    p.add_argument("--fracs", default="0.05,0.10,0.20,0.30,0.35",
                   help="expected data share per client (sums to 1); "
                        "pairs smallest net with least data")
    p.add_argument("--alpha", type=float, default=0.3, help="Dirichlet concentration")
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr-backbone", type=float, default=1e-3)
    p.add_argument("--lr-gnn", type=float, default=1e-3)
    p.add_argument("--lr-film", type=float, default=1e-3)
    p.add_argument("--lr-alpha", type=float, default=0.0,
                   help="LR for the FiLM gate alpha; 0 = use lr-film (E1 protocol)")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--wd-cond", type=float, default=0.01,
                   help="weight decay on GAT/FiLM/alpha; 0.01 = E1 protocol, "
                        "0 stops decay from suppressing the gate + cleans zeta")
    p.add_argument("--select-by", choices=["acc", "loss"], default="acc",
                   help="best-snapshot criterion; 'loss' avoids val-acc "
                        "saturation on skewed shards (later rounds win ties)")
    # ── v3 design improvements (all default OFF = v2 protocol) ──────────────
    p.add_argument("--feat-norm", action="store_true",
                   help="per-dim z-score of graph node features over nodes")
    p.add_argument("--alpha-per-block", action="store_true",
                   help="one zero-init FiLM gate per hooked block")
    p.add_argument("--func-feats", action="store_true",
                   help="20-dim schema: live activation mean/std + grad RMS "
                        "EMAs as dynamic node features (dims 16..18)")
    p.add_argument("--rich-edges", action="store_true",
                   help="hierarchy + block-highway edges on top of the chain")
    p.add_argument("--graph-topo", choices=["chain", "rich", "dataflow"],
                   default=None,
                   help="graph topology; 'dataflow' = torch.fx-traced "
                        "computation graph with typed edges (real skip/"
                        "residual structure). Default: chain (rich if "
                        "--rich-edges)")
    p.add_argument("--batches-per-round", type=int, default=0,
                   help=">0: fixed local step budget per round (cycling "
                        "loader; equalizes compute, shrinks tau)")
    p.add_argument("--phi-sgd", action="store_true",
                   help="SGD+momentum on the GAT (gradient-gated update "
                        "magnitudes, per theory Remark on Adam)")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--refresh-every", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--public-size", type=int, default=4500,
                   help="held out before partitioning (unused by this method, "
                        "but carved identically so client shards match the "
                        "fedmd baseline at the same seed)")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--max-train-per-client", type=int, default=0,
                   help="smoke-test cap on per-client train samples (0 = full)")
    return p.parse_args()


def flat_state(sd: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([v.detach().float().flatten().cpu() for v in sd.values()])


def fedavg(states: List[Dict[str, torch.Tensor]], weights: List[float]) -> Dict[str, torch.Tensor]:
    total = sum(weights)
    out: Dict[str, torch.Tensor] = {}
    for key in states[0]:
        out[key] = sum(sd[key].detach().float() * (w / total)
                       for sd, w in zip(states, weights))
    return out


def zeta_stats(deltas: List[torch.Tensor]) -> Dict[str, float]:
    """Pairwise cosine similarity + norm stats of per-client phi updates."""
    norms = [d.norm().item() for d in deltas]
    cos: List[float] = []
    for i in range(len(deltas)):
        for j in range(i + 1, len(deltas)):
            denom = max(deltas[i].norm().item() * deltas[j].norm().item(), 1e-12)
            cos.append(float(torch.dot(deltas[i], deltas[j]).item() / denom))
    mean_delta = torch.stack(deltas).mean(dim=0)
    disp = float(np.mean([ (d - mean_delta).norm().item() ** 2 for d in deltas ]))
    return {
        "mean_pairwise_cos": float(np.mean(cos)) if cos else float("nan"),
        "min_pairwise_cos": float(np.min(cos)) if cos else float("nan"),
        "mean_update_norm": float(np.mean(norms)),
        "update_dispersion": disp,   # E_k ||Delta_k - mean Delta||^2  (zeta^2 proxy)
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    families = [f.strip() for f in args.clients.split(",") if f.strip()]
    fracs = [float(f) for f in args.fracs.split(",")]
    assert len(fracs) == len(families), "--fracs must match --clients length"

    out_dir = Path(args.out_dir)
    (out_dir / "results" / "best").mkdir(parents=True, exist_ok=True)
    (out_dir / "fed_best").mkdir(exist_ok=True)
    (out_dir / "fed_final").mkdir(exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    if args.dataset == "ham10000":
        from unifiedfl.data.ham10000 import DEFAULT_DATA as HAM_DATA
        from unifiedfl.data.ham10000 import load_federated_ham10000
        data_path = HAM_DATA if args.data == DEFAULT_DATA else args.data
        data = load_federated_ham10000(data_path, len(families), args.alpha, fracs,
                                       args.seed, public_size=args.public_size)
    elif args.dataset == "mimiccxr":
        from unifiedfl.data.mimiccxr import _cache_path, load_federated_mimiccxr
        data_path = _cache_path(args.mimic_target) if args.data == DEFAULT_DATA else args.data
        data = load_federated_mimiccxr(data_path, len(families), args.alpha, fracs,
                                       args.seed, public_size=args.public_size,
                                       target=args.mimic_target)
    else:
        data = load_federated_pathmnist(args.data, len(families), args.alpha, fracs,
                                        args.seed, public_size=args.public_size)
    np.save(out_dir / "partition_proportions.npy", data.proportions)

    cfg = TrainConfig(
        local_epochs=args.local_epochs, batch_size=args.batch_size,
        lr_backbone=args.lr_backbone, lr_gnn=args.lr_gnn, lr_film=args.lr_film,
        lr_alpha=args.lr_alpha, weight_decay=args.weight_decay,
        wd_cond=args.wd_cond, grad_clip=args.grad_clip,
        warmup_ratio=args.warmup_ratio, refresh_every=args.refresh_every,
        num_workers=args.num_workers, augment=not args.no_augment,
        func_feats=args.func_feats, batches_per_round=args.batches_per_round,
        phi_sgd=args.phi_sgd,
    )
    feat_dim = 20 if args.func_feats else 16
    graph_topo = args.graph_topo or ("rich" if args.rich_edges else "chain")
    gat_edge_dim = 3 if graph_topo == "dataflow" else None
    conditioned = args.method in ("unified", "nofed", "unifiedproto")
    use_proto = args.method == "unifiedproto"
    aggregate_phi = args.method in ("unified", "unifiedproto")

    # ── Build clients ─────────────────────────────────────────────────────────
    server_gnn = (ArchitectureGNN(in_channels=feat_dim, edge_dim=gat_edge_dim)
                  .to(device) if conditioned else None)
    clients: List[FederatedClient] = []
    for k, family in enumerate(families):
        model = build_model(family, data.num_classes)
        if use_proto:
            model = ProtoModel(model, args.proto_dim, data.num_classes)
        model = model.to(device)
        train_ds = data.client_dataset(k, "train", augment=cfg.augment)
        if args.max_train_per_client and len(train_ds) > args.max_train_per_client:
            keep = data.clients[k].train_idx[: args.max_train_per_client]
            data.clients[k].train_idx = keep
            train_ds = data.client_dataset(k, "train", augment=cfg.augment)
        client = FederatedClient(
            client_id=k, family=family, model=model, device=device,
            train_ds=train_ds, val_ds=data.client_dataset(k, "val"),
            n_train=len(train_ds),
        )
        if conditioned:
            client.graph = build_graph(
                model, family, device, feat_dim=feat_dim,
                normalize=args.feat_norm, topology=graph_topo)
            n_alpha = 1
            if args.alpha_per_block:
                from unifiedfl.models.zoo import FAMILY_TARGETS
                n_alpha = sum(1 for m in model.modules()
                              if isinstance(m, FAMILY_TARGETS[family]))
            client.film = FiLMAdapter(
                d_model=film_d_model(model, family), model_family=family,
                n_alpha=n_alpha,
            ).to(device)
            client.gnn = ArchitectureGNN(in_channels=feat_dim,
                                         edge_dim=gat_edge_dim).to(device)
            client.gnn.load_state_dict(server_gnn.state_dict())
            if args.func_feats:
                from unifiedfl.training.func_stats import FunctionalStats
                client.func_stats = FunctionalStats()
        clients.append(client)
        print(f"client {k}: {family:10s} params={count_params(model)/1e6:6.2f}M "
              f"train={client.n_train} val={len(client.val_ds)} "
              f"graph_nodes={client.graph.num_nodes if client.graph else '-'}")

    # Balanced Softmax needs each client's LOCAL class prior — exactly what the
    # Dirichlet partition skews. Computed once from the client's own shard.
    log_priors: Dict[int, torch.Tensor] = {}
    if args.balanced_loss:
        for c in clients:
            yk = data.train_labels[data.clients[c.client_id].train_idx]
            log_priors[c.client_id] = local_log_prior(yk, data.num_classes, device)

    # ── Federation rounds ─────────────────────────────────────────────────────
    global_proto = None      # unifiedproto: Eq.7-aggregated class prototypes
    proto_mask = None
    log: List[Dict] = []
    # Selection score: lower is better. 'acc' keeps the E1 protocol (strict
    # improvement); 'loss' uses val NLL with later rounds winning ties, so
    # saturated shards do not freeze at round 1.
    best_score = [float("inf")] * len(clients)
    best_round = [0] * len(clients)
    for t in range(1, args.rounds + 1):
        t0 = time.time()
        phi_before = flat_state(server_gnn.state_dict()) if conditioned else None

        round_rec: Dict = {"round": t, "clients": {}}
        deltas: List[torch.Tensor] = []
        proto_sums = torch.zeros(data.num_classes, args.proto_dim) if use_proto else None
        proto_counts = torch.zeros(data.num_classes) if use_proto else None
        for client in clients:
            if aggregate_phi:
                client.gnn.load_state_dict(server_gnn.state_dict())

            lp = log_priors.get(client.client_id)
            loss_fn = None
            if use_proto and global_proto is not None:
                gp, gm = global_proto.to(device), proto_mask.to(device)

                def loss_fn(model, x, y, gp=gp, gm=gm, lp=lp):
                    feats = model.features(x)
                    logits = model.head(feats)
                    ce = (balanced_ce(logits, y, lp) if lp is not None
                          else F.cross_entropy(logits, y))
                    return ce + args.proto_lambda * proto_regularizer(feats, y, gp, gm)
            elif lp is not None:
                # non-proto methods expose only the plain forward
                def loss_fn(model, x, y, lp=lp):
                    return balanced_ce(model(x), y, lp)

            stats = train_round(client, cfg, t, loss_fn=loss_fn)
            if use_proto:
                s, c = compute_local_prototypes(
                    client, data, cfg, args.proto_dim, data.num_classes)
                proto_sums += s
                proto_counts += c
            round_rec["clients"][client.client_id] = {
                "family": client.family, **{k2: float(v) for k2, v in stats.items()}
            }
            if conditioned:
                deltas.append(flat_state(client.gnn.state_dict()) - phi_before)

            # Track personalized best round.
            cid = client.client_id
            if args.select_by == "loss":
                score = stats["val_loss"]
                improved = score <= best_score[cid]
            else:
                score = -stats["val_acc"]
                improved = score < best_score[cid]
            if improved:
                best_score[cid] = score
                best_round[cid] = t
                save_snapshot(out_dir, "fed_best", client,
                              extra={"protos": global_proto,
                                     "proto_mask": proto_mask} if use_proto else None)

        if conditioned and deltas:
            round_rec["zeta"] = zeta_stats(deltas)
        if aggregate_phi:
            new_phi = fedavg([c.gnn.state_dict() for c in clients],
                             [float(c.n_train) for c in clients])
            server_gnn.load_state_dict(new_phi)
        if use_proto:
            global_proto, proto_mask = aggregate_prototypes(proto_sums, proto_counts)
            round_rec["proto_norm_mean"] = float(
                global_proto[proto_mask].norm(dim=1).mean())

        round_rec["seconds"] = round(time.time() - t0, 1)
        log.append(round_rec)
        (out_dir / "training_log.json").write_text(json.dumps(log, indent=2))
        accs = " ".join(f"{c.client_id}:{round_rec['clients'][c.client_id]['val_acc']:.3f}"
                        for c in clients)
        print(f"round {t:3d}/{args.rounds}  val_acc[{accs}]  "
              f"({round_rec['seconds']}s)", flush=True)

    # ── Final snapshot + evaluation at each client's best round ──────────────
    for client in clients:
        save_snapshot(out_dir, "fed_final", client,
                      extra={"protos": global_proto,
                             "proto_mask": proto_mask} if use_proto else None)
    final_evaluation(clients, data, cfg, out_dir, best_round,
                     {"method": args.method, "alpha": args.alpha})
    print(f"done -> {out_dir}")


if __name__ == "__main__":
    main()
