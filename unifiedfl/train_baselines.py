"""Baselines for the unified federation, sharing the data pipeline, round
budget, best-val selection, and results layout of train_unified.py.

centralized : privacy-violating upper bound — each family trained on the
              POOLED union of all client shards (public split excluded),
              best epoch by pooled-val accuracy, evaluated per client shard.
fedproto    : FedProto (Tan et al., AAAI 2022), PAPER-faithful implementation:
              local loss = CE + lambda * L_R with the prototype-level
              regularizer of Eq. 8 (distance between the batch's class-mean
              embeddings and the global prototypes — NOT the per-sample MSE
              found in the official code, which additionally contracts
              within-class variance); global prototypes aggregated with
              per-class sample-count weighting (Eq. 7 — the official code
              instead uses an unweighted client mean); local prototypes are
              class-mean embeddings over the client's local data, computed in
              a clean eval-mode pass. One documented adaptation required by
              our setting: backbone feature widths differ across clients
              (256/512/512/192/192), so each client adds a private
              Linear(feat_dim -> proto_dim) projection defining the shared
              prototype space. Inference uses each client's decision head.
              No public data.
fedmd       : FedMD-style text-free consensus distillation (Li & Wang 2019) —
              a class-balanced public split (held out before partitioning) is
              scored by every client each round; clients distill toward the
              averaged logits (KD with temperature) before their local CE
              epochs. Shared label space makes logit averaging valid here
              (unlike the NLP setting).

Usage (smoke):
    python -m unifiedfl.train_baselines --method fedproto \
        --out-dir runs/_smoke_fedproto --clients simplecnn,mixer_s \
        --fracs 0.4,0.6 --rounds 2 --max-train-per-client 200
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from unifiedfl.data.pathmnist import load_federated_pathmnist
from unifiedfl.models.zoo import build_model, count_params
from unifiedfl.training.common import final_evaluation, own_class_eval, save_snapshot
from unifiedfl.training.losses import balanced_ce, local_log_prior
from unifiedfl.training.proto import (
    MRLModel,
    ProtoModel,
    aggregate_prototypes,
    compute_local_prototypes,
    proto_regularizer,
)
from unifiedfl.training.trainer import (
    FederatedClient,
    TrainConfig,
    _cosine_warmup,
    evaluate_probs,
    train_round,
)

DEFAULT_DATA = "data/pathmnist.npz"


def selection_update(select_by: str, stats: Dict, best_score: float):
    """(score, improved) under the chosen criterion — 'loss' lets later
    rounds win ties so saturated shards don't freeze at round 1."""
    if select_by == "loss":
        score = stats["val_loss"]
        return score, score <= best_score
    score = -stats["val_acc"]
    return score, score < best_score


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["pathmnist", "ham10000", "mimiccxr"], default="pathmnist")
    p.add_argument("--mimic-target", default="cardiomegaly",
                   help="MIMIC-CXR binary target: a finding name or 'abnormal'.")
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--balanced-loss", action="store_true",
                   help="Balanced Softmax on the local class prior (Ren et al. "
                        "2020); inference still uses raw logits.")
    p.add_argument("--method",
                   choices=["centralized", "fedproto", "fedmd", "fedgh", "fedtgp", "fedmrl"],
                   required=True)
    # fedmrl (Yi et al., NeurIPS 2024; HtFLlib clientmrl.py): shared small network G of family --mrl-global,
    # representations pooled to d1 (shared) and d2 (private), per-client projector d1+d2 -> d2
    p.add_argument("--mrl-global", default="cnn_a", help="FedMRL: family of the shared small network G")
    p.add_argument("--mrl-d1", type=int, default=128, help="FedMRL: shared representation width (paper sweep 100-500, HtFLlib 128)")
    p.add_argument("--mrl-d2", type=int, default=512, help="FedMRL: private representation width (paper 500, HtFLlib 512)")
    # fedgh: eta_theta, the global prediction header learning rate (paper: 0.01,
    # SGD; the paper reports FedGH is insensitive to this value)
    p.add_argument("--gh-lr", type=float, default=0.01)
    # fedtgp: defaults from the official main.py argparse
    # (github.com/TsingZ0/FedTGP). server_epochs there is 1000 over the whole
    # uploaded-prototype set; that set is tiny (<= n_clients * n_classes rows)
    # so this stays cheap. tgp-lr and tgp-hidden are not exposed in the public
    # main.py, so we take the structural convention: SGD at 0.01 and a hidden
    # width equal to the feature dimension.
    p.add_argument("--lamda", type=float, default=1.0,
                   help="FedTGP prototype-regularisation weight (paper default 1.0)")
    p.add_argument("--margin-threshold", type=float, default=100.0,
                   help="FedTGP margin cap `margin_threthold` (paper default 100.0)")
    p.add_argument("--server-epochs", type=int, default=1000,
                   help="FedTGP server-side prototype training steps (paper 1000)")
    p.add_argument("--tgp-lr", type=float, default=0.01)
    p.add_argument("--tgp-batch", type=int, default=10)
    p.add_argument("--tgp-hidden", type=int, default=0,
                   help="0 = use proto_dim")
    # NMI protocol: 3-fold CV with feature-clustered clients (data/medmnist_kfold.py)
    p.add_argument("--npz", default="", help="NMI: MedMNIST-style .npz (with --splits)")
    p.add_argument("--splits", default="", help="NMI: split file; overrides --dataset/--alpha/--fracs")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--own-class-eval", default="", help="no training: evaluate this finished run's fed_best snapshots on "
                                                       "the clients' own tests, also masked to their classes")
    p.add_argument("--split-kind", choices=["noniid", "iid"], default="noniid")
    p.add_argument("--zoo", default="", help="NMI: zoo1 | zoo2 (overrides --clients)")
    p.add_argument("--clients", default="simplecnn,vgg9,resnet18,vit_tiny,mixer_s")
    p.add_argument("--fracs", default="0.05,0.10,0.20,0.30,0.35")
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr-backbone", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--max-train-per-client", type=int, default=0)
    p.add_argument("--select-by", choices=["acc", "loss"], default="acc",
                   help="best-snapshot criterion; 'loss' = val NLL, later "
                        "rounds win ties (matches train_unified)")
    # fedproto
    p.add_argument("--proto-dim", type=int, default=128)
    p.add_argument("--proto-lambda", type=float, default=1.0)
    # fedmd
    p.add_argument("--public-size", type=int, default=4500)
    # Equalises the local step budget with train_unified.py. Without this the
    # baselines run a full local epoch per round (~281 batches at frac 0.2)
    # while the unified methods run 134, so the head-to-head comparison would
    # silently hand the baselines ~2x the local compute.
    p.add_argument("--batches-per-round", type=int, default=0)
    p.add_argument("--distill-epochs", type=int, default=1)
    p.add_argument("--kd-temp", type=float, default=3.0)
    p.add_argument("--kd-lr", type=float, default=1e-3)
    return p.parse_args()


def build_clients(args, data, cfg, device, wrap_proto: bool) -> List[FederatedClient]:
    families = [f.strip() for f in args.clients.split(",") if f.strip()]
    clients: List[FederatedClient] = []
    in_ch, img = data.train_images.shape[-1], data.train_images.shape[1]
    for k, family in enumerate(families):
        model = build_model(family, data.num_classes, in_ch=in_ch, img=img)
        if wrap_proto:
            model = ProtoModel(model, args.proto_dim, data.num_classes)
        model = model.to(device)
        if args.max_train_per_client:
            keep = data.clients[k].train_idx[: args.max_train_per_client]
            data.clients[k].train_idx = keep
        train_ds = data.client_dataset(k, "train", augment=cfg.augment)
        clients.append(FederatedClient(
            client_id=k, family=family, model=model, device=device,
            train_ds=train_ds, val_ds=data.client_dataset(k, "val"),
            n_train=len(train_ds),
        ))
        print(f"client {k}: {family:10s} params={count_params(model)/1e6:6.2f}M "
              f"train={clients[-1].n_train}")
    return clients


# ── Centralized upper bound ───────────────────────────────────────────────────

def run_centralized(args, data, cfg, device, out_dir: Path) -> None:
    clients = build_clients(args, data, cfg, device, wrap_proto=False)
    pooled_train = data.pooled_dataset("train", augment=cfg.augment)
    pooled_val = data.pooled_dataset("val")
    print(f"pooled train={len(pooled_train)} val={len(pooled_val)}")

    # centralized pools every shard, so its prior is the GLOBAL train prior
    pooled_lp = None
    if args.balanced_loss:
        idx = np.concatenate([c.train_idx for c in data.clients])
        pooled_lp = local_log_prior(data.train_labels[idx], data.num_classes, device)

    log: List[Dict] = []
    best_score = [float("inf")] * len(clients)
    best_round = [0] * len(clients)
    for client in clients:                      # one family at a time
        loader = DataLoader(pooled_train, batch_size=cfg.batch_size, shuffle=True,
                            num_workers=cfg.num_workers,
                            pin_memory=device.type == "cuda")
        opt = torch.optim.AdamW(client.model.parameters(), lr=cfg.lr_backbone,
                                weight_decay=cfg.weight_decay)
        total = max(1, len(loader) * args.rounds)
        sched = _cosine_warmup(opt, max(1, int(cfg.warmup_ratio * total)), total)
        for epoch in range(1, args.rounds + 1):
            t0 = time.time()
            client.model.train()
            losses = []
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = (balanced_ce(client.model(x), y, pooled_lp)
                        if pooled_lp is not None
                        else F.cross_entropy(client.model(x), y))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(client.model.parameters(), cfg.grad_clip)
                opt.step()
                sched.step()
                losses.append(loss.item())
            pred = evaluate_probs(client, pooled_val, cfg)
            acc = float((pred["probs"].argmax(1) == pred["labels"]).mean())
            p_true = pred["probs"][np.arange(len(pred["labels"])), pred["labels"]]
            nll = float(-np.log(np.clip(p_true, 1e-12, None)).mean())
            score, improved = selection_update(
                args.select_by, {"val_acc": acc, "val_loss": nll},
                best_score[client.client_id])
            if improved:
                best_score[client.client_id] = score
                best_round[client.client_id] = epoch
                save_snapshot(out_dir, "fed_best", client)
            log.append({"family": client.family, "epoch": epoch,
                        "train_loss": float(np.mean(losses)), "pooled_val_acc": acc,
                        "seconds": round(time.time() - t0, 1)})
            (out_dir / "training_log.json").write_text(json.dumps(log, indent=2))
            print(f"[{client.family}] epoch {epoch:3d}/{args.rounds} "
                  f"loss={np.mean(losses):.4f} pooled_val={acc:.4f}", flush=True)
        save_snapshot(out_dir, "fed_final", client)

    final_evaluation(clients, data, cfg, out_dir, best_round,
                     {"method": "centralized", "alpha": args.alpha})


# ── FedProto ──────────────────────────────────────────────────────────────────

def run_fedproto(args, data, cfg, device, out_dir: Path) -> None:
    clients = build_clients(args, data, cfg, device, wrap_proto=True)
    num_classes = data.num_classes
    global_proto: Optional[torch.Tensor] = None      # (C, proto_dim)
    proto_mask: Optional[torch.Tensor] = None        # classes with a prototype

    log_priors: Dict[int, torch.Tensor] = {}
    if args.balanced_loss:
        for c in clients:
            yk = data.train_labels[data.clients[c.client_id].train_idx]
            log_priors[c.client_id] = local_log_prior(yk, num_classes, device)

    log: List[Dict] = []
    best_score = [float("inf")] * len(clients)
    best_round = [0] * len(clients)
    for t in range(1, args.rounds + 1):
        t0 = time.time()
        rec: Dict = {"round": t, "clients": {}}
        sums = torch.zeros(num_classes, args.proto_dim)
        counts = torch.zeros(num_classes)
        for client in clients:
            gp = global_proto.to(device) if global_proto is not None else None
            gm = proto_mask.to(device) if proto_mask is not None else None

            lp = log_priors.get(client.client_id)

            def loss_fn(model, x, y, gp=gp, gm=gm, lp=lp):
                feats = model.features(x)
                logits = model.head(feats)
                loss = (balanced_ce(logits, y, lp) if lp is not None
                        else F.cross_entropy(logits, y))
                if gp is not None:
                    loss = loss + args.proto_lambda * proto_regularizer(
                        feats, y, gp, gm)
                return loss

            stats = train_round(client, cfg, t, loss_fn=loss_fn)
            rec["clients"][client.client_id] = {"family": client.family,
                                                **{k: float(v) for k, v in stats.items()}}
            s, c = compute_local_prototypes(client, data, cfg, args.proto_dim, num_classes)
            sums += s
            counts += c
            score, improved = selection_update(args.select_by, stats,
                                               best_score[client.client_id])
            if improved:
                best_score[client.client_id] = score
                best_round[client.client_id] = t
                save_snapshot(out_dir, "fed_best", client,
                              extra={"protos": global_proto,
                                     "proto_mask": proto_mask})

        global_proto, proto_mask = aggregate_prototypes(sums, counts)
        rec["proto_norm_mean"] = float(global_proto[proto_mask].norm(dim=1).mean())
        rec["seconds"] = round(time.time() - t0, 1)
        log.append(rec)
        (out_dir / "training_log.json").write_text(json.dumps(log, indent=2))
        accs = " ".join(f"{c.client_id}:{rec['clients'][c.client_id]['val_acc']:.3f}"
                        for c in clients)
        print(f"round {t:3d}/{args.rounds}  val_acc[{accs}]  ({rec['seconds']}s)",
              flush=True)

    for client in clients:
        save_snapshot(out_dir, "fed_final", client,
                      extra={"protos": global_proto, "proto_mask": proto_mask})
    final_evaluation(clients, data, cfg, out_dir, best_round,
                     {"method": "fedproto", "alpha": args.alpha,
                      "proto_dim": args.proto_dim, "proto_lambda": args.proto_lambda})


# ── FedTGP ────────────────────────────────────────────────────────────────────

class TrainableGlobalPrototypes(nn.Module):
    """Server-side generator of trainable global prototypes (FedTGP, AAAI 2024).

    Structure follows the official implementation
    (github.com/TsingZ0/FedTGP, system/flcore/servers/servertgp.py):
    class-id embedding -> Linear+ReLU -> Linear back into feature space."""

    def __init__(self, num_classes: int, feature_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(num_classes, feature_dim)
        self.hidden = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.ReLU())
        self.out = nn.Linear(hidden_dim, feature_dim)

    def forward(self, class_ids: torch.Tensor) -> torch.Tensor:
        return self.out(self.hidden(self.embed(class_ids)))


def run_fedtgp(args, data, cfg, device, out_dir: Path) -> None:
    """FedTGP (Zhang et al., AAAI 2024), as published.

    FedTGP keeps FedProto's client but replaces naive weighted-average global
    prototypes with prototypes *trained* on the server, using Adaptive-margin
    enhanced Contrastive Learning (ACL) to make them more separable while
    staying faithful to what the clients uploaded.

    Server (`update_TGP` in the official code): for `server_epochs` steps over
    the uploaded (prototype, class) pairs,
        dist   = ||uploaded_proto - TGP(c)||   for every class c      (B, C)
        margin = min(max_gap, margin_threthold)
        dist   = dist + one_hot(y) * margin        # push the TRUE class harder
        loss   = CrossEntropy(-dist, y)
    where `max_gap` is the largest, over classes, of the minimum distance from
    that class's averaged prototype to any other class's -- i.e. the margin
    adapts to how well separated the received prototypes already are.

    Client (`clienttgp.train`): CE + lamda * MSE(rep, global_proto[y]), the
    per-sample MSE form used by FedProto's official code.

    Adaptation (documented): the official code uses feature_dim 512; we use our
    shared `proto_dim` (128) because our backbones are far smaller. Server
    hidden width defaults to proto_dim. No public data is used.
    """
    clients = build_clients(args, data, cfg, device, wrap_proto=True)
    C = data.num_classes
    hidden = args.tgp_hidden if args.tgp_hidden > 0 else args.proto_dim
    tgp = TrainableGlobalPrototypes(C, args.proto_dim, hidden).to(device)
    tgp_opt = torch.optim.SGD(tgp.parameters(), lr=args.tgp_lr)
    all_ids = torch.arange(C, device=device)

    global_proto: Optional[torch.Tensor] = None      # (C, proto_dim)
    proto_mask: Optional[torch.Tensor] = None

    log_priors: Dict[int, torch.Tensor] = {}
    if args.balanced_loss:
        for c in clients:
            yk = data.train_labels[data.clients[c.client_id].train_idx]
            log_priors[c.client_id] = local_log_prior(yk, C, device)

    log: List[Dict] = []
    best_score = [float("inf")] * len(clients)
    best_round = [0] * len(clients)
    for t in range(1, args.rounds + 1):
        t0 = time.time()
        rec: Dict = {"round": t, "clients": {}}
        up_protos, up_labels = [], []          # uploaded (prototype, class)
        cls_sums = torch.zeros(C, args.proto_dim)
        cls_counts = torch.zeros(C)

        for client in clients:
            gp = global_proto.to(device) if global_proto is not None else None
            gm = proto_mask.to(device) if proto_mask is not None else None
            lp = log_priors.get(client.client_id)

            def loss_fn(model, x, y, gp=gp, gm=gm, lp=lp):
                feats = model.features(x)
                logits = model.head(feats)
                loss = (balanced_ce(logits, y, lp) if lp is not None
                        else F.cross_entropy(logits, y))
                if gp is not None:
                    # per-sample MSE to the trainable global prototype of its class
                    keep = gm[y]
                    if bool(keep.any()):
                        loss = loss + args.lamda * F.mse_loss(feats[keep], gp[y[keep]])
                return loss

            stats = train_round(client, cfg, t, loss_fn=loss_fn)
            rec["clients"][client.client_id] = {"family": client.family,
                                                **{k: float(v) for k, v in stats.items()}}

            s, c = compute_local_prototypes(client, data, cfg, args.proto_dim, C)
            present = torch.nonzero(c > 0).flatten()
            for cls in present.tolist():
                up_protos.append(s[cls] / c[cls])
                up_labels.append(cls)
            cls_sums += s
            cls_counts += c

            score, improved = selection_update(args.select_by, stats,
                                               best_score[client.client_id])
            if improved:
                best_score[client.client_id] = score
                best_round[client.client_id] = t
                save_snapshot(out_dir, "fed_best", client,
                              extra={"protos": global_proto, "proto_mask": proto_mask})

        # ---- server: adaptive margin from the received prototypes ----
        avg, avg_mask = aggregate_prototypes(cls_sums, cls_counts)
        avg_d = avg.to(device)
        seen = torch.nonzero(avg_mask).flatten().tolist()
        gap = torch.full((C,), 1e9, device=device)
        for i in seen:
            for j in seen:
                if i < j:
                    d = torch.norm(avg_d[i] - avg_d[j], p=2)
                    gap[i] = torch.minimum(gap[i], d)
                    gap[j] = torch.minimum(gap[j], d)
        finite = gap[gap < 1e9]
        max_gap = float(finite.max()) if finite.numel() else 0.0
        margin = min(max_gap, args.margin_threshold)

        # ---- server: train the global prototypes with the ACL loss ----
        P = torch.stack(up_protos).to(device)
        Y = torch.tensor(up_labels, device=device)
        tgp_losses = []
        for _ in range(args.server_epochs):
            perm = torch.randperm(len(Y), device=device)
            for i in range(0, len(Y), args.tgp_batch):
                idx = perm[i:i + args.tgp_batch]
                protos_all = tgp(all_ids)                     # (C, d)
                dist = torch.cdist(P[idx], protos_all)        # (B, C)
                dist = dist + F.one_hot(Y[idx], C).float() * margin
                loss = F.cross_entropy(-dist, Y[idx])
                tgp_opt.zero_grad(); loss.backward(); tgp_opt.step()
                tgp_losses.append(float(loss.item()))

        with torch.no_grad():
            global_proto = tgp(all_ids).detach().cpu()
        proto_mask = torch.ones(C, dtype=torch.bool)   # TGP defines every class

        rec["tgp_loss"] = float(np.mean(tgp_losses)) if tgp_losses else float("nan")
        rec["margin"] = margin
        rec["max_gap"] = max_gap
        rec["n_classes_seen"] = len(seen)
        rec["n_uploaded_protos"] = int(len(Y))
        rec["seconds"] = round(time.time() - t0, 1)
        log.append(rec)
        (out_dir / "training_log.json").write_text(json.dumps(log, indent=2))
        accs = " ".join(f"{c.client_id}:{rec['clients'][c.client_id]['val_acc']:.3f}"
                        for c in clients)
        print(f"round {t:3d}/{args.rounds}  val_acc[{accs}]  "
              f"tgp_loss={rec['tgp_loss']:.4f} margin={margin:.3f} "
              f"({rec['seconds']}s)", flush=True)

    for client in clients:
        save_snapshot(out_dir, "fed_final", client,
                      extra={"protos": global_proto, "proto_mask": proto_mask})
    final_evaluation(clients, data, cfg, out_dir, best_round,
                     {"method": "fedtgp", "alpha": args.alpha,
                      "proto_dim": args.proto_dim, "lamda": args.lamda,
                      "margin_threshold": args.margin_threshold})


# ── FedGH ─────────────────────────────────────────────────────────────────────

def run_fedgh(args, data, cfg, device, out_dir: Path) -> None:
    """FedGH (Yi et al., ACM MM 2023), Algorithm 1, implemented as published.

    Model split (paper Sec. 3.1): f(w_k) = F_k(phi_k) o H(theta), a HETEROGENEOUS
    feature extractor F_k feeding a HOMOGENEOUS prediction header H shared by all
    clients. Our ProtoModel already has exactly this shape: backbone + proj is
    F_k (mapping any backbone to the common proto_dim representation space), and
    `head` (Linear proto_dim -> num_classes) is H.

    Each round (Algorithm 1):
      client k: replace local header with the global header theta^{t-1};
                train the spliced model locally (plain CE, Eq. 6);
                compute the Local Averaged Representation (LAR) per class,
                R^{t,s}_k = mean of F_k(x) over that client's samples of class s
                (Eq. 3 -- this is exactly `compute_local_prototypes`);
                upload the LARs and their class labels.
      server:   for each client in client-id order, take that client's LARs as a
                batch and do ONE SGD step on the global header against the true
                class labels (Eq. 4). The paper endorses this mini-batch variant
                explicitly. lr eta_theta = 0.01 by default; the paper reports
                FedGH is insensitive to it.

    Returned models are each client's own post-local-training model (Algorithm 1
    'Return'), so evaluation uses the client's local header, not the global one.
    No public data is used.
    """
    clients = build_clients(args, data, cfg, device, wrap_proto=True)
    num_classes = data.num_classes

    # H(theta): the shared global prediction header, same shape as every
    # client's ProtoModel head (all clients share proto_dim and num_classes).
    global_head = nn.Linear(args.proto_dim, num_classes).to(device)
    head_opt = torch.optim.SGD(global_head.parameters(), lr=args.gh_lr)

    log_priors: Dict[int, torch.Tensor] = {}
    if args.balanced_loss:
        for c in clients:
            yk = data.train_labels[data.clients[c.client_id].train_idx]
            log_priors[c.client_id] = local_log_prior(yk, num_classes, device)

    log: List[Dict] = []
    best_score = [float("inf")] * len(clients)
    best_round = [0] * len(clients)
    for t in range(1, args.rounds + 1):
        t0 = time.time()
        rec: Dict = {"round": t, "clients": {}}
        uploads = []                       # (LAR tensor, labels) per client, in id order

        for client in clients:
            # (Alg.1) receive theta^{t-1} and splice it in as the local header
            client.model.head.load_state_dict(global_head.state_dict())

            lp = log_priors.get(client.client_id)
            loss_fn = None
            if lp is not None:
                def loss_fn(model, x, y, lp=lp):      # noqa: E306
                    return balanced_ce(model(x), y, lp)
            stats = train_round(client, cfg, t, loss_fn=loss_fn)
            rec["clients"][client.client_id] = {"family": client.family,
                                                **{k: float(v) for k, v in stats.items()}}

            # (Eq.3) class-averaged representations on the trained local model
            s, c = compute_local_prototypes(client, data, cfg, args.proto_dim, num_classes)
            present = c > 0
            if present.any():
                lar = (s[present] / c[present].unsqueeze(1)).to(device)
                labels = torch.nonzero(present).flatten().to(device)
                uploads.append((lar, labels))

            score, improved = selection_update(args.select_by, stats,
                                               best_score[client.client_id])
            if improved:
                best_score[client.client_id] = score
                best_round[client.client_id] = t
                save_snapshot(out_dir, "fed_best", client)

        # (Eq.4) server: one SGD step per client's LAR batch, in client-id order
        head_losses = []
        for lar, labels in uploads:
            head_opt.zero_grad()
            loss = F.cross_entropy(global_head(lar), labels)
            loss.backward()
            head_opt.step()
            head_losses.append(float(loss.item()))

        rec["gh_loss"] = float(np.mean(head_losses)) if head_losses else float("nan")
        rec["seconds"] = round(time.time() - t0, 1)
        log.append(rec)
        (out_dir / "training_log.json").write_text(json.dumps(log, indent=2))
        accs = " ".join(f"{c.client_id}:{rec['clients'][c.client_id]['val_acc']:.3f}"
                        for c in clients)
        print(f"round {t:3d}/{args.rounds}  val_acc[{accs}]  "
              f"gh_loss={rec['gh_loss']:.4f}  ({rec['seconds']}s)", flush=True)

    for client in clients:
        save_snapshot(out_dir, "fed_final", client)
    final_evaluation(clients, data, cfg, out_dir, best_round,
                     {"method": "fedgh", "alpha": args.alpha,
                      "proto_dim": args.proto_dim, "gh_lr": args.gh_lr})


# ── FedMRL: federated model-heterogeneous Matryoshka representation learning ──

def _val_stats(client, cfg) -> Dict[str, float]:
    """Validation loss and accuracy of the client's current model (same formula as train_round)."""
    val = evaluate_probs(client, client.val_ds, cfg)
    n_val = len(val["labels"])
    if not n_val:
        return {"val_acc": float("nan"), "val_loss": float("nan")}
    p_true = val["probs"][np.arange(n_val), val["labels"]]
    return {"val_acc": float((val["probs"].argmax(axis=1) == val["labels"]).mean()),
            "val_loss": float(-np.log(np.clip(p_true, 1e-12, None)).mean())}


@torch.no_grad()
def _global_head_eval(client, dataset, cfg, num_classes) -> Dict:
    """Metrics of the global head (first d1 entries of the projected representation) on a dataset."""
    from unifiedfl.evaluation.metrics import classification_metrics
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    client.model.eval()
    probs, labels = [], []
    for x, y in loader:
        _, out_g = client.model.forward_both(x.to(client.device))
        probs.append(torch.softmax(out_g.float(), dim=1).cpu().numpy())
        labels.append(y.numpy())
    if not probs:
        return {}
    return classification_metrics(np.concatenate(labels), np.concatenate(probs), num_classes)


def build_mrl_clients(args, data, cfg, device) -> List[FederatedClient]:
    """FedMRL clients: the private network F_k, a copy of the shared network G (args.mrl_global) and the projector
    P_k in one MRLModel. Used by run_fedmrl and by the own-class evaluation of a finished FedMRL run."""
    families = [f.strip() for f in args.clients.split(",") if f.strip()]
    in_ch, img = data.train_images.shape[-1], data.train_images.shape[1]
    K = data.num_classes
    clients: List[FederatedClient] = []
    for k, family in enumerate(families):
        model = MRLModel(build_model(family, K, in_ch=in_ch, img=img),
                         build_model(args.mrl_global, K, in_ch=in_ch, img=img), K,
                         d1=args.mrl_d1, d2=args.mrl_d2).to(device)
        if args.max_train_per_client:
            data.clients[k].train_idx = data.clients[k].train_idx[: args.max_train_per_client]
        train_ds = data.client_dataset(k, "train", augment=cfg.augment)
        clients.append(FederatedClient(client_id=k, family=family, model=model, device=device,
                                       train_ds=train_ds, val_ds=data.client_dataset(k, "val"),
                                       n_train=len(train_ds)))
        g_params = sum(p.numel() for n, p in model.named_parameters() if n.split(".")[0] in MRLModel.GLOBAL)
        print(f"client {k}: {family:10s} params={count_params(model)/1e6:6.2f}M "
              f"(shared G {g_params/1e6:.2f}M, private backbone {count_params(model.backbone)/1e6:.2f}M) "
              f"train={clients[-1].n_train}")
    return clients


def run_fedmrl(args, data, cfg, device, out_dir: Path) -> None:
    """FedMRL (Yi et al., NeurIPS 2024), the paper's method with our training settings.

    Each client holds its private heterogeneous network F_k (representation pooled to d2), a copy of one
    shared small network G (representation pooled to d1, its own head) and a private projector
    P_k: R^{d1+d2} -> R^{d2}. Per batch: r_new = P_k([G(x), F_k(x)]); the global head reads the first d1
    entries of r_new, the private head all d2 entries; loss = CE(private) + CE(global), weights 1 and 1,
    no detach, one optimizer over all parts (our AdamW settings; the paper uses one SGD rate for all parts).
    Only G travels: the server averages it weighted by the clients' numbers of training images (the paper's
    Algorithm 1; HtFLlib averages uniformly) and sends it back. Inference ("mix-large"): the private head on
    P_k([G(x), F_k(x)]) with the server's aggregated G; the global head is dropped. For exactness the
    validation used for snapshot selection is computed after the aggregated G is loaded, not on the client's
    locally updated copy (train_round's own val_loss is therefore not used). The global head's own metrics are
    written to results/global_head_eval.json for the proxy comparison (C7). Baselines run without the restricted
    softmax. No public data is used."""
    K = data.num_classes
    clients = build_mrl_clients(args, data, cfg, device)
    # one initialization of G for everyone (the server's), as in the paper
    server_state = clients[0].model.global_state()
    for c in clients:
        c.model.load_global_state(server_state)
    weights = [float(c.n_train) for c in clients]
    total = sum(weights)

    def mrl_loss(model, x, y):
        out, out_g = model.forward_both(x)
        return F.cross_entropy(out, y) + F.cross_entropy(out_g, y)

    log: List[Dict] = []
    best_score = [float("inf")] * len(clients)
    best_round = [0] * len(clients)
    for t in range(1, args.rounds + 1):
        t0 = time.time()
        rec: Dict = {"round": t, "clients": {}}
        states = []
        for client in clients:
            client.model.load_global_state(server_state)
            stats = train_round(client, cfg, t, loss_fn=mrl_loss)
            rec["clients"][client.client_id] = {"family": client.family,
                                                **{k2: float(v) for k2, v in stats.items()}}
            states.append(client.model.global_state())
        # server: sample-weighted average of G (paper, Algorithm 1)
        server_state = {k2: sum(s[k2].float() * w for s, w in zip(states, weights)).div_(total).to(states[0][k2].dtype)
                        for k2 in server_state}
        # validation and snapshot selection with the aggregated G, as the paper evaluates
        for client in clients:
            client.model.load_global_state(server_state)
            vs = _val_stats(client, cfg)
            rec["clients"][client.client_id].update({"val_acc_agg": vs["val_acc"], "val_loss_agg": vs["val_loss"]})
            score, improved = selection_update(args.select_by, vs, best_score[client.client_id])
            if improved:
                best_score[client.client_id] = score
                best_round[client.client_id] = t
                save_snapshot(out_dir, "fed_best", client)
        rec["seconds"] = round(time.time() - t0, 1)
        log.append(rec)
        (out_dir / "training_log.json").write_text(json.dumps(log, indent=2))
        accs = " ".join(f"{c.client_id}:{rec['clients'][c.client_id]['val_acc_agg']:.3f}" for c in clients)
        print(f"round {t:3d}/{args.rounds}  val_acc[{accs}]  ({rec['seconds']}s)", flush=True)

    for client in clients:
        client.model.load_global_state(server_state)
        save_snapshot(out_dir, "fed_final", client)
    g_params = sum(p.numel() for n, p in clients[0].model.named_parameters() if n.split(".")[0] in MRLModel.GLOBAL)
    final_evaluation(clients, data, cfg, out_dir, best_round,
                     {"method": "fedmrl", "alpha": args.alpha, "mrl_global": args.mrl_global,
                      "mrl_d1": args.mrl_d1, "mrl_d2": args.mrl_d2, "shared_params": g_params,
                      "aggregation": "sample-weighted"})
    gdir = out_dir / "results"
    gdir.mkdir(parents=True, exist_ok=True)
    glob_ds = data.global_test_dataset()
    (gdir / "global_head_eval.json").write_text(json.dumps(
        {c.client_id: _global_head_eval(c, glob_ds, cfg, K) for c in clients}))


# ── FedMD-style logit consensus distillation ─────────────────────────────────

@torch.no_grad()
def public_logits(client, public_ds, cfg) -> torch.Tensor:
    loader = DataLoader(public_ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=cfg.num_workers)
    client.model.eval()
    outs = [client.model(x.to(client.device)).cpu() for x, _ in loader]
    client.model.train()
    return torch.cat(outs)


def distill_to_consensus(client, public_ds, consensus, cfg, args) -> float:
    """KD epochs toward averaged public logits (sequential order alignment)."""
    loader = DataLoader(public_ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=cfg.num_workers)
    opt = torch.optim.AdamW(client.model.parameters(), lr=args.kd_lr,
                            weight_decay=cfg.weight_decay)
    T = args.kd_temp
    losses = []
    client.model.train()
    for _ in range(args.distill_epochs):
        offset = 0
        for x, _ in loader:
            x = x.to(client.device)
            target = consensus[offset:offset + len(x)].to(client.device)
            offset += len(x)
            opt.zero_grad()
            loss = F.kl_div(
                F.log_softmax(client.model(x) / T, dim=1),
                F.softmax(target / T, dim=1),
                reduction="batchmean") * (T * T)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(client.model.parameters(), cfg.grad_clip)
            opt.step()
            losses.append(loss.item())
    return float(np.mean(losses)) if losses else float("nan")


def run_fedmd(args, data, cfg, device, out_dir: Path) -> None:
    clients = build_clients(args, data, cfg, device, wrap_proto=False)
    public_ds = data.public_dataset()
    print(f"public split: {len(public_ds)} samples")

    log_priors: Dict[int, torch.Tensor] = {}
    if args.balanced_loss:
        for c in clients:
            yk = data.train_labels[data.clients[c.client_id].train_idx]
            log_priors[c.client_id] = local_log_prior(yk, data.num_classes, device)

    consensus: Optional[torch.Tensor] = None
    log: List[Dict] = []
    best_score = [float("inf")] * len(clients)
    best_round = [0] * len(clients)
    for t in range(1, args.rounds + 1):
        t0 = time.time()
        rec: Dict = {"round": t, "clients": {}}
        all_logits: List[torch.Tensor] = []
        for client in clients:
            kd_loss = float("nan")
            if consensus is not None:
                kd_loss = distill_to_consensus(client, public_ds, consensus, cfg, args)
            lp = log_priors.get(client.client_id)
            fedmd_loss = None
            if lp is not None:
                def fedmd_loss(model, x, y, lp=lp):
                    return balanced_ce(model(x), y, lp)
            stats = train_round(client, cfg, t, loss_fn=fedmd_loss)
            all_logits.append(public_logits(client, public_ds, cfg))
            rec["clients"][client.client_id] = {
                "family": client.family, "kd_loss": kd_loss,
                **{k: float(v) for k, v in stats.items()},
            }
            score, improved = selection_update(args.select_by, stats,
                                               best_score[client.client_id])
            if improved:
                best_score[client.client_id] = score
                best_round[client.client_id] = t
                save_snapshot(out_dir, "fed_best", client)

        consensus = torch.stack(all_logits).mean(0)
        rec["seconds"] = round(time.time() - t0, 1)
        log.append(rec)
        (out_dir / "training_log.json").write_text(json.dumps(log, indent=2))
        accs = " ".join(f"{c.client_id}:{rec['clients'][c.client_id]['val_acc']:.3f}"
                        for c in clients)
        print(f"round {t:3d}/{args.rounds}  val_acc[{accs}]  ({rec['seconds']}s)",
              flush=True)

    for client in clients:
        save_snapshot(out_dir, "fed_final", client)
    final_evaluation(clients, data, cfg, out_dir, best_round,
                     {"method": "fedmd", "alpha": args.alpha,
                      "public_size": args.public_size, "kd_temp": args.kd_temp})


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.zoo:
        from unifiedfl.models.zoo import ZOOS
        args.clients = ZOOS.get(args.zoo, args.zoo)
    families = [f.strip() for f in args.clients.split(",") if f.strip()]
    fracs = [float(f) for f in args.fracs.split(",")]
    assert args.splits or len(fracs) == len(families)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    # public_size is carved for EVERY method at the same seed, so client
    # shards are identical across methods (fair comparison).
    if args.splits:
        from unifiedfl.data.medmnist_kfold import load_federated_kfold
        data = load_federated_kfold(args.npz, args.splits, args.fold, args.split_kind, args.max_train_per_client)
        assert len(data.clients) == len(families)
    elif args.dataset == "ham10000":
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
        lr_backbone=args.lr_backbone, weight_decay=args.weight_decay,
        grad_clip=args.grad_clip, warmup_ratio=args.warmup_ratio,
        num_workers=args.num_workers, augment=not args.no_augment,
        batches_per_round=args.batches_per_round,
    )
    runner = {"centralized": run_centralized, "fedproto": run_fedproto,
              "fedmd": run_fedmd, "fedgh": run_fedgh,
              "fedtgp": run_fedtgp, "fedmrl": run_fedmrl}[args.method]
    if args.own_class_eval:
        assert args.method in ("fedproto", "fedtgp", "fedgh", "centralized", "fedmrl"), "own-class evaluation: add this method's model here"
        if args.method == "fedmrl":   # private network, shared G and projector in one MRLModel; the snapshot holds the aggregated G
            clients = build_mrl_clients(args, data, cfg, device)
        else:
            clients = build_clients(args, data, cfg, device, wrap_proto=args.method != "centralized")
        own_class_eval(clients, data, cfg, Path(args.own_class_eval), out_dir)
        print(f"done -> {out_dir}")
        return
    runner(args, data, cfg, device, out_dir)
    print(f"done -> {out_dir}")


if __name__ == "__main__":
    main()
