"""Local training for one federation round (vision classification).

Per-batch flow (faithful port of EquitableEdu's LocalTrainer):
  1. refresh graph features once at round start (weight stats, dims 6-8;
     optionally every `refresh_every` batches — from-scratch backbones drift
     faster than frozen-LoRA ones, so this is configurable);
  2. per batch: run the GNN in FP32 -> fresh node embeddings WITH grad,
     update the FiLM hook references, forward the backbone (hooks fire),
     backward through FiLM -> GNN so d(loss)/d(phi) is nonzero;
  3. hooks are always removed in `finally`.

Everything runs in FP32 — the models are small and the NLP FP16 concerns
don't apply.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from unifiedfl.models.film_adapter import FiLMAdapter
from unifiedfl.models.gnn import ArchitectureGNN
from unifiedfl.models.graph_constructor import GraphData, refresh_graph_features
from unifiedfl.models.dynamic_graph import dynamic_embeddings
from unifiedfl.models.model_graph import restrict


@dataclass
class TrainConfig:
    local_epochs: int = 1
    batch_size: int = 128
    lr_backbone: float = 1e-3
    lr_gnn: float = 1e-3
    lr_film: float = 1e-3
    lr_alpha: float = 0.0           # 0 = use lr_film (E1 default)
    weight_decay: float = 0.01
    wd_cond: float = 0.01           # weight decay on GAT/FiLM/alpha groups;
                                    # 0.01 = E1 protocol; 0 stops decay from
                                    # fighting the alpha gate and cleans the
                                    # zeta estimator
    grad_clip: float = 1.0
    warmup_ratio: float = 0.1
    refresh_every: int = 0          # 0 = round-start only
    num_workers: int = 2
    augment: bool = True
    func_feats: bool = False        # collect activation/grad stats -> dims 16..18
    batches_per_round: int = 0      # >0: fixed local step budget per round
                                    # (cycling loader; equalizes client compute
                                    # and shrinks tau for drift control)
    phi_sgd: bool = False           # SGD+momentum on the GAT instead of AdamW
                                    # (restores the warm-start corollary's
                                    # gradient-gated update magnitudes)


@dataclass
class FederatedClient:
    """One institution: private backbone (+FiLM) + its copy of the shared GNN."""

    client_id: int
    family: str
    model: nn.Module
    device: torch.device
    train_ds: torch.utils.data.Dataset
    val_ds: torch.utils.data.Dataset
    n_train: int
    # None for the plain-local baseline (no conditioning at all):
    gnn: Optional[ArchitectureGNN] = None
    film: Optional[FiLMAdapter] = None
    graph: Optional[GraphData] = None
    func_stats: Optional[object] = None      # FunctionalStats (persists rounds)
    history: List[Dict] = field(default_factory=list)

    @property
    def conditioned(self) -> bool:
        return self.gnn is not None and self.film is not None and self.graph is not None


def _cosine_warmup(optimizer, warmup_steps: int, total_steps: int) -> LambdaLR:
    def fn(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    return LambdaLR(optimizer, fn)


def train_round(
    client: FederatedClient,
    cfg: TrainConfig,
    round_idx: int,
    loss_fn=None,   # optional (model, x, y) -> loss; default plain CE.
                    # Used by baselines (e.g. FedProto's CE + prototype term).
) -> Dict[str, float]:
    device = client.device
    pin = device.type == "cuda"
    train_loader = DataLoader(
        client.train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=pin, drop_last=False,
    )

    groups = [{"params": [p for p in client.model.parameters() if p.requires_grad],
               "lr": cfg.lr_backbone, "weight_decay": cfg.weight_decay}]
    phi_groups = []
    if client.conditioned:
        gates = ("alpha", "fuse_w", "fuse_p")     # fuse_w: v2 gate of the GNN's prediction; fuse_p: v2pg gate of the proxy's
        film_rest = [p for n, p in client.film.named_parameters() if n not in gates]
        phi_params = [p for p in client.gnn.parameters() if p.requires_grad]
        phi_group = {"params": phi_params, "lr": cfg.lr_gnn,
                     "weight_decay": cfg.wd_cond}
        if not phi_params:              # frozen-GNN ablation: phi is never trained
            pass
        elif cfg.phi_sgd:
            phi_groups.append(phi_group)
        else:
            groups.append(phi_group)
        groups.append({"params": film_rest, "lr": cfg.lr_film,
                       "weight_decay": cfg.wd_cond})
        groups.append({"params": [p for n, p in client.film.named_parameters() if n in gates],
                       "lr": cfg.lr_alpha or cfg.lr_film,
                       "weight_decay": cfg.wd_cond})
    bridge = getattr(client, "bridge", None)
    if bridge is not None:
        groups.append({"params": list(bridge.net.parameters()), "lr": cfg.lr_backbone,
                       "weight_decay": cfg.weight_decay})
        bridge.net.train()
    optimizers = [torch.optim.AdamW(groups)]
    if phi_groups:
        optimizers.append(torch.optim.SGD(phi_groups, momentum=0.9))

    if cfg.batches_per_round > 0:
        total_steps = cfg.batches_per_round
    else:
        total_steps = max(1, len(train_loader) * cfg.local_epochs)
    schedulers = [
        _cosine_warmup(opt, max(1, int(cfg.warmup_ratio * total_steps)), total_steps)
        for opt in optimizers
    ]

    collect_func = (cfg.func_feats and client.conditioned
                    and client.func_stats is not None)
    dynamic = getattr(client, "probe", None) is not None
    if client.conditioned:
        refresh_graph_features(client.graph, client.func_stats)
        if dynamic:     # per-sample embeddings are computed batch by batch
            init_node = init_graph = None
        else:
            with torch.no_grad():
                init_node, init_graph = client.gnn(client.graph.data)
        client.film.register_hooks(
            client.model, init_node, client.graph.layer_to_node_idx, init_graph
        )
        if collect_func:
            from unifiedfl.models.zoo import FAMILY_TARGETS
            # after FiLM hooks -> forward stats see the conditioned state
            client.func_stats.register(client.model,
                                       FAMILY_TARGETS[client.family])

    all_params = [p for g in groups + phi_groups for p in g["params"]]
    losses: List[float] = []
    step = 0
    skipped = 0

    def batch_stream():
        if cfg.batches_per_round > 0:
            while True:
                for b in train_loader:
                    yield b
        else:
            for _ in range(cfg.local_epochs):
                for b in train_loader:
                    yield b

    try:
        client.model.train()
        for x, y in batch_stream():
            if step >= total_steps:
                break
            x, y = x.to(device), y.to(device)
            for opt in optimizers:
                opt.zero_grad()

            if client.conditioned:
                if cfg.refresh_every and step % cfg.refresh_every == 0 and step > 0:
                    refresh_graph_features(client.graph, client.func_stats)
                if dynamic:
                    node_emb, graph_emb = dynamic_embeddings(client, x, update=True)
                else:
                    node_emb, graph_emb = client.gnn(client.graph.data)
                client.film.update_embeddings(
                    node_emb, graph_emb, client.graph.layer_to_node_idx
                )
                if bridge is not None and bridge.joint:  # v2pj: with grad, so the client's loss reaches the proxy through the adapter
                    client.film._proxy_feats = bridge.joint_forward(x)

            if loss_fn is None:
                loss = F.cross_entropy(restrict(client.model(x), getattr(client, "held", None)), y)
            else:
                loss = loss_fn(client.model, x, y)
            if client.conditioned and hasattr(client.film, "aux_loss"):
                loss = loss + client.film.aux_loss(y)    # v2: evidence read-outs, GNN prediction
            if bridge is not None:
                loss = loss + bridge.loss(x, y)          # the proxy's own loss; its features reach the GNN detached (v2pj: the same pass as above)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(all_params, cfg.grad_clip)
            # a step with a non-finite loss or gradient is skipped, not taken (9 Nov 2026: vit_c on Tiny ImageNet went NaN
            # within one round and stayed NaN); a run whose steps are all finite never takes this branch
            finite = bool(torch.isfinite(loss)) and bool(torch.isfinite(gnorm))
            if finite:
                for opt in optimizers:
                    opt.step()
            else:
                skipped += 1
            for sch in schedulers:
                sch.step()
            if finite:
                losses.append(loss.item())
            step += 1
    finally:
        if client.conditioned:
            client.film.remove_hooks()
        if collect_func:
            client.func_stats.remove()

    val = evaluate_probs(client, client.val_ds, cfg)
    y_pred = val["probs"].argmax(axis=1)
    n_val = len(val["labels"])
    val_acc = float((y_pred == val["labels"]).mean()) if n_val else float("nan")
    if n_val:
        p_true = val["probs"][np.arange(n_val), val["labels"]]
        val_loss = float(-np.log(np.clip(p_true, 1e-12, None)).mean())
    else:
        val_loss = float("nan")
    return {
        "train_loss": float(np.mean(losses)) if losses else float("nan"),
        "val_acc": val_acc,
        "val_loss": val_loss,
        "alpha": client.film.get_alpha() if client.conditioned else 0.0,
        "steps": step,
        **({"skipped_steps": skipped} if skipped else {}),   # only when a step was skipped, so finite runs log exactly as before
    }


@torch.no_grad()
def evaluate_probs(
    client: FederatedClient, dataset: torch.utils.data.Dataset, cfg: TrainConfig
) -> Dict[str, np.ndarray]:
    """Softmax probabilities under the client's (conditioned) forward pass."""
    device = client.device
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=cfg.num_workers,
                        pin_memory=device.type == "cuda")
    hooked_here = False
    dynamic = client.conditioned and getattr(client, "probe", None) is not None
    gnn_was_training = client.gnn.training if client.conditioned else False
    if client.conditioned and not client.film._hook_handles:
        refresh_graph_features(client.graph, getattr(client, "func_stats", None))
        client.gnn.eval()              # no GAT dropout at evaluation
        if dynamic:
            node_emb = graph_emb = None
        else:
            node_emb, graph_emb = client.gnn(client.graph.data)
        client.film.register_hooks(
            client.model, node_emb, client.graph.layer_to_node_idx, graph_emb
        )
        hooked_here = True

    was_training = client.model.training
    client.model.eval()
    probs, labels = [], []
    try:
        for x, y in loader:
            x = x.to(device)
            if dynamic:
                client.gnn.eval()
                node_emb, graph_emb = dynamic_embeddings(client, x, update=False)
                client.film.update_embeddings(node_emb, graph_emb, client.graph.layer_to_node_idx)
            logits = client.model(x)
            probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            labels.append(y.numpy())
    finally:
        if hooked_here:
            client.film.remove_hooks()
        if client.conditioned:
            client.gnn.train(gnn_was_training)
        if was_training:
            client.model.train()
    return {
        "probs": np.concatenate(probs) if probs else np.zeros((0, 1)),
        "labels": np.concatenate(labels) if labels else np.zeros((0,), dtype=np.int64),
    }
