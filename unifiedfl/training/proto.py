"""FedProto machinery (Tan et al., AAAI 2022 — paper-faithful), shared by the
fedproto baseline and the unifiedproto ablation (unified + class-prototype
channel, matching fedproto's information budget on top of the shared GAT).
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class ProtoModel(nn.Module):
    """Heterogeneous backbone -> shared-dim projection -> classifier.

    Prototypes live in the proto_dim projection space, common to all clients
    despite different backbone feature widths (the one documented adaptation
    of FedProto required by our setting)."""

    def __init__(self, backbone: nn.Module, proto_dim: int, num_classes: int) -> None:
        super().__init__()
        backbone.head = nn.Identity()          # original head unused
        self.backbone = backbone
        self.proj = nn.Linear(backbone.feat_dim, proto_dim)
        self.head = nn.Linear(proto_dim, num_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone.forward_features(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def proto_regularizer(
    feats: torch.Tensor,
    y: torch.Tensor,
    global_proto: torch.Tensor,
    proto_mask: torch.Tensor,
) -> torch.Tensor:
    """FedProto Eq. 8 regularizer, PER SAMPLE (paper-faithful, Tan et al. AAAI
    2022; matches the released implementation): mean squared distance between
    each embedding and its own class's global prototype. Only samples whose
    class has a global prototype contribute; returns 0 (with grad) when none do.

    NOTE: previously this matched only the batch CLASS-MEAN to the prototype — a
    strictly weaker constraint, since embeddings could spread arbitrarily so long
    as the per-class centroid landed. The per-sample form additionally penalises
    within-class dispersion, which is what FedProto actually optimises. Shared by
    the fedproto baseline and the unifiedproto conditioner, so both change
    together and the comparison stays like-for-like."""
    keep = proto_mask[y]
    if not bool(keep.any()):
        return feats.sum() * 0.0
    return nn.functional.mse_loss(feats[keep], global_proto[y[keep]])


def compute_local_prototypes(
    client, data, cfg, proto_dim: int, num_classes: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Class-sum embeddings + counts over the client's local training data
    (clean eval-mode pass, no augmentation — the paper's definition).

    For conditioned clients (unifiedproto) the pass runs under the SAME
    FiLM-conditioned forward the client trains and evaluates with, so the
    prototype space matches the training feature space."""
    from unifiedfl.models.graph_constructor import refresh_graph_features

    ds = data.client_dataset(client.client_id, "train", augment=False)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=cfg.num_workers)
    sums = torch.zeros(num_classes, proto_dim)
    counts = torch.zeros(num_classes)

    hooked_here = False
    conditioned = getattr(client, "conditioned", False)
    if conditioned and not client.film._hook_handles:
        refresh_graph_features(client.graph)
        with torch.no_grad():
            node_emb, graph_emb = client.gnn(client.graph.data)
        client.film.register_hooks(
            client.model, node_emb, client.graph.layer_to_node_idx, graph_emb)
        hooked_here = True

    client.model.eval()
    try:
        with torch.no_grad():
            for x, y in loader:
                feats = client.model.features(x.to(client.device)).cpu()
                for c in y.unique():
                    mask = y == c
                    sums[c] += feats[mask].sum(0)
                    counts[c] += int(mask.sum())
    finally:
        if hooked_here:
            client.film.remove_hooks()
        client.model.train()
    return sums, counts


def aggregate_prototypes(
    sums: torch.Tensor, counts: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Eq. 7: per-class sample-count-weighted global prototypes.
    Returns (global_proto [C, d], proto_mask [C] bool)."""
    proto_mask = counts > 0
    global_proto = torch.where(
        proto_mask.unsqueeze(1), sums / counts.clamp(min=1).unsqueeze(1),
        torch.zeros_like(sums))
    return global_proto, proto_mask


class MRLModel(nn.Module):
    """FedMRL (Yi et al., NeurIPS 2024), as in the paper and in HtFLlib's clientmrl.py.

    A private heterogeneous extractor F_k with a d2-dimensional representation, a trained copy of one shared
    small homogeneous network G with a d1-dimensional representation and its own head, and a private linear
    projector P_k: R^{d1+d2} -> R^{d2}. Representations are brought to d1 and d2 by parameter-free adaptive
    average pooling of the flattened features (HtFLlib's rule; a linear map would add tens of millions of
    parameters on the wide convolutional nets). The projected vector feeds the global head on its first d1
    entries and the private head on all d2 entries (Matryoshka headers). `forward` returns the private logits
    (the paper's mix-large inference, used by evaluate_probs); `forward_both` returns both heads for the loss.
    Only the modules named in `GLOBAL` travel to the server."""

    GLOBAL = ("gbase", "ghead")

    def __init__(self, backbone: nn.Module, global_backbone: nn.Module, num_classes: int,
                 d1: int = 128, d2: int = 512) -> None:
        super().__init__()
        backbone.head = nn.Identity()
        global_backbone.head = nn.Identity()
        self.backbone = backbone
        self.gbase = global_backbone
        self.pool2 = nn.AdaptiveAvgPool1d(d2)
        self.pool1 = nn.AdaptiveAvgPool1d(d1)
        self.proj = nn.Linear(d1 + d2, d2)
        self.head = nn.Linear(d2, num_classes)
        self.ghead = nn.Linear(d1, num_classes)
        self.d1, self.d2 = d1, d2

    def _rep(self, x: torch.Tensor) -> torch.Tensor:
        rg = self.pool1(self.gbase.forward_features(x).flatten(1))     # (B, d1)
        r = self.pool2(self.backbone.forward_features(x).flatten(1))   # (B, d2)
        return self.proj(torch.cat([rg, r], dim=1))                     # global part first, (B, d2)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self._rep(x)

    def forward_both(self, x: torch.Tensor):
        rn = self._rep(x)
        return self.head(rn), self.ghead(rn[:, : self.d1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self._rep(x))

    def global_state(self) -> dict:
        return {k: v.detach().clone() for k, v in self.state_dict().items() if k.split(".")[0] in self.GLOBAL}

    def load_global_state(self, state: dict) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        assert not unexpected, unexpected
