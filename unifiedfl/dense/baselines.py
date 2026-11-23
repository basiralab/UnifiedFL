"""Dense forms of the baselines (MULTITASK_DESIGN section 5). The papers define these methods for image classification; the method is kept, and what a "sample" is here is ours and stated in the paper.

FedProto (Tan et al., AAAI 2022): a sample of a class is one image's pixels of that class, pooled, in a shared projection space (background has a prototype too). Pixel cross-entropy plus the per-sample
mean squared distance to the global prototype (Eq. 8); local prototypes are class means over the client's training images in a clean pass; aggregation weights by sample count (Eq. 7). Inference: the
private head, and prototype inference per pixel. FedMRL (Yi et al., NeurIPS 2024): private network, a copy of one shared small network G, a private projector and two heads, all per pixel (1x1
convolutions); representations reach d1 and d2 by parameter-free channel pooling; only G and its head travel; inference with the private head.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProtoDense(nn.Module):
    def __init__(self, backbone: nn.Module, proto_dim: int, num_classes: int) -> None:
        super().__init__()
        backbone.head = nn.Identity()
        self.backbone = backbone
        self.proj = nn.Conv2d(backbone.feat_dim, proto_dim, 1)
        self.head = nn.Conv2d(proto_dim, num_classes + 1, 1)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone.forward_features(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def pooled_class_features(feats: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(B, d, H, W) and (B, H, W) -> one row per (image, class in that image): pooled features (S, d) and classes (S,)."""
    rows, classes = [], []
    for f, m in zip(feats, y):
        for c in m.unique():
            rows.append(f[:, m == c].mean(1))
            classes.append(c)
    return torch.stack(rows), torch.stack(classes)


def proto_pixel_logits(feats: torch.Tensor, protos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Negative squared distance of every pixel to every prototype; classes without a prototype at -1e9."""
    d2 = feats.pow(2).sum(1, keepdim=True) - 2 * torch.einsum("bdhw,cd->bchw", feats, protos) + protos.pow(2).sum(1).view(1, -1, 1, 1)
    return (-d2).masked_fill(~mask.view(1, -1, 1, 1), -1e9)


class MRLDense(nn.Module):
    GLOBAL = ("gbase", "ghead")

    def __init__(self, backbone: nn.Module, global_backbone: nn.Module, num_classes: int, d1: int = 32, d2: int = 64) -> None:
        super().__init__()
        backbone.head = nn.Identity()
        global_backbone.head = nn.Identity()
        self.backbone, self.gbase = backbone, global_backbone
        self.d1, self.d2 = d1, d2
        self.proj = nn.Conv2d(d1 + d2, d2, 1)
        self.head = nn.Conv2d(d2, num_classes + 1, 1)
        self.ghead = nn.Conv2d(d1, num_classes + 1, 1)

    @staticmethod
    def _pool(h: torch.Tensor, d: int) -> torch.Tensor:
        return F.adaptive_avg_pool3d(h.unsqueeze(1), (d, h.shape[-2], h.shape[-1])).squeeze(1)

    def _rep(self, x: torch.Tensor) -> torch.Tensor:
        rg = self._pool(self.gbase.forward_features(x), self.d1)
        r = self._pool(self.backbone.forward_features(x), self.d2)
        return self.proj(torch.cat([rg, r], dim=1))

    def forward_both(self, x: torch.Tensor):
        rn = self._rep(x)
        return self.head(rn), self.ghead(rn[:, : self.d1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self._rep(x))

    def global_state(self) -> dict:
        return {k: v.detach().clone() for k, v in self.state_dict().items() if k.split(".")[0] in self.GLOBAL}

    def load_global_state(self, state: dict) -> None:
        _, unexpected = self.load_state_dict(state, strict=False)
        assert not unexpected, unexpected
