"""Dense zoo (2 Nov 2026): the private segmentation networks, per MULTITASK_DESIGN section 9.6: U-Net at two depths and two widths, the CNN encoders of the classification zoo with a light
decoder, and a dilated CNN. No MLP. Every network has hooked blocks (graph nodes), forward_features -> (B, feat_dim, H, W) at input size, and head = Conv2d(feat_dim, K + 1, 1), so
models/model_graph.py reads them unchanged. Block names d<k> and e<k> give the U-Net skip edges. The proxy and FedMRL's shared network are fcn_a.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from unifiedfl.models.zoo import CNN_SPEC, FAMILY_TARGETS, PlainConvBlock, UNetBlock


class DilatedBlock(nn.Module):
    """conv3x3 with dilation -> ReLU; size unchanged."""

    def __init__(self, in_ch: int, out_ch: int, dilation: int) -> None:
        super().__init__()
        self.in_dim, self.out_dim = in_ch, out_ch
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=dilation, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.conv(x))


FCN_DECODER = {"fcn_a": [128, 64], "fcn_b": [128, 96, 64], "fcn_c": [192, 128, 64]}     # one 2x upsampling per entry: total encoder stride 4, 8, 8
DILATED = {   # (out_channels, stride, dilation) per block; total stride 4; then bilinear up to input size and one conv to the last width
    "dil_a": ([(32, 1, 1), (64, 2, 1), (64, 2, 1), (128, 1, 2), (128, 1, 4)], 32),
    "dil_b": ([(48, 1, 1), (96, 2, 1), (96, 2, 1), (192, 1, 2), (192, 1, 4), (192, 1, 8)], 48),
    "dil_c": ([(64, 1, 1), (128, 2, 1), (128, 2, 1), (256, 1, 2), (256, 1, 2), (256, 1, 4), (256, 1, 4), (256, 1, 8)], 64),
}
UNET = {"unet3_16": (3, 16), "unet3_32": (3, 32), "unet4_16": (4, 16), "unet4_32": (4, 32)}    # (depth, base width)
DENSE_ZOOS = {"seg1": "fcn_a,fcn_b,fcn_c,unet3_16,unet3_32,unet4_16,unet4_32,dil_a,dil_b,dil_c"}


class FCNDense(nn.Module):
    """A classification-zoo CNN encoder with a light decoder of bilinear 2x upsampling and one conv per step."""

    def __init__(self, num_classes: int, spec: List[Tuple[int, int]], decoder: List[int], in_ch: int = 3) -> None:
        super().__init__()
        blocks, c = [], in_ch
        for co, st in spec:
            blocks.append(PlainConvBlock(c, co, st))
            c = co
        self.blocks = nn.Sequential(*blocks)
        dec = []
        for co in decoder:
            dec.append(PlainConvBlock(c, co, 1))
            c = co
        self.dec = nn.ModuleList(dec)
        self.feat_dim = c
        self.head = nn.Conv2d(c, num_classes + 1, 1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(x)
        for i, d in enumerate(self.dec):
            scale = x.shape[-1] / (h.shape[-1] * 2 ** (len(self.dec) - i - 1))
            h = d(F.interpolate(h, scale_factor=scale, mode="bilinear", align_corners=False))
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class UNetDense(nn.Module):
    """U-Net of a given depth and base width (blocks as in zoo.UNetCls), with a per-pixel head."""

    def __init__(self, num_classes: int, depth: int, base: int, in_ch: int = 3) -> None:
        super().__init__()
        self.depth = depth
        c = in_ch
        for k in range(depth):
            self.add_module(f"d{k}", UNetBlock(c, base * 2 ** k))
            c = base * 2 ** k
        self.mid = UNetBlock(c, base * 2 ** depth)
        for k in reversed(range(depth)):
            self.add_module(f"u{k}", nn.ConvTranspose2d(base * 2 ** (k + 1), base * 2 ** k, 2, 2))
            self.add_module(f"e{k}", UNetBlock(base * 2 ** (k + 1), base * 2 ** k))
        self.feat_dim = base
        self.head = nn.Conv2d(base, num_classes + 1, 1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        skips, h = [], x
        for k in range(self.depth):
            h = getattr(self, f"d{k}")(h)
            skips.append(h)
            h = F.max_pool2d(h, 2)
        h = self.mid(h)
        for k in reversed(range(self.depth)):
            h = getattr(self, f"e{k}")(torch.cat([skips[k], getattr(self, f"u{k}")(h)], 1))
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class DilatedDense(nn.Module):
    """A dilated CNN of total stride 4, bilinear upsampling to input size, one conv."""

    def __init__(self, num_classes: int, spec: List[Tuple[int, int, int]], last: int, in_ch: int = 3) -> None:
        super().__init__()
        blocks, c = [], in_ch
        for co, st, di in spec:
            blocks.append(PlainConvBlock(c, co, st) if st > 1 or di == 1 else DilatedBlock(c, co, di))
            c = co
        self.blocks = nn.Sequential(*blocks)
        self.last = PlainConvBlock(c, last, 1)
        self.feat_dim = last
        self.head = nn.Conv2d(last, num_classes + 1, 1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.last(F.interpolate(self.blocks(x), size=x.shape[-2:], mode="bilinear", align_corners=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


FAMILY_TARGETS.update({**{k: (PlainConvBlock,) for k in FCN_DECODER}, **{k: (UNetBlock,) for k in UNET}, **{k: (PlainConvBlock, DilatedBlock) for k in DILATED}})


def build_dense(family: str, num_classes: int, in_ch: int = 3) -> nn.Module:
    if family in FCN_DECODER:
        return FCNDense(num_classes, CNN_SPEC[family.replace("fcn", "cnn")], FCN_DECODER[family], in_ch)
    if family in UNET:
        return UNetDense(num_classes, *UNET[family], in_ch)
    if family in DILATED:
        return DilatedDense(num_classes, *DILATED[family], in_ch)
    raise ValueError(f"Unknown dense family '{family}'")
