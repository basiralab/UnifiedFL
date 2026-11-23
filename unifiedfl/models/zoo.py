"""Heterogeneous from-scratch vision model zoo for the unified federation.

Five architecture families sized for 28x28 medical images (MedMNIST):

    family      class        ~params   FiLM-hooked block
    ---------   ----------   -------   -----------------
    simplecnn   SimpleCNN     ~0.6M    ConvBlock  (x3)
    vgg9        VGG9          ~5M      ConvBlock  (x8)
    resnet18    ResNet18      ~11M     BasicBlock (x8)
    vit_tiny    ViTTiny       ~5.4M    ViTBlock   (x12)
    mixer_s     MixerS        ~2M      MixerBlock (x6)

Every FiLM-hooked block exposes `in_dim` / `out_dim` (channel or embedding
width) so the FiLM adapter can slice its (gamma, beta) vectors per block,
and so the graph constructor can featurize block nodes.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn


# ── FiLM-hooked block types ───────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """conv3x3 -> BN -> ReLU (-> maxpool). Hidden state: (B, C, H, W)."""

    def __init__(self, in_ch: int, out_ch: int, pool: bool = False) -> None:
        super().__init__()
        self.in_dim, self.out_dim = in_ch, out_ch
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2) if pool else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn(self.conv(x)))
        if self.pool is not None:
            x = self.pool(x)
        return x


class BasicBlock(nn.Module):
    """ResNet-v1 basic residual block. Hidden state: (B, C, H, W)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.in_dim, self.out_dim = in_ch, out_ch
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.down: nn.Module | None = None
        if stride != 1 or in_ch != out_ch:
            self.down = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.down is None else self.down(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class ViTBlock(nn.Module):
    """Pre-LN transformer encoder block. Hidden state: (B, N, D)."""

    def __init__(self, dim: int, heads: int, mlp_ratio: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.in_dim = self.out_dim = dim
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.mlp(self.ln2(x))
        return x


class MixerBlock(nn.Module):
    """MLP-Mixer block (token mix + channel mix). Hidden state: (B, N, D)."""

    def __init__(self, dim: int, n_tokens: int, token_hidden: int, chan_hidden: int) -> None:
        super().__init__()
        self.in_dim = self.out_dim = dim
        self.ln1 = nn.LayerNorm(dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(n_tokens, token_hidden), nn.GELU(), nn.Linear(token_hidden, n_tokens)
        )
        self.ln2 = nn.LayerNorm(dim)
        self.chan_mlp = nn.Sequential(
            nn.Linear(dim, chan_hidden), nn.GELU(), nn.Linear(chan_hidden, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.token_mlp(self.ln1(x).transpose(1, 2)).transpose(1, 2)
        x = x + self.chan_mlp(self.ln2(x))
        return x


# ── Models ────────────────────────────────────────────────────────────────────

class MLPBlock(nn.Module):
    """Pre-LN residual MLP block on a flat vector. Hidden state: (B, D).

    FiLM-hookable (the adapter broadcasts (gamma,beta) feature-wise for 2-D
    hidden states). A pure token-free, convolution-free, attention-free encoder
    family — the fourth architectural class alongside conv / attention / mixer."""

    def __init__(self, dim: int, hidden_ratio: int = 4) -> None:
        super().__init__()
        self.in_dim = self.out_dim = dim
        self.ln = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * hidden_ratio), nn.GELU(),
            nn.Linear(dim * hidden_ratio, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.ln(x))


class MLP(nn.Module):
    """Plain fully-connected encoder: flatten -> linear stem -> residual MLP
    blocks -> head. No spatial/token structure at all (input is vectorised),
    the maximally-distinct backbone from the conv/attention families."""

    def __init__(self, num_classes: int, in_ch: int = 3, img: int = 28,
                 dim: int = 256, depth: int = 4) -> None:
        super().__init__()
        self.stem = nn.Linear(in_ch * img * img, dim)
        self.blocks = nn.Sequential(*[MLPBlock(dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self.feat_dim = dim

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x.flatten(1))                     # (B, dim)
        return self.norm(self.blocks(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class SimpleCNN(nn.Module):
    feat_dim = 256

    def __init__(self, num_classes: int, in_ch: int = 3) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            ConvBlock(in_ch, 64, pool=True),    # 28 -> 14
            ConvBlock(64, 128, pool=True),      # 14 -> 7
            ConvBlock(128, 256, pool=False),
        )
        self.head = nn.Linear(256, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x).mean(dim=(2, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class VGG9(nn.Module):
    def __init__(self, num_classes: int, in_ch: int = 3) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            ConvBlock(in_ch, 64), ConvBlock(64, 64, pool=True),       # 28 -> 14
            ConvBlock(64, 128), ConvBlock(128, 128, pool=True),       # 14 -> 7
            ConvBlock(128, 256), ConvBlock(256, 256),
            ConvBlock(256, 512), ConvBlock(512, 512, pool=True),      # 7 -> 3
        )
        self.head = nn.Sequential(nn.Linear(512, 256), nn.ReLU(inplace=True),
                                  nn.Linear(256, num_classes))

    feat_dim = 512

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x).mean(dim=(2, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class ResNet18(nn.Module):
    """ResNet-18 with a 3x3 stem and no initial maxpool (28x28 input)."""

    def __init__(self, num_classes: int, in_ch: int = 3) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            BasicBlock(64, 64), BasicBlock(64, 64),
            BasicBlock(64, 128, stride=2), BasicBlock(128, 128),     # 28 -> 14
            BasicBlock(128, 256, stride=2), BasicBlock(256, 256),    # 14 -> 7
            BasicBlock(256, 512, stride=2), BasicBlock(512, 512),    # 7 -> 4
        )
        self.head = nn.Linear(512, num_classes)

    feat_dim = 512

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.stem(x)).mean(dim=(2, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class ViTTiny(nn.Module):
    """ViT-Ti: patch 4 (49 tokens), dim 192, depth 12, heads 3, cls token."""

    def __init__(self, num_classes: int, in_ch: int = 3, img: int = 28,
                 patch: int = 4, dim: int = 192, depth: int = 12, heads: int = 3) -> None:
        super().__init__()
        n_patches = (img // patch) ** 2
        self.patch_embed = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.blocks = nn.Sequential(*[ViTBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self.feat_dim = dim

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).flatten(2).transpose(1, 2)          # (B, N, D)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        x = self.norm(self.blocks(x))
        return x[:, 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class MixerS(nn.Module):
    """MLP-Mixer: patch 4 (49 tokens), dim 192, depth 6."""

    def __init__(self, num_classes: int, in_ch: int = 3, img: int = 28,
                 patch: int = 4, dim: int = 192, depth: int = 6) -> None:
        super().__init__()
        n_tokens = (img // patch) ** 2
        self.patch_embed = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
        self.blocks = nn.Sequential(*[
            MixerBlock(dim, n_tokens, token_hidden=96, chan_hidden=dim * 4)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self.feat_dim = dim

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).flatten(2).transpose(1, 2)          # (B, N, D)
        return self.norm(self.blocks(x)).mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


# ── NMI zoo (Extended Data Table 2 of the NMI draft) ─────────────────────────
# Zoo 1: MLP_a..MLP_f, CNN_a..CNN_c, U-Net.  Zoo 2: MLP_f, CNN_b, DeiT-Tiny.
# Zoo 3: CNN_a..CNN_c, U-Net, MLP_a, MLP_d, MLP_f, ViT_a..ViT_c.
# No normalization layers and no dropout in these backbones (the ViTs keep their
# pre-LN LayerNorms). Every hidden layer sits in a FiLM-hooked block, so every
# block is a node of the client's graph and receives its OWN node embedding (no
# pooled fallback).

class DenseBlock(nn.Module):
    """Linear -> ReLU. Hidden state: (B, D)."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.in_dim, self.out_dim = in_dim, out_dim
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.fc(x))


class PlainConvBlock(nn.Module):
    """conv3x3 (with bias) -> ReLU, optional stride 2. Hidden state: (B, C, H, W)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.in_dim, self.out_dim = in_ch, out_ch
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.conv(x))


class UNetBlock(nn.Module):
    """U-Net double convolution: (conv3x3 -> ReLU) x 2. Hidden state: (B, C, H, W)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.in_dim, self.out_dim = in_ch, out_ch
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.conv2(torch.relu(self.conv1(x))))


class PatchEmbed(nn.Module):
    """ViT stem: non-overlapping patch x patch convolution -> tokens, plus a learned position
    embedding. Hidden state: (B, N, D)."""

    def __init__(self, in_ch: int, dim: int, patch: int, n_tokens: int) -> None:
        super().__init__()
        self.in_dim, self.out_dim = in_ch, dim
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2) + self.pos


class ViTAttnBlock(nn.Module):
    """Attention half of a pre-LN transformer block, residual included: x + MHA(LN(x)).
    Hidden state: (B, N, D)."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.in_dim = self.out_dim = dim
        self.ln = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        return x + self.attn(h, h, h, need_weights=False)[0]


class ViTMLPBlock(nn.Module):
    """MLP half of a pre-LN transformer block, residual included: x + MLP(LN(x)).
    Hidden state: (B, N, D)."""

    def __init__(self, dim: int, mlp_ratio: int = 2) -> None:
        super().__init__()
        self.in_dim = self.out_dim = dim
        self.ln = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.ln(x))


MLP_HIDDEN = {
    "mlp_a": [68],                                            # 2 layers,  ~0.054M (28x28x1, 2 classes)
    "mlp_b": [160, 64],                                       # 3 layers,  ~0.14M
    "mlp_c": [320, 128, 64],                                  # 4 layers,  ~0.30M
    "mlp_d": [512, 448, 256, 128, 64],                        # 6 layers,  ~0.79M
    "mlp_e": [1024, 768, 512, 256, 128, 64, 32],              # 8 layers,  ~2.2M
    "mlp_f": [1408, 1152, 1024, 512, 256, 128, 64, 32, 16],   # 10 layers, ~4.6M
}

CNN_SPEC = {   # (out_channels, stride) per conv block; one linear head (the "+1")
    "cnn_a": [(64, 1), (128, 2), (128, 1), (256, 2)],
    "cnn_b": [(64, 1), (64, 1), (128, 2), (128, 1), (192, 2), (192, 1), (256, 2), (256, 1)],
    "cnn_c": [(64, 1), (64, 1), (128, 2), (128, 1), (128, 1), (192, 2), (192, 1), (192, 1),
              (256, 2), (256, 1), (256, 1), (256, 1)],
}

VIT_SPEC = {   # (transformer blocks, width, heads); MLP ratio 2; patch from the image size. One width, three
    # depths, as cnn_a..cnn_c share one channel plan; width 256 keeps vit_a above mlp_a at 64 px RGB (~0.84M)
    "vit_a": (2, 256, 4),                                     # 5 hooked blocks,  ~1.1M (28x28x3, 10 classes)
    "vit_b": (4, 256, 4),                                     # 9 hooked blocks,  ~2.1M
    "vit_c": (6, 256, 4),                                     # 13 hooked blocks, ~3.2M (ViT-Lite-6/4's shape)
}


def vit_patch(img: int) -> int:
    """Patch side for an image side: 28 and 32 px -> 4, 64 px -> 8, so a ViT sees at most 8 x 8 tokens."""
    return 4 * max(1, -(-img // 32))


class MLPNet(nn.Module):
    """Plain fully connected network: flatten -> DenseBlocks -> linear head."""

    def __init__(self, num_classes: int, hidden, in_ch: int = 3, img: int = 28) -> None:
        super().__init__()
        dims = [in_ch * img * img] + list(hidden)
        self.blocks = nn.Sequential(*[DenseBlock(a, b) for a, b in zip(dims, dims[1:])])
        self.head = nn.Linear(dims[-1], num_classes)
        self.feat_dim = dims[-1]

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x.flatten(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class CNNNet(nn.Module):
    """Plain CNN: PlainConvBlocks -> flatten -> linear head."""

    def __init__(self, num_classes: int, spec, in_ch: int = 3, img: int = 28) -> None:
        super().__init__()
        blocks, c, s = [], in_ch, img
        for co, st in spec:
            blocks.append(PlainConvBlock(c, co, st))
            c, s = co, (s - 1) // st + 1
        self.blocks = nn.Sequential(*blocks)
        self.feat_dim = c * s * s
        self.head = nn.Linear(self.feat_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class ViTNet(nn.Module):
    """Small ViT: patch-embedding stem -> `depth` x (attention block, MLP block) -> LayerNorm ->
    mean over tokens (no class token) -> linear head. The attention and MLP halves are separate
    hooked blocks, so each is a node of the client's graph."""

    def __init__(self, num_classes: int, depth: int, dim: int, heads: int, in_ch: int = 3,
                 img: int = 28, mlp_ratio: int = 2) -> None:
        super().__init__()
        self.patch = vit_patch(img)
        self.stem = PatchEmbed(in_ch, dim, self.patch, (img // self.patch) ** 2)
        blocks = []
        for _ in range(depth):
            blocks += [ViTAttnBlock(dim, heads), ViTMLPBlock(dim, mlp_ratio)]
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self.feat_dim = dim

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.blocks(self.stem(x))).mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class CNNPooled(CNNNet):
    """cnn_a with parameter-free average pooling of its flattened features to 128 entries before a linear head, the form
    of FedMRL's shared network: about 0.5M parameters at 64 px and 38 classes, where cnn_a's own head alone has 2.5M."""

    def __init__(self, num_classes: int, spec, in_ch: int = 3, img: int = 28, width: int = 128) -> None:
        super().__init__(num_classes, spec, in_ch=in_ch, img=img)
        self.pool = nn.AdaptiveAvgPool1d(width)
        self.feat_dim = width
        self.head = nn.Linear(width, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.blocks(x).flatten(1).unsqueeze(1)).squeeze(1)


class UNetCls(nn.Module):
    """U-Net (Ronneberger et al., 2015): 23 conv layers (9 double-conv blocks, 4 up-convs,
    final 1x1) + one linear head on the pooled output map. Base width 38 -> ~11M params."""

    def __init__(self, num_classes: int, in_ch: int = 3, img: int = 28, base: int = 38) -> None:
        super().__init__()
        w = [base, base * 2, base * 4, base * 8, base * 16]
        self.d0, self.d1, self.d2, self.d3 = (UNetBlock(in_ch, w[0]), UNetBlock(w[0], w[1]),
                                              UNetBlock(w[1], w[2]), UNetBlock(w[2], w[3]))
        self.mid = UNetBlock(w[3], w[4])
        self.u3 = nn.ConvTranspose2d(w[4], w[3], 2, 2)
        self.e3 = UNetBlock(w[4], w[3])
        self.u2 = nn.ConvTranspose2d(w[3], w[2], 2, 2)
        self.e2 = UNetBlock(w[3], w[2])
        self.u1 = nn.ConvTranspose2d(w[2], w[1], 2, 2)
        self.e1 = UNetBlock(w[2], w[1])
        self.u0 = nn.ConvTranspose2d(w[1], w[0], 2, 2)
        self.e0 = UNetBlock(w[1], w[0])
        self.out = nn.Conv2d(w[0], w[0], 1)
        self.head = nn.Linear(w[0], num_classes)
        self.feat_dim = w[0]

    @staticmethod
    def _up(u: nn.Module, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = u(x)
        dh, dw = skip.shape[-2] - x.shape[-2], skip.shape[-1] - x.shape[-1]
        if dh or dw:
            x = nn.functional.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])
        return torch.cat([skip, x], 1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        pool = nn.functional.max_pool2d
        s0 = self.d0(x)
        s1 = self.d1(pool(s0, 2))
        s2 = self.d2(pool(s1, 2))
        s3 = self.d3(pool(s2, 2, ceil_mode=True))
        m = self.mid(pool(s3, 2, ceil_mode=True))
        y = self.e3(self._up(self.u3, m, s3))
        y = self.e2(self._up(self.u2, y, s2))
        y = self.e1(self._up(self.u1, y, s1))
        y = self.e0(self._up(self.u0, y, s0))
        return torch.relu(self.out(y)).mean(dim=(2, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


ZOOS = {
    "zoo1": "cnn_a,cnn_b,cnn_c,unet,mlp_a,mlp_b,mlp_c,mlp_d,mlp_e,mlp_f",
    "zoo2": "mlp_f,cnn_b,deit_tiny",
}
ZOOS["zoo1x3"] = ",".join([ZOOS["zoo1"]] * 3)     # 30 clients, every zoo1 architecture three times
ZOOS["zoo1x2"] = ",".join([ZOOS["zoo1"]] * 2)     # 20 clients: a federation over two datasets
ZOOS["same_cnn"] = ",".join(["cnn_b"] * 10)        # heterogeneity grid: no architecture heterogeneity
ZOOS["same_mlp"] = ",".join(["mlp_c"] * 10)
ZOOS["conv4"] = "cnn_a,cnn_b,cnn_c,unet,cnn_a,cnn_b,cnn_c,unet,cnn_a,cnn_b"   # medium: one family of close depth
ZOOS["zoo3"] = "cnn_a,cnn_b,cnn_c,unet,mlp_a,mlp_d,mlp_f,vit_a,vit_b,vit_c"    # with ViTs: MLPs of 2, 6 and 10 layers
ZOOS["zoo3x3"] = ",".join([ZOOS["zoo3"]] * 3)     # 30 clients, as zoo1x3
ZOOS["zoo3x2"] = ",".join([ZOOS["zoo3"]] * 2)     # 20 clients, as zoo1x2


# ── Registry ──────────────────────────────────────────────────────────────────

# family -> block classes that receive FiLM hooks (and are graph nodes).
FAMILY_TARGETS: Dict[str, Tuple[type, ...]] = {
    "simplecnn": (ConvBlock,),
    "vgg9": (ConvBlock,),
    "resnet18": (BasicBlock,),
    "vit_tiny": (ViTBlock,),
    "deit_tiny": (ViTBlock,),
    "mixer_s": (MixerBlock,),
    "mlp": (MLPBlock,),
    "unet": (UNetBlock,),
    **{k: (DenseBlock,) for k in MLP_HIDDEN},
    **{k: (PlainConvBlock,) for k in CNN_SPEC},
    "cnn_ap": (PlainConvBlock,),
    **{k: (PatchEmbed, ViTAttnBlock, ViTMLPBlock) for k in VIT_SPEC},
}

_FACTORY = {
    "simplecnn": SimpleCNN,
    "vgg9": VGG9,
    "resnet18": ResNet18,
    "vit_tiny": ViTTiny,
    "mixer_s": MixerS,
    "mlp": MLP,
}


def build_model(family: str, num_classes: int, in_ch: int = 3, img: int = 28) -> nn.Module:
    if family in MLP_HIDDEN:
        return MLPNet(num_classes, MLP_HIDDEN[family], in_ch=in_ch, img=img)
    if family in CNN_SPEC:
        return CNNNet(num_classes, CNN_SPEC[family], in_ch=in_ch, img=img)
    if family == "cnn_ap":         # the small proxy
        return CNNPooled(num_classes, CNN_SPEC["cnn_a"], in_ch=in_ch, img=img)
    if family == "unet":
        return UNetCls(num_classes, in_ch=in_ch, img=img)
    if family in VIT_SPEC:
        return ViTNet(num_classes, *VIT_SPEC[family], in_ch=in_ch, img=img)
    if family == "deit_tiny":      # DeiT-Tiny (Touvron et al., 2021) = ViT-Ti, no distillation token
        return ViTTiny(num_classes=num_classes, in_ch=in_ch, img=img)
    if family not in _FACTORY:
        raise ValueError(f"Unknown family '{family}'. Choices: {sorted(_FACTORY)}")
    return _FACTORY[family](num_classes=num_classes, in_ch=in_ch)


def film_d_model(model: nn.Module, family: str) -> int:
    """Widest hooked-block dimension — the FiLM MLP's output is 2*d_model and
    is sliced to each block's own width at hook time."""
    targets = FAMILY_TARGETS[family]
    dims = [m.out_dim for m in model.modules() if isinstance(m, targets)]
    if not dims:
        raise ValueError(f"No FiLM target blocks found for family '{family}'")
    return max(dims)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
