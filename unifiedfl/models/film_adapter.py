"""FiLM conditioning adapter for heterogeneous vision backbones.

Vision port of EquitableEdu's ``unifiedfl/models/film_adapter.py``. Same
mechanism — a private 2-layer MLP maps each hooked block's 64-d GNN node
embedding to (gamma, beta), applied residually with a learnable scalar alpha
initialised to 0 (identity at init; the zero-conv warm start):

    h~ = h + alpha * (gamma (*) h + beta)

Vision-specific deviations:
  * hook targets come from ``zoo.FAMILY_TARGETS`` (ConvBlock / BasicBlock /
    ViTBlock / MixerBlock) instead of HF transformer block classes;
  * hidden states may be 4-D CNN feature maps (B, C, H, W) — gamma/beta then
    broadcast channel-wise, FiLM's original formulation — or 3-D token
    tensors (B, N, D), broadcast feature-wise as in the NLP version;
  * CNN block widths vary per stage, so the MLP's output is sized for the
    widest hooked block (``d_model = max out_dim``) and sliced to each
    block's own ``out_dim`` at hook time. For ViT/Mixer all blocks share one
    width and the slice is a no-op.
"""
from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn

from unifiedfl.models.zoo import FAMILY_TARGETS

logger = logging.getLogger("unifiedfl")


class FiLMAdapter(nn.Module):
    """Private per-client FiLM modulator driven by shared-GNN node embeddings.

    Runs in FP32; outputs are cast to the backbone hidden-state dtype.

    Parameters
    ----------
    d_model : int
        Widest hooked-block dimension of the client's backbone
        (see ``zoo.film_d_model``).
    film_hidden : int
        Hidden size of the 2-layer MLP.
    alpha_init : float
        Initial value of the learnable residual scale (0.0 = identity).
    model_family : str
        Key into ``zoo.FAMILY_TARGETS`` — which block classes receive hooks.
    """

    def __init__(
        self,
        d_model: int,
        film_hidden: int = 128,
        alpha_init: float = 0.0,
        model_family: str = "simplecnn",
        n_alpha: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.model_family = model_family
        self.n_alpha = n_alpha

        self.mlp = nn.Sequential(
            nn.Linear(64, film_hidden),
            nn.ReLU(),
            nn.Linear(film_hidden, 2 * d_model),
        )
        # n_alpha == 1: scalar gate (shape () — matches old snapshots);
        # n_alpha > 1: one zero-init gate per hooked block, assigned in
        # registration order — finer-grained engagement, same no-harm property.
        if n_alpha == 1:
            self.alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))
        else:
            self.alpha = nn.Parameter(
                torch.full((n_alpha,), alpha_init, dtype=torch.float32))

        self._hook_handles: List[torch.utils.hooks.RemovableHandle] = []
        self._node_embeddings: Optional[torch.Tensor] = None
        self._graph_embedding: Optional[torch.Tensor] = None
        self._layer_to_node_idx: Dict[str, int] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def update_embeddings(
        self,
        node_embeddings: torch.Tensor,
        graph_embedding: torch.Tensor,
        layer_to_node_idx: Dict[str, int],
    ) -> None:
        """Store the latest GNN outputs for use by active hooks."""
        self._node_embeddings = node_embeddings
        self._graph_embedding = graph_embedding
        self._layer_to_node_idx = layer_to_node_idx

    def register_hooks(
        self,
        model: nn.Module,
        node_embeddings: torch.Tensor,
        layer_to_node_idx: Dict[str, int],
        graph_embedding: torch.Tensor,
    ) -> None:
        """Register forward hooks on all FiLM target blocks of the backbone."""
        self.update_embeddings(node_embeddings, graph_embedding, layer_to_node_idx)

        target_types = FAMILY_TARGETS.get(self.model_family, ())
        if not target_types:
            logger.warning(f"No hook targets for model family '{self.model_family}'")
            return

        n_hooked = 0
        for name, module in model.named_modules():
            if isinstance(module, target_types):
                alpha_idx = min(n_hooked, self.n_alpha - 1)
                handle = module.register_forward_hook(
                    self._make_hook(name, module, alpha_idx))
                self._hook_handles.append(handle)
                n_hooked += 1

        logger.debug(
            f"FiLM registered {len(self._hook_handles)} hooks "
            f"for family '{self.model_family}'"
        )

    def remove_hooks(self) -> None:
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()

    def get_alpha(self) -> float:
        """Scalar gate: signed value. Vector gates: mean |alpha| (for logs)."""
        if self.alpha.dim() == 0:
            return self.alpha.item()
        return self.alpha.abs().mean().item()

    # ── Private helpers ───────────────────────────────────────────────────────

    def _make_hook(self, layer_name: str, block: nn.Module,
                   alpha_idx: int = 0) -> Callable:
        width = int(getattr(block, "out_dim", self.d_model))

        def hook(module: nn.Module, inp: tuple, output: object) -> object:
            if self._node_embeddings is None:
                return output

            per_sample = self._node_embeddings.dim() == 3   # [B, N, 64] dynamic graphs
            if layer_name in self._layer_to_node_idx:
                node_idx = self._layer_to_node_idx[layer_name]
                z = (self._node_embeddings[:, node_idx] if per_sample
                     else self._node_embeddings[node_idx])   # [B, 64] or [64], with grad
            else:
                z = self._graph_embedding if per_sample else self._graph_embedding[0]

            # FiLM MLP in FP32 (immune to any surrounding autocast)
            with torch.amp.autocast("cuda", enabled=False):
                film_out = self.mlp(z.float())          # [(B,) 2 * d_model]
                gamma, beta = film_out.chunk(2, dim=-1)
            gamma, beta = gamma[..., :width], beta[..., :width]   # slice to block width

            if isinstance(output, tuple):
                h, rest = output[0], output[1:]
            else:
                h, rest = output, None
            if not isinstance(h, torch.Tensor) or h.dim() < 2:
                return output

            gamma = gamma.to(dtype=h.dtype, device=h.device)
            beta = beta.to(dtype=h.dtype, device=h.device)
            a = self.alpha if self.alpha.dim() == 0 else self.alpha[alpha_idx]
            alpha = a.to(dtype=h.dtype, device=h.device)

            b = gamma.shape[0] if per_sample else 1     # per-sample (B, width) or shared (width,)
            if h.dim() == 4:                            # (B, C, H, W): channel-wise
                gamma = gamma.reshape(b, -1, 1, 1)
                beta = beta.reshape(b, -1, 1, 1)
            elif h.dim() == 3:                          # (B, N, D): feature-wise
                gamma = gamma.reshape(b, 1, -1)
                beta = beta.reshape(b, 1, -1)
            else:                                       # (B, D)
                gamma = gamma.reshape(b, -1)
                beta = beta.reshape(b, -1)

            h_mod = h + alpha * (gamma * h + beta)
            if rest is not None:
                return (h_mod,) + rest
            return h_mod

        return hook
