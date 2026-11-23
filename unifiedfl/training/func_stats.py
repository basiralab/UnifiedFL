"""Live functional statistics per FiLM-target block, used as dynamic graph
node features (dims 16..18 of the extended 20-dim schema).

Collected with EMA during training forward/backward passes:
    act_mean : mean of the block's output hidden state
    act_std  : std of the block's output hidden state
    grad_rms : ||dL/dh||_2 / sqrt(numel) of the gradient wrt the block output

When registered AFTER the FiLM adapter's hooks, the forward statistics
describe the *conditioned* hidden state — the actual functional state of the
client model. This upgrades the architecture graph from a (mostly static)
structural fingerprint to a functional one: the GAT sees how each block
behaves on the client's data, without any data leaving the client.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class FunctionalStats:
    """Per-module EMA of activation and gradient statistics."""

    def __init__(self, momentum: float = 0.9) -> None:
        self.momentum = momentum
        self.stats: Dict[str, Dict[str, float]] = {}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def _ema(self, name: str, key: str, value: float) -> None:
        s = self.stats.setdefault(
            name, {"act_mean": 0.0, "act_std": 0.0, "grad_rms": 0.0})
        s[key] = self.momentum * s[key] + (1.0 - self.momentum) * value

    def register(self, model: nn.Module, target_types: Tuple[type, ...]) -> None:
        """Register forward + backward hooks on all target blocks. Call AFTER
        FiLM's register_hooks so forward stats see the conditioned output."""
        for name, module in model.named_modules():
            if not isinstance(module, target_types):
                continue

            def fwd(mod, inp, out, name=name):
                h = out[0] if isinstance(out, tuple) else out
                if isinstance(h, torch.Tensor):
                    with torch.no_grad():
                        hf = h.detach().float()
                        self._ema(name, "act_mean", hf.mean().item())
                        self._ema(name, "act_std", hf.std().item())
                return None                      # never modifies the output

            def bwd(mod, grad_input, grad_output, name=name):
                g = grad_output[0] if grad_output else None
                if isinstance(g, torch.Tensor):
                    with torch.no_grad():
                        gf = g.detach().float()
                        self._ema(name, "grad_rms",
                                  (gf.norm() / (gf.numel() ** 0.5)).item())
                return None

            self._handles.append(module.register_forward_hook(fwd))
            self._handles.append(module.register_full_backward_hook(bwd))

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def get(self, name: str) -> Optional[Dict[str, float]]:
        return self.stats.get(name)
