"""Per-sample dynamic architecture graphs.

Why: in GFL and UniLearnLM the GAT read (almost) static node features, so its
output was a fixed per-block code and FiLM a fixed per-block affine map that the
trainable backbone absorbs; the gate stayed near 0, a frozen GAT matched a
trained one, and the inference-time modulation was inert.

What: for every input, a gradient-free probe pass (FiLM off) records activation
statistics at every graph node (block or layer). Node features = the static
structural features (shared across samples) + these per-sample statistics,
standardized per node with running moments kept privately by the client. The
shared GAT then maps the input's activation profile across the whole network to
per-sample, per-block FiLM scales and shifts. The modulation depends on the input,
so the backbone cannot absorb it, and message passing lets every block's
modulation depend on the statistics of the blocks before and after it.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn

N_STATS = 6


def sample_stats(t: torch.Tensor) -> torch.Tensor:
    """(B, ...) activation -> (B, 6): mean, std, mean |x|, fraction > 0, log RMS,
    dispersion of the per-channel (per-feature) means."""
    f = t.detach().float().flatten(1)
    rms = f.pow(2).mean(1).sqrt()
    if t.dim() == 4:                       # (B, C, H, W): channels
        ch = t.detach().float().mean(dim=(2, 3))
    elif t.dim() == 3:                     # (B, N, D): features over tokens
        ch = t.detach().float().mean(dim=1)
    else:                                  # (B, D)
        ch = f
    disp = ch.std(dim=1) if ch.shape[1] > 1 else torch.zeros_like(rms)
    return torch.stack([f.mean(1), f.std(1) if f.shape[1] > 1 else torch.zeros_like(rms),
                        f.abs().mean(1), (f > 0).float().mean(1), torch.log1p(rms), disp], dim=1)


class DynamicProbe:
    """Collects per-sample node statistics with forward hooks on the graph's node modules."""

    def __init__(self, node_modules: List[Tuple[str, nn.Module]], momentum: float = 0.99) -> None:
        self.n = len(node_modules)
        self.momentum = momentum
        self.active = False
        self._buf: List = [None] * self.n
        self.mu = None            # (N, 6) running mean, private to the client
        self.var = None           # (N, 6) running variance
        self.present = None       # (N,) nodes whose output is a tensor
        self.override = None      # evaluation tests: "mean" (running-mean profile) | "shuffle"
        self._handles = [m.register_forward_hook(self._hook(i)) for i, (_, m) in enumerate(node_modules)]

    def _hook(self, i: int):
        def h(mod, inp, out):
            if self.active:
                t = out[0] if isinstance(out, tuple) else out
                if isinstance(t, torch.Tensor) and t.dim() >= 2:
                    self._buf[i] = sample_stats(t)
            return None
        return h

    @torch.no_grad()
    def collect(self, model: nn.Module, x: torch.Tensor, update: bool) -> torch.Tensor:
        """Run the probe pass and return standardized stats (B, N, 6)."""
        self._buf = [None] * self.n
        was_training = model.training
        model.eval()
        self.active = True
        try:
            model(x)
        finally:
            self.active = False
            model.train(was_training)
        B = x.shape[0]
        S = torch.zeros(B, self.n, N_STATS, device=x.device)
        present = torch.zeros(self.n, dtype=torch.bool, device=x.device)
        for i, b in enumerate(self._buf):
            if b is not None:
                S[:, i] = b
                present[i] = True
        if self.mu is None:
            self.mu, self.var, self.present = S.mean(0), S.var(0, unbiased=False) + 1e-4, present
        elif update:
            m = self.momentum
            self.mu = m * self.mu + (1 - m) * S.mean(0)
            self.var = m * self.var + (1 - m) * S.var(0, unbiased=False)
        Z = (S - self.mu) / (self.var + 1e-4).sqrt()
        Z = Z.clamp(-5, 5)
        Z[:, ~self.present] = 0.0
        if self.override == "mean":        # every sample gets the average activation profile
            Z = torch.zeros_like(Z)
        elif self.override == "shuffle":   # every sample gets another sample's profile
            Z = Z[torch.randperm(B, device=Z.device)]
        return Z

    def state(self) -> Dict[str, torch.Tensor]:
        return {"mu": self.mu, "var": self.var, "present": self.present}

    def load(self, st: Dict[str, torch.Tensor]) -> None:
        self.mu, self.var, self.present = st["mu"], st["var"], st["present"]

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


class _Batch:
    """Minimal stand-in for a torch_geometric batch (x, edge_index, batch)."""

    def __init__(self, x, edge_index, batch):
        self.x, self.edge_index, self.batch, self.edge_attr = x, edge_index, batch, None


_EDGE_CACHE: Dict = {}


def batched_graph(static_x: torch.Tensor, edge_index: torch.Tensor, Z: torch.Tensor) -> _Batch:
    """B copies of one graph with per-sample dynamic features -> one disjoint graph."""
    B, N, _ = Z.shape
    key = (edge_index.data_ptr(), N, B, edge_index.device)
    if key not in _EDGE_CACHE:
        offs = (torch.arange(B, device=edge_index.device) * N).view(B, 1, 1)
        ei = (edge_index.unsqueeze(0) + offs).permute(1, 0, 2).reshape(2, -1)
        bt = torch.arange(B, device=edge_index.device).repeat_interleave(N)
        if len(_EDGE_CACHE) > 64:
            _EDGE_CACHE.clear()
        _EDGE_CACHE[key] = (ei, bt)
    ei, bt = _EDGE_CACHE[key]
    x = torch.cat([static_x.unsqueeze(0).expand(B, -1, -1), Z], dim=-1).reshape(B * N, -1)
    return _Batch(x, ei, bt)


def dynamic_embeddings(client, x: torch.Tensor, update: bool):
    """Per-sample node embeddings (B, N, 64) and graph embeddings (B, 64)."""
    if not isinstance(client.probe, DynamicProbe):           # v2 block graph (models/model_graph.py)
        from unifiedfl.models.model_graph import graph_embeddings
        return graph_embeddings(client, x, update)
    client.film._node_embeddings = None          # FiLM off during the probe pass
    Z = client.probe.collect(client.model, x, update=update)
    g = client.graph
    node, graph = client.gnn(batched_graph(g.data.x, g.data.edge_index, Z))
    return node.view(x.shape[0], g.num_nodes, -1), graph
