"""The model graph for dense clients (MULTITASK_DESIGN sections 2 and 9.2): the block graph, the GNN and the port of models/model_graph.py, with class presence in place of the class probability.

Every node carries a K-dimensional presence vector in the class slots. Output node: the mean over pixels of the per-class softmax of the head, background left out (image-level share of each class).
Block nodes: sigmoid of a private linear read-out of the block's detached channel means, trained with a binary cross-entropy per class on the classes present in the image. Entropy slot: the
mean binary entropy of the vector, in [0, 1]. A task column joins the static node features (1 = segmentation, 0 = classification), so one GNN can tell the two meanings apart in a mixed federation.
The code is per image and channel-wise, so it carries no spatial information. The heads stay private. The GNN's read-out predicts presence and enters only that image-level loss; it is not added to
any pixel output (no fuse gate). With --restricted, classes without training pixels leave the pixel loss and these losses; background is always held.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from unifiedfl.models.model_graph import BlockGraph, GraphProbe, PortFiLM, batch_graph


def presence_of_logits(logits: torch.Tensor) -> torch.Tensor:
    """(B, K + 1, H, W) pixel logits -> (B, K) mean pixel probability per foreground class."""
    return logits.softmax(1).mean((2, 3))[:, 1:]


def presence_targets(y: torch.Tensor, K: int) -> torch.Tensor:
    """(B, H, W) masks -> (B, K) floats, 1 where the class has pixels in the image."""
    t = torch.zeros(y.shape[0], K + 1, device=y.device)
    t.scatter_(1, y.flatten(1), 1.0)
    return t[:, 1:]


def binary_entropy(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-6, 1 - 1e-6)
    return (-(p * p.log() + (1 - p) * (1 - p).log())).mean(-1) / math.log(2)


def restrict_pixels(logits: torch.Tensor, held) -> torch.Tensor:
    return logits if held is None else logits.masked_fill(~held.view(1, -1, 1, 1), -1e4)


def with_task_column(g: BlockGraph, task: float = 1.0) -> BlockGraph:
    g.static_x = torch.cat([g.static_x, torch.full((g.static_x.shape[0], 1), task, device=g.static_x.device)], dim=1)
    return g


class DensePortFiLM(PortFiLM):
    """PortFiLM with image-level presence losses. No fuse gate; `held` here has K + 1 entries, background first."""

    def __init__(self, graph: BlockGraph, **kw) -> None:
        super().__init__(graph, evidence=True, readout=False, **kw)
        self._gnn_presence = None

    def aux_loss(self, y: torch.Tensor):
        if self._aux is None:
            return 0.0
        ev, gl = self._aux
        self._aux = None
        target = presence_targets(y, self.n_classes)
        weight = None if self.held is None else self.held[1:].float().expand_as(target)
        bce = lambda l: F.binary_cross_entropy_with_logits(l, target, weight=weight)
        loss = sum(bce(l) for l in ev) / len(ev)
        return loss + self.readout_weight * bce(gl)


class DenseBridge:
    """The dense proxy: one small network on every client, trained on the client's pixels and averaged by the server (models/model_graph.py ProxyBridge)."""

    def __init__(self, net: nn.Module, graph: BlockGraph) -> None:
        self.net, self.graph, self.probe = net, graph, GraphProbe(graph, net)
        self.held = None

    def features(self, x: torch.Tensor, update: bool) -> torch.Tensor:
        Z, _, logits = self.probe.collect(self.net, x, update=update)
        K = self.graph.n_classes
        C = torch.zeros(x.shape[0], self.graph.num_nodes, K + 1, device=x.device)
        p = presence_of_logits(logits)
        C[:, -1, :K], C[:, -1, K] = p, binary_entropy(p)
        return self.probe.finish(Z, C, update)

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(restrict_pixels(self.net(x), self.held), y)


def dense_embeddings(client, x: torch.Tensor, update: bool):
    """Probe pass -> per-image block graph -> shared GNN: per-node codes (B, N, D) and the GNN's presence logits (B, K)."""
    film, probe, g = client.film, client.probe, client.graph
    film._node_embeddings = film._graph_embedding = None
    Z, feats, logits = probe.collect(client.model, x, update=update)
    B, K = x.shape[0], g.n_classes
    C = torch.zeros(B, probe.n, K + 1, device=x.device)
    p = presence_of_logits(logits)
    C[:, -1, :K], C[:, -1, K] = p, binary_entropy(p)
    ev = []
    for j, lin in enumerate(film.evidence):
        f, n = feats[film.node_idx[j]], film.node_idx[j]
        lg = lin(F.layer_norm(f, f.shape[-1:]))
        ev.append(lg)
        q = lg.detach().sigmoid()
        C[:, n, :K], C[:, n, K] = q, binary_entropy(q)
    feats = probe.finish(Z, C, update)
    bridge = getattr(client, "bridge", None)
    if bridge is not None:
        feats = torch.cat([feats[:, :-1], bridge.features(x, update), feats[:, -1:]], dim=1)
    node, graph = client.gnn(batch_graph(g, feats))
    if update and torch.is_grad_enabled():
        film._aux = (ev, graph)
    return node.view(B, g.num_nodes, -1), graph
