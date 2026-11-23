"""Model graph v2: a per-sample, block-level graph of the client's network, read by the shared GNN.

Why (full study, 23 Oct 2026): with the v1 graph (graph_constructor + dynamic_graph) the GNN could
be frozen at its random initialization, or stripped of its edges, at no cost on any of 7 datasets;
the graph did no work. Three causes, one fix each:
  1. The private FiLM MLP (64 -> 128 -> 2 x width, up to 0.36M parameters per client) learned the
     modulation from whatever code the GNN gave it, random codes included. Here the shared GNN emits
     the modulation code itself; a client owns only a fixed random port that maps the code onto its
     channels (port="fixed"), so every learned part of the modulation is shared and federated.
  2. The v1 graph had a node per sub-layer, chained in module-registration order, so three GAT
     layers reached only the neighbouring block, and no node knew anything its neighbours did not.
     Here a node is a hooked block, plus an input node and an output node; edges follow the data
     flow (U-Net skips included) in both directions, and the output node is a hub linked to every
     block (topology "hub"), so one message-passing step carries the network's current belief to
     every block.
  3. Nothing class-specific was on the graph. Here the output node carries the probe pass's class
     probabilities and, with evidence=True, every block carries the class probabilities of a private
     linear read-out of its own features: whatever its architecture, every client describes a
     sample in the same class space.
With readout=True the GNN also predicts the class from the output node's embedding; the prediction
is added to the backbone's logits through a private gate that starts at 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

from unifiedfl.models.dynamic_graph import N_STATS, _Batch, sample_stats
from unifiedfl.models.zoo import FAMILY_TARGETS

N_STATIC = 11
EDGE_TYPES = ("forward", "backward", "top_down", "bottom_up", "self")


def _width(shape: Tuple[int, ...]) -> int:
    return shape[-1] if len(shape) == 3 else shape[1]      # tokens (B, N, D) | (B, C, H, W) | (B, D)


def channel_means(t: torch.Tensor, grad: bool = False) -> torch.Tensor:
    """(B, ...) block output -> (B, width): per-channel (per-feature) means, detached unless grad."""
    t = (t if grad else t.detach()).float()
    if t.dim() == 4:
        return t.mean(dim=(2, 3))
    if t.dim() == 3:
        return t.mean(dim=1)
    return t.flatten(1)


@dataclass
class BlockGraph:
    """A client's block-level graph: node 0 = input, 1..n = hooked blocks in execution order,
    n + 1 = output (the head)."""

    static_x: torch.Tensor                  # (N, N_STATIC)
    edge_index: torch.Tensor                # (2, E), self-loops included
    edge_attr: torch.Tensor                 # (E, len(EDGE_TYPES)) one-hot edge type
    blocks: List[Tuple[str, nn.Module]]     # hooked blocks, execution order
    widths: List[int]                       # channel / feature width of every block's output
    layer_to_node_idx: Dict[str, int]       # block name -> node index
    num_nodes: int
    n_classes: int
    topology: str

    @property
    def feat_dim(self) -> int:
        return N_STATIC + N_STATS + self.n_classes + 1


def build_block_graph(model: nn.Module, family: str, device: torch.device, in_ch: int, img: int,
                      n_classes: int, topology: str = "hub") -> BlockGraph:
    """topology: hub = data flow both ways + output hub; flow = data flow both ways only;
    none = self-loops only (the no-edge ablation)."""
    assert topology in ("hub", "flow", "none"), topology
    targets = FAMILY_TARGETS[family]
    name_of = {m: n for n, m in model.named_modules() if isinstance(m, targets)}
    order: List[nn.Module] = []
    shapes: Dict = {}

    def rec(mod, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        if mod not in shapes:
            order.append(mod)
            shapes[mod] = tuple(t.shape)

    handles = [m.register_forward_hook(rec) for m in name_of]
    handles.append(model.head.register_forward_hook(rec))
    was = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(2, in_ch, img, img, device=next(model.parameters()).device))
    model.train(was)
    for h in handles:
        h.remove()
    blocks = [(name_of[m], m) for m in order if m is not model.head]
    n = len(blocks)
    N = n + 2
    assert n > 0 and model.head in shapes, f"{family}: no hooked blocks or no head"

    x = torch.zeros(N, N_STATIC)
    # 0-2 role (input, block, output) | 3-5 kind (spatial, vector, tokens) | 6 depth | 7 log width |
    # 8 log spatial size | 9 log parameters | 10 receives a skip connection
    kind = {4: 0, 2: 1, 3: 2}
    rows = [(0, (2, in_ch, img, img), 0)] + [(i, shapes[m], sum(p.numel() for p in m.parameters()))
                                            for i, (_, m) in enumerate(blocks, 1)]
    rows.append((N - 1, shapes[model.head], sum(p.numel() for p in model.head.parameters())))
    for i, s, n_par in rows:
        x[i, 0 if i == 0 else (2 if i == N - 1 else 1)] = 1.0
        x[i, 3 + kind.get(len(s), 1)] = 1.0
        x[i, 6] = i / (N - 1)
        x[i, 7] = math.log2(max(_width(s), 1)) / 11.0
        x[i, 8] = math.log2(s[2] * s[3] if len(s) == 4 else (s[1] if len(s) == 3 else 1)) / 12.0
        x[i, 9] = math.log10(n_par + 1) / 7.0

    idx = {nm: i for i, (nm, _) in enumerate(blocks, 1)}
    flow = [(i, i + 1) for i in range(N - 1)]                 # input -> blocks in order -> output
    for k in range(16):                                       # U-Net skips: d<k> -> e<k>
        if f"d{k}" in idx and f"e{k}" in idx:
            flow.append((idx[f"d{k}"], idx[f"e{k}"]))
            x[idx[f"e{k}"], 10] = 1.0
    typed: Dict[Tuple[int, int], int] = {}
    if topology != "none":
        for a, b in flow:
            typed[(a, b)] = 0
            typed.setdefault((b, a), 1)
    if topology == "hub":
        for i in range(N - 1):
            typed.setdefault((N - 1, i), 2)
            typed.setdefault((i, N - 1), 3)
    for i in range(N):
        typed[(i, i)] = 4
    edge_index = torch.tensor([[a for a, _ in typed], [b for _, b in typed]], dtype=torch.long)
    edge_attr = F.one_hot(torch.tensor(list(typed.values())), len(EDGE_TYPES)).float()
    return BlockGraph(static_x=x.to(device), edge_index=edge_index.to(device), edge_attr=edge_attr.to(device),
                      blocks=blocks, widths=[_width(shapes[m]) for _, m in blocks], layer_to_node_idx=idx,
                      num_nodes=N, n_classes=n_classes, topology=topology)


class GraphProbe:
    """Per-sample node features of a BlockGraph from a gradient-free probe pass (FiLM off):
    activation statistics of every node (standardized with private running moments), the blocks'
    channel means (for the evidence read-outs) and the head's logits. With grad (v2f, training only)
    the pass keeps the autograd graph of the channel means and the logits, so a loss on the class
    probabilities of the graph reaches the backbone; the statistics stay detached."""

    def __init__(self, graph: BlockGraph, model: nn.Module, momentum: float = 0.99) -> None:
        self.n = graph.num_nodes
        self.momentum = momentum
        self.active = False
        self.grad = False
        self._stats: List = [None] * self.n
        self._feats: List = [None] * self.n
        self._logits = None
        self.mu = self.var = self.present = self.cls_mu = None
        self.override = None      # evaluation tests: "mean" (running-mean features) | "shuffle"
        self.static_code = False  # control (--static-code): the statistics always at their running mean, the class features per sample
        self._handles = [m.register_forward_hook(self._hook(i)) for i, (_, m) in enumerate(graph.blocks, 1)]
        self._handles.append(model.head.register_forward_hook(self._hook(self.n - 1)))

    def _hook(self, i: int):
        def h(mod, inp, out):
            if self.active:
                t = out[0] if isinstance(out, tuple) else out
                self._stats[i] = sample_stats(t)
                if i == self.n - 1:
                    self._logits = (t if self.grad else t.detach()).float()
                else:
                    self._feats[i] = channel_means(t, self.grad)
            return None
        return h

    def collect(self, model: nn.Module, x: torch.Tensor, update: bool, grad: bool = False):
        """Probe pass -> standardized statistics (B, N, 6), block features [None | (B, width)], logits
        (the last two keep their autograd graph when grad)."""
        self._stats, self._feats, self._logits = [None] * self.n, [None] * self.n, None
        was = model.training
        model.eval()
        self.active, self.grad = True, grad
        try:
            with torch.set_grad_enabled(grad):
                model(x)
        finally:
            self.active, self.grad = False, False
            model.train(was)
        with torch.no_grad():
            Z = self._standardize(x, update)
        return Z, self._feats, self._logits

    def _standardize(self, x: torch.Tensor, update: bool) -> torch.Tensor:
        self._stats[0] = sample_stats(x)
        B = x.shape[0]
        S = torch.zeros(B, self.n, N_STATS, device=x.device)
        present = torch.zeros(self.n, dtype=torch.bool, device=x.device)
        for i, b in enumerate(self._stats):
            if b is not None:
                S[:, i] = b
                present[i] = True
        if self.mu is None:
            self.mu, self.var, self.present = S.mean(0), S.var(0, unbiased=False) + 1e-4, present
        elif update:
            m = self.momentum
            self.mu = m * self.mu + (1 - m) * S.mean(0)
            self.var = m * self.var + (1 - m) * S.var(0, unbiased=False)
        Z = ((S - self.mu) / (self.var + 1e-4).sqrt()).clamp(-5, 5)
        Z[:, ~self.present] = 0.0
        return Z

    @torch.no_grad()
    def finish(self, Z: torch.Tensor, C: torch.Tensor, update: bool) -> torch.Tensor:
        """Join statistics and class features; apply the evaluation overrides to both."""
        if self.cls_mu is None:
            self.cls_mu = C.mean(0)
        elif update:
            self.cls_mu = self.momentum * self.cls_mu + (1 - self.momentum) * C.mean(0)
        if self.static_code:               # standardized with the running moments, the running mean is 0
            Z = torch.zeros_like(Z)
        if self.override == "mean":        # every sample gets the average profile
            Z, C = torch.zeros_like(Z), self.cls_mu.expand_as(C).clone()
        elif self.override == "shuffle":   # every sample gets another sample's profile
            perm = torch.randperm(Z.shape[0], device=Z.device)
            Z, C = Z[perm], C[perm]
        return torch.cat([Z, C], dim=-1)

    def state(self) -> Dict[str, torch.Tensor]:
        return {"mu": self.mu, "var": self.var, "present": self.present, "cls_mu": self.cls_mu}

    def load(self, st: Dict[str, torch.Tensor]) -> None:
        self.mu, self.var, self.present, self.cls_mu = st["mu"], st["var"], st["present"], st["cls_mu"]


def restrict(logits: torch.Tensor, held) -> torch.Tensor:
    """Restricted softmax: classes the client has no images of leave the training loss, so its local steps do not
    push their logits down and what the federation learned about them survives (held = None: all classes)."""
    return logits if held is None else logits.masked_fill(~held, -1e4)


class ProxyBridge:
    """A small network of one architecture on every client, trained on the client's data and averaged by the server.
    Unlike the GNN it holds class knowledge in its weights, so it can carry classes the client has no images of. The
    GNN reads its per-sample statistics and class probabilities next to the private network's (join_graphs)."""

    def __init__(self, net: nn.Module, graph: BlockGraph) -> None:
        self.net, self.graph, self.probe = net, graph, GraphProbe(graph, net)
        self.held = None
        self.last_logits = None                              # v2pg: this batch's class logits, detached
        self.last_feats = None                               # v2pa: its last block's channel means, detached
        self.joint = False                                   # v2pj: set by enable_joint
        self.last_pooled = self._head_in = self._train_logits = None

    def enable_joint(self) -> None:
        """v2pj: the adapter reads the input of the proxy's head (cnn_ap: the flattened features pooled to 128, FedMRL's
        form), and in training it reads them with grad from the proxy's own training pass (joint_forward), so the client's
        loss reaches the proxy, through the adapter only."""
        self.joint = True
        self.net.head.register_forward_pre_hook(self._keep_head_in)

    def _keep_head_in(self, mod, inp):
        self._head_in = inp[0]

    def joint_forward(self, x: torch.Tensor) -> torch.Tensor:
        """v2pj, training: the proxy's train-mode pass with grad. Its pooled features go to the adapter; its logits are kept
        for loss(), so the proxy still runs one training pass a batch, as in v2p."""
        f = self.net.forward_features(x)
        self._train_logits = self.net.head(f)
        return f

    def features(self, x: torch.Tensor, update: bool) -> torch.Tensor:
        Z, feats, logits = self.probe.collect(self.net, x, update=update)
        self.last_logits = logits.detach()
        self.last_feats = next(f for f in reversed(feats) if f is not None).detach()
        if self.joint:                                       # v2pj outside training: the probe pass's pooled features
            self.last_pooled = self._head_in.detach()
        K = self.graph.n_classes
        C = torch.zeros(x.shape[0], self.graph.num_nodes, K + 1, device=x.device)
        p = logits.softmax(-1)
        C[:, -1, :K], C[:, -1, K] = p, _norm_entropy(p)
        return self.probe.finish(Z, C, update)

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        logits, self._train_logits = (self._train_logits if self._train_logits is not None else self.net(x)), None
        return F.cross_entropy(restrict(logits, self.held), y)


def join_graphs(priv: BlockGraph, prox: BlockGraph) -> BlockGraph:
    """One graph over both networks: the private nodes keep their indices, the proxy's nodes come before the private
    output, which stays the last node. Without edges (topology none) the proxy cannot reach the private network."""
    N, P = priv.num_nodes, prox.num_nodes
    pos_priv = lambda i: i if i < N - 1 else N - 1 + P
    typed = {(pos_priv(int(a)), pos_priv(int(b))): int(t)
             for (a, b), t in zip(priv.edge_index.T.tolist(), priv.edge_attr.argmax(1).tolist())}
    typed.update({(N - 1 + int(a), N - 1 + int(b)): int(t)
                  for (a, b), t in zip(prox.edge_index.T.tolist(), prox.edge_attr.argmax(1).tolist())})
    if priv.topology != "none":
        hub = N - 1 + P - 1                                  # the proxy's output node links to every private node
        for i in range(N):
            typed[(hub, pos_priv(i))] = EDGE_TYPES.index("top_down")
            typed[(pos_priv(i), hub)] = EDGE_TYPES.index("bottom_up")
    device = priv.edge_index.device
    edge_index = torch.tensor([[a for a, _ in typed], [b for _, b in typed]], dtype=torch.long, device=device)
    edge_attr = F.one_hot(torch.tensor(list(typed.values()), device=device), len(EDGE_TYPES)).float()
    x = torch.zeros(N + P, N_STATIC + 1, device=device)      # last column: the node belongs to the proxy
    x[:N - 1, :N_STATIC] = priv.static_x[:N - 1]
    x[N - 1:N - 1 + P, :N_STATIC] = prox.static_x
    x[N - 1:N - 1 + P, N_STATIC] = 1.0
    x[-1, :N_STATIC] = priv.static_x[-1]
    return BlockGraph(static_x=x, edge_index=edge_index, edge_attr=edge_attr, blocks=priv.blocks, widths=priv.widths,
                      layer_to_node_idx=priv.layer_to_node_idx, num_nodes=N + P, n_classes=priv.n_classes,
                      topology=priv.topology)


class ModelGraphGNN(nn.Module):
    """Shared GNN over block graphs: input MLP, `layers` pre-norm residual GATv2 layers with typed
    edges (each followed by a residual MLP), final LayerNorm. Outputs per node either the hidden
    embedding or, with code_dim > 0, the FiLM modulation code (the shared decoder); per graph either
    class logits from the output node (n_classes > 0) or the mean node embedding.
    protos (v2e): the output-node read-out also scores the cosine similarity to class prototypes, the
    class means of the output-node embedding that the server averages over the clients sharing this
    GNN (buffer `protos`, set by the server; zero rows = no prototype yet)."""

    def __init__(self, in_channels: int, hidden: int = 64, layers: int = 4, heads: int = 4,
                 code_dim: int = 0, n_classes: int = 0, protos: bool = False) -> None:
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_channels, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.convs = nn.ModuleList([GATv2Conv(hidden, hidden // heads, heads=heads, edge_dim=len(EDGE_TYPES),
                                              add_self_loops=False) for _ in range(layers)])
        self.norm1 = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.ffn = nn.ModuleList([nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.GELU(), nn.Linear(2 * hidden, hidden))
                                  for _ in range(layers)])
        self.norm2 = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.out_norm = nn.LayerNorm(hidden)
        self.code = nn.Linear(hidden, code_dim) if code_dim else None
        self.readout = nn.Linear(hidden, n_classes) if n_classes else None
        if protos:
            assert n_classes, "prototypes need the read-out"
            self.register_buffer("protos", torch.zeros(n_classes, hidden))
            self.proto_scale = nn.Parameter(torch.tensor(1.0))
        else:
            self.protos = None
        self.last_out = None

    def forward(self, data) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.inp(data.x.float())
        for conv, n1, ffn, n2 in zip(self.convs, self.norm1, self.ffn, self.norm2):
            x = x + conv(n1(x), data.edge_index, edge_attr=data.edge_attr)
            x = x + ffn(n2(x))
        h = self.out_norm(x)
        node = self.code(h) if self.code is not None else h
        hb = h.view(data.num_graphs, data.nodes_per_graph, -1)
        self.last_out = hb[:, -1]                             # output-node embedding (prototype space)
        graph = self.readout(hb[:, -1]) if self.readout is not None else hb.mean(1)
        if self.protos is not None:
            graph = graph + self.proto_scale * F.normalize(hb[:, -1], dim=-1) @ F.normalize(self.protos, dim=-1).T
        return node, graph


_CACHE: Dict = {}


def batch_graph(g: BlockGraph, feats: torch.Tensor) -> _Batch:
    """B copies of the block graph with per-sample features (B, N, F) -> one disjoint graph."""
    B, N, _ = feats.shape
    key = (id(g), B)
    if key not in _CACHE:
        offs = (torch.arange(B, device=g.edge_index.device) * N).view(B, 1, 1)
        ei = (g.edge_index.unsqueeze(0) + offs).permute(1, 0, 2).reshape(2, -1)
        if len(_CACHE) > 256:
            _CACHE.clear()
        _CACHE[key] = (ei, g.edge_attr.repeat(B, 1))
    ei, ea = _CACHE[key]
    x = torch.cat([g.static_x.unsqueeze(0).expand(B, -1, -1), feats], dim=-1).reshape(B * N, -1)
    b = _Batch(x, ei, None)
    b.edge_attr, b.num_graphs, b.nodes_per_graph = ea, B, N
    return b


class PortFiLM(nn.Module):
    """The private side of v2 conditioning: one FiLM gate per block (0 at start), the port from the
    GNN's per-block output to the block's channels, the per-block evidence read-outs and the gate of
    the GNN's prediction. Same hook API as FiLMAdapter.

    port: fixed    = random (2, width, rank) matrix per block, never trained; the GNN emits the code
          linear   = the same matrix, trained (private low-rank port)
          evidence = each channel's class votes (the block's evidence read-out weights, detached and
                     standardized per class) next to a fixed random part: the first K code entries
                     mean "scale the channels that vote for class k" in every client, whatever its
                     architecture, so the shared code has one meaning across the federation
          mlp      = v1's private MLP from the 64-d node embedding (the GNN emits embeddings)
    The block output h becomes h + alpha_b (gamma * h + beta), channel-wise for (B, C, H, W),
    feature-wise for (B, N, D) and (B, D).
    proxy_fusion (v2pg): the shared proxy's class logits (detached, so the proxy still learns only from its
    own loss) are added to the logits through a second private scalar gate fuse_p, 0 at start, next to fuse_w.
    enable_proxy_adapter (v2pa): the proxy's last-block channel means (detached, layer-normed) reach the logits
    through a private linear map, zero at start. v2pj (ProxyBridge.enable_joint): the same map reads the proxy's pooled
    features, with grad in training, so the client's loss also trains the proxy through it (FedMRL's joint training)."""

    def __init__(self, graph: BlockGraph, port: str = "fixed", rank: int = 16, hidden: int = 64,
                 evidence: bool = False, readout: bool = False, readout_weight: float = 0.5,
                 seed: int = 0, protos: bool = False, proto_weight: float = 0.5, align: bool = False,
                 align_weight: float = 0.5, proxy_fusion: bool = False) -> None:
        super().__init__()
        assert port in ("fixed", "linear", "evidence", "mlp"), port
        assert evidence or port != "evidence", "the evidence port needs the evidence read-outs"
        self.port, self.rank, self.readout_weight = port, rank, readout_weight
        self.n_classes = graph.n_classes
        self.d = rank + (graph.n_classes if port == "evidence" else 0)      # code entries per gamma / beta
        self.block_names = [nm for nm, _ in graph.blocks]
        self.node_idx = [graph.layer_to_node_idx[nm] for nm in self.block_names]
        self.widths = list(graph.widths)
        self.n_alpha = len(self.block_names)
        self.alpha = nn.Parameter(torch.zeros(self.n_alpha))
        if port == "mlp":
            self.mlp = nn.Sequential(nn.Linear(hidden, 128), nn.ReLU(), nn.Linear(128, 2 * max(self.widths)))
        else:
            gen = torch.Generator().manual_seed(seed)
            P = [torch.randn(2, w, rank, generator=gen) / math.sqrt(self.d) for w in self.widths]
            if port in ("fixed", "evidence"):
                for j, p in enumerate(P):
                    self.register_buffer(f"port{j}", p)
            else:
                self.ports = nn.ParameterList([nn.Parameter(p) for p in P])
        self.evidence = (nn.ModuleList([nn.Linear(w, graph.n_classes) for w in self.widths])
                         if evidence else None)
        self.fuse_w = nn.Parameter(torch.zeros(())) if readout else None
        self.fuse_p = nn.Parameter(torch.zeros(())) if proxy_fusion else None
        self.adapter_w = self.adapter_b = None               # v2pa, set by enable_proxy_adapter
        self._node_embeddings = None
        self._graph_embedding = None
        self._proxy_logits = None
        self._proxy_feats = None
        self._hook_handles: List = []
        self._aux = None
        self.protos, self.proto_weight = protos, proto_weight
        assert protos or not align, "alignment (v2f) needs the prototypes"
        self.align, self.align_weight = align, align_weight
        self.proto_sum = torch.zeros(graph.n_classes, hidden) if protos else None   # this round's class sums
        self.proto_cnt = torch.zeros(graph.n_classes) if protos else None
        self.held = None                                      # classes with images on this client (restricted softmax)

    @property
    def code_dim(self) -> int:
        return 0 if self.port == "mlp" else 2 * self.d

    def enable_proxy_adapter(self, width: int) -> None:
        """v2pa: a (K, width) map and a bias, both zero, so the client starts as v2p; zeros draw no random numbers, so the
        rest of the initialization is unchanged."""
        dev = self.alpha.device
        self.adapter_w = nn.Parameter(torch.zeros(self.n_classes, width, device=dev))
        self.adapter_b = nn.Parameter(torch.zeros(self.n_classes, device=dev))

    def update_embeddings(self, node_embeddings, graph_embedding, layer_to_node_idx=None) -> None:
        self._node_embeddings, self._graph_embedding = node_embeddings, graph_embedding

    def register_hooks(self, model, node_embeddings, layer_to_node_idx, graph_embedding) -> None:
        self.update_embeddings(node_embeddings, graph_embedding)
        for j, nm in enumerate(self.block_names):
            self._hook_handles.append(model.get_submodule(nm).register_forward_hook(self._make_hook(j)))
        if self.fuse_w is not None or self.fuse_p is not None or self.adapter_w is not None:
            self._hook_handles.append(model.head.register_forward_hook(self._fuse_hook))

    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def get_alpha(self) -> float:
        return self.alpha.abs().mean().item()

    def _gamma_beta(self, j: int, z: torch.Tensor):
        w = self.widths[j]
        if self.port == "mlp":
            g, b = self.mlp(z.float()).chunk(2, dim=-1)
            return g[..., :w], b[..., :w]
        P = self.ports[j] if self.port == "linear" else getattr(self, f"port{j}")
        Pg, Pb = P[0], P[1]                                   # (width, rank)
        if self.port == "evidence":
            W = self.evidence[j].weight.detach()              # (K, width): every channel's class votes
            W = (W - W.mean(1, keepdim=True)) / (W.pow(2).mean(1, keepdim=True).sqrt() + 1e-6) / math.sqrt(self.d)
            Pg, Pb = torch.cat([W.T, Pg], 1), torch.cat([W.T, Pb], 1)
        d = self.d
        return z[:, :d].float() @ Pg.T, z[:, d:2 * d].float() @ Pb.T

    def _make_hook(self, j: int):
        def hook(module, inp, output):
            if self._node_embeddings is None:
                return output
            h, rest = (output[0], output[1:]) if isinstance(output, tuple) else (output, None)
            with torch.amp.autocast("cuda", enabled=False):
                g, b = self._gamma_beta(j, self._node_embeddings[:, self.node_idx[j]])
            shape = {4: (h.shape[0], -1, 1, 1), 3: (h.shape[0], 1, -1)}.get(h.dim(), (h.shape[0], -1))
            g, b = g.to(h.dtype).reshape(shape), b.to(h.dtype).reshape(shape)
            h = h + self.alpha[j].to(h.dtype) * (g * h + b)
            return (h,) + rest if rest is not None else h
        return hook

    def _fuse_hook(self, module, inp, output):
        if self.fuse_w is not None and self._graph_embedding is not None:
            output = output + self.fuse_w.to(output.dtype) * self._graph_embedding.to(output.dtype)
        if self.fuse_p is not None and self._proxy_logits is not None:
            output = output + self.fuse_p.to(output.dtype) * self._proxy_logits.to(output.dtype)
        if self.adapter_w is not None and self._proxy_feats is not None:
            z = F.layer_norm(self._proxy_feats.float(), self._proxy_feats.shape[-1:])
            output = output + F.linear(z, self.adapter_w, self.adapter_b).to(output.dtype)
        return output

    def aux_loss(self, y: torch.Tensor):
        """Training losses of the last graph pass: evidence read-outs (their inputs are detached, so
        only the read-outs learn from it), with a read-out the GNN's own prediction, with prototypes
        (v2e) the GNN's pull towards the shared class prototype and, with alignment (v2f), the same
        pull through the GNN held fixed into the class probabilities of the graph, so the private
        backbone, its read-outs and its head learn where the federation puts each class."""
        if self._aux is None:
            return 0.0
        ev, gl, out, P, out_g = self._aux
        self._aux = None
        loss = 0.0
        if ev:
            loss = loss + sum(F.cross_entropy(restrict(l, self.held), y) for l in ev) / len(ev)
        if gl is not None:
            loss = loss + self.readout_weight * F.cross_entropy(restrict(gl, self.held), y)
        if self.protos and out is not None:
            u = F.normalize(out.float(), dim=-1)
            self.proto_sum.index_add_(0, y.cpu(), u.detach().cpu())
            self.proto_cnt.index_add_(0, y.cpu(), torch.ones(len(y)))
            has = P[y].abs().sum(-1) > 0                      # FedProto-style pull towards the shared class mean
            if has.any():
                cos = (u[has] * F.normalize(P[y][has].float(), dim=-1)).sum(-1)
                loss = loss + self.proto_weight * (1 - cos).mean()
                if out_g is not None:
                    cos = (F.normalize(out_g[has].float(), dim=-1) * F.normalize(P[y][has].float(), dim=-1)).sum(-1)
                    loss = loss + self.align_weight * (1 - cos).mean()
        return loss


@torch.no_grad()
def share_protos(clients, groups) -> None:
    """Server step of v2e: inside each group of clients that share one GNN, the class prototype is the
    count-weighted mean of the members' normalized output-node embeddings from the last round; a class
    nobody saw keeps its previous prototype. Resets every client's sums."""
    for grp in groups:
        S = sum(clients[i].film.proto_sum for i in grp)
        N = sum(clients[i].film.proto_cnt for i in grp)
        seen = N > 0
        for i in grp:
            P = clients[i].gnn.protos
            P[seen] = (S[seen] / N[seen, None]).to(P.device)
    for c in clients:
        c.film.proto_sum.zero_()
        c.film.proto_cnt.zero_()


def _norm_entropy(p: torch.Tensor) -> torch.Tensor:
    return -(p * p.clamp_min(1e-12).log()).sum(-1) / math.log(p.shape[-1])


def graph_embeddings(client, x: torch.Tensor, update: bool):
    """Probe pass -> per-sample block graph -> shared GNN. Returns the per-node outputs (B, N, D)
    and the graph output (B, K logits or B, hidden)."""
    film, probe, g = client.film, client.probe, client.graph
    film._node_embeddings = film._graph_embedding = film._proxy_logits = film._proxy_feats = None   # FiLM and fusion off in the probe pass
    align = film.align and update and torch.is_grad_enabled()
    Z, feats, logits = probe.collect(client.model, x, update=update, grad=align)
    B, K = x.shape[0], g.n_classes
    C = torch.zeros(B, probe.n, K + 1, device=x.device)      # the private network's nodes
    Cg = torch.zeros_like(C) if align else None              # v2f: the same class features, with grad
    p = logits.detach().softmax(-1)
    C[:, -1, :K], C[:, -1, K] = p, _norm_entropy(p)
    if align:
        pg = logits.softmax(-1)
        Cg[:, -1, :K], Cg[:, -1, K] = pg, _norm_entropy(pg)
    ev = []
    if film.evidence is not None:
        for j, lin in enumerate(film.evidence):
            f, n = feats[film.node_idx[j]], film.node_idx[j]
            lg = lin(F.layer_norm(f.detach(), f.shape[-1:]))  # f detached: only the read-out learns
            ev.append(lg)
            q = lg.detach().softmax(-1)
            C[:, n, :K], C[:, n, K] = q, _norm_entropy(q)
            if align:
                qg = lin(F.layer_norm(f, f.shape[-1:])).softmax(-1)
                Cg[:, n, :K], Cg[:, n, K] = qg, _norm_entropy(qg)
    out_g = None
    if align:                                                # the shared GNN held fixed: only the client learns
        gnn = client.gnn
        fixed = {**{k: v.detach() for k, v in gnn.named_parameters()}, **dict(gnn.named_buffers())}
        torch.func.functional_call(gnn, fixed, (batch_graph(g, torch.cat([Z, Cg], dim=-1)),))
        out_g = gnn.last_out
    feats = probe.finish(Z, C, update)
    bridge = getattr(client, "bridge", None)
    if bridge is not None:                                   # the proxy's nodes sit before the private output
        feats = torch.cat([feats[:, :-1], bridge.features(x, update), feats[:, -1:]], dim=1)
        if getattr(film, "fuse_p", None) is not None:        # v2pg: the main pass adds them through fuse_p
            film._proxy_logits = bridge.last_logits
        if getattr(film, "adapter_w", None) is not None:     # v2pa: and the features through the adapter
            film._proxy_feats = bridge.last_pooled if bridge.joint else bridge.last_feats   # v2pj: the pooled ones
    node, graph = client.gnn(batch_graph(g, feats))
    if update and torch.is_grad_enabled():
        film._aux = (ev, graph if film.fuse_w is not None else None, client.gnn.last_out,
                     getattr(client.gnn, "protos", None), out_g)
    return node.view(B, g.num_nodes, -1), graph
