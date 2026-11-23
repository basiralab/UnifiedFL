"""Architecture-graph construction for heterogeneous vision models.

Vision-native port of EquitableEdu's ``unifiedfl/models/graph_constructor.py``
(same 16-dim node-feature schema, same sequential-chain + self-loop topology,
same GraphData contract) with two documented deviations:

  * the "meaningful module" type map covers vision layers (Conv2d, BatchNorm2d,
    GroupNorm) and the zoo's FiLM-hooked block classes instead of HF
    transformer layer classes;
  * node-feature dim 15 (reserved/0 in the NLP version) carries the conv
    kernel size (0 for non-conv modules).

There is no LoRA here: clients train from scratch, so the dynamic features
(dims 6-8) are statistics of the module's *live* weight tensor, refreshed via
``refresh_graph_features``. Modules without a direct ``.weight`` (the block
containers) carry zeros there, exactly as HF block nodes did in the NLP
version.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.utils import add_self_loops

from unifiedfl.models.zoo import (
    FAMILY_TARGETS,
    BasicBlock,
    ConvBlock,
    DenseBlock,
    MixerBlock,
    MLPBlock,
    PatchEmbed,
    PlainConvBlock,
    UNetBlock,
    ViTAttnBlock,
    ViTBlock,
    ViTMLPBlock,
)

logger = logging.getLogger("unifiedfl")

# ── Layer-type ID mapping ────────────────────────────────────────────────────
# ids 1-4 match the NLP version; 5+ are vision types.
LAYER_TYPE_MAP: Dict[type, int] = {
    nn.Linear: 1,
    nn.LayerNorm: 2,
    nn.Embedding: 3,
    nn.MultiheadAttention: 4,
    nn.Conv2d: 5,
    nn.BatchNorm2d: 6,
    nn.GroupNorm: 7,
    ConvBlock: 8,
    BasicBlock: 9,
    ViTBlock: 10,
    MixerBlock: 11,
    MLPBlock: 12,
    nn.ConvTranspose2d: 13,
    DenseBlock: 14,
    PlainConvBlock: 15,
    UNetBlock: 16,
    PatchEmbed: 17,
    ViTAttnBlock: 18,
    ViTMLPBlock: 19,
}

BLOCK_TYPES = (ConvBlock, BasicBlock, ViTBlock, MixerBlock, MLPBlock, DenseBlock, PlainConvBlock, UNetBlock,
               PatchEmbed, ViTAttnBlock, ViTMLPBlock)

_MEANINGFUL = tuple(LAYER_TYPE_MAP)


def _is_meaningful(module: nn.Module) -> bool:
    return isinstance(module, _MEANINGFUL)


def _layer_type_id(module: nn.Module) -> int:
    tid = LAYER_TYPE_MAP.get(type(module))
    if tid is not None:
        return tid
    for cls, tid in LAYER_TYPE_MAP.items():
        if isinstance(module, cls):
            return tid
    return 0


def _size_features(module: nn.Module) -> Tuple[float, float]:
    """(in_size/1024, out_size/1024), best-effort per layer type."""
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        return module.in_channels / 1024.0, module.out_channels / 1024.0
    if isinstance(module, nn.Linear):
        return module.in_features / 1024.0, module.out_features / 1024.0
    if isinstance(module, nn.LayerNorm):
        sz = module.normalized_shape[0] if module.normalized_shape else 0
        return sz / 1024.0, 0.0
    if isinstance(module, nn.BatchNorm2d):
        return module.num_features / 1024.0, 0.0
    if isinstance(module, nn.GroupNorm):
        return module.num_channels / 1024.0, module.num_groups / 1024.0
    if isinstance(module, nn.Embedding):
        return module.num_embeddings / 1024.0, module.embedding_dim / 1024.0
    if isinstance(module, nn.MultiheadAttention):
        return module.embed_dim / 1024.0, float(module.num_heads) / 1024.0
    # Zoo blocks expose in_dim / out_dim.
    if hasattr(module, "in_dim") and hasattr(module, "out_dim"):
        return module.in_dim / 1024.0, module.out_dim / 1024.0
    return 0.0, 0.0


def _kernel_size(module: nn.Module) -> float:
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        return float(module.kernel_size[0])
    return 0.0


def _node_flags(module: nn.Module) -> Tuple[float, float, float, float, float]:
    """(is_attention, is_ff, is_norm, is_embed, has_bias)."""
    is_attn = float(isinstance(module, nn.MultiheadAttention))
    is_ff = float(isinstance(module, nn.Linear))
    is_norm = float(isinstance(module, (nn.LayerNorm, nn.BatchNorm2d, nn.GroupNorm)))
    is_emb = float(isinstance(module, nn.Embedding))
    has_bias = float(
        getattr(module, "bias", None) is not None
        and isinstance(getattr(module, "bias"), torch.Tensor)
    )
    return is_attn, is_ff, is_norm, is_emb, has_bias


def get_weight_stats(module: nn.Module) -> Tuple[float, float, float]:
    """(mean, std, l2_norm/sqrt(numel)) of the module's live weight tensor.

    Modules without a direct ``.weight`` tensor (block containers,
    MultiheadAttention wrappers) return zeros — matching the NLP version's
    behaviour for HF block nodes.
    """
    w = getattr(module, "weight", None)
    if not isinstance(w, torch.Tensor):
        return 0.0, 0.0, 0.0
    W = w.data.float()
    if W.numel() < 2:
        return W.mean().item(), 0.0, W.norm().item()
    return (
        W.mean().item(),
        W.std().item(),
        (W.norm() / (W.numel() ** 0.5)).item(),
    )


def _standardize(x: torch.Tensor) -> torch.Tensor:
    """Per-dimension z-score over nodes; constant dims map to 0."""
    return (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, keepdim=True) + 1e-6)


def dataflow_edges(model: nn.Module, node_names: set) -> set:
    """True module-level computation-graph edges via torch.fx symbolic
    tracing.

    Walks the traced graph in topological order propagating, for every fx
    node, the set of *meaningful* modules whose output flows into it; each
    meaningful call_module then receives a directed edge from every module in
    that set. Residual adds become genuine merge points (their consumer gets
    edges from BOTH branches), parallel paths become branches — structure the
    named_modules() chain cannot represent (and sometimes misorders, e.g. a
    BasicBlock's `down` shortcut).

    Returns a set of directed (src_name, dst_name) pairs. Raises on models
    torch.fx cannot trace — callers fall back to the chain.
    """
    import torch.fx as fx

    gm = fx.symbolic_trace(model)
    sources: Dict = {}
    edges = set()
    for n in gm.graph.nodes:
        if n.op in ("placeholder", "get_attr"):
            sources[n] = frozenset()
        elif n.op == "output":
            continue
        else:
            inc = frozenset().union(
                *[sources.get(a, frozenset()) for a in n.all_input_nodes]
            ) if n.all_input_nodes else frozenset()
            if n.op == "call_module" and n.target in node_names:
                for s in inc:
                    edges.add((s, n.target))
                sources[n] = frozenset({n.target})
            else:                      # pooling/activation/add/cat/... pass through
                sources[n] = inc
    return edges


# ── GraphData dataclass ──────────────────────────────────────────────────────

@dataclass
class GraphData:
    """Container for a client's architecture graph."""

    data: Data                                  # torch_geometric Data (x, edge_index)
    layer_to_node_idx: Dict[str, int]           # module_name -> node index
    node_modules: List[Tuple[str, nn.Module]]   # ordered (name, module) per node
    num_nodes: int
    model_name: str
    raw_x: torch.Tensor = None                  # unstandardized features
    normalize: bool = False                     # data.x = standardize(raw_x)
    feat_dim: int = 16

    def sync(self) -> None:
        """Propagate raw_x into data.x (standardized if requested)."""
        if self.normalize:
            self.data.x.copy_(_standardize(self.raw_x))
        # else data.x IS raw_x (same storage) — nothing to do.


# ── Graph builder ────────────────────────────────────────────────────────────

def build_graph(
    model: nn.Module,
    model_name: str,
    device: torch.device,
    feat_dim: int = 16,
    normalize: bool = False,
    rich_edges: bool = False,
    topology: str = None,
) -> GraphData:
    """Convert a vision model into a layer-level module graph.

    Nodes are every "meaningful" module (see LAYER_TYPE_MAP) in
    ``named_modules()`` order — block containers AND their sub-layers, so FiLM
    hooks on blocks resolve to their own node embedding. Edges connect
    consecutive nodes (bidirectional chain) plus self-loops; topology is fixed
    after construction. Dynamic features: dims 6..8 (weight stats) and, when
    ``feat_dim >= 20``, dims 16..18 (functional stats — activation mean/std +
    gradient RMS from the FunctionalStats collector).

    ``normalize``: per-dim z-score over nodes (raw features kept in raw_x).
    ``topology`` (supersedes the legacy ``rich_edges`` bool):
      chain    — consecutive named_modules() pairs (v1/v2 protocol default)
      rich     — chain + hierarchy + block-highway heuristics
      dataflow — torch.fx-traced computation graph + containment, with TYPED
                 edges (one-hot edge_attr: dataflow / containment / self-loop,
                 consumed by the GAT via edge_dim=3). Residual/skip paths and
                 parallel branches appear as real merge points. Falls back to
                 chain if tracing fails.
    """
    assert feat_dim >= 16, "feat_dim must be >= 16 (base schema)"
    topo = topology or ("rich" if rich_edges else "chain")
    assert topo in ("chain", "rich", "dataflow", "none"), topo   # none = self-loops only (graph ablation)
    node_modules: List[Tuple[str, nn.Module]] = [
        (name, module) for name, module in model.named_modules() if _is_meaningful(module)
    ]
    num_nodes = len(node_modules)
    if num_nodes == 0:
        raise ValueError(
            f"Graph construction produced 0 nodes for model {model_name}. "
            "Check layer filtering logic."
        )

    layer_to_node_idx = {name: idx for idx, (name, _) in enumerate(node_modules)}
    total_params = sum(p.numel() for p in model.parameters())

    x = torch.zeros(num_nodes, feat_dim, dtype=torch.float32)
    for idx, (name, module) in enumerate(node_modules):
        n_params = sum(p.numel() for p in module.parameters())
        feat2, feat3 = _size_features(module)
        mean, std, norm = get_weight_stats(module)
        is_attn, is_ff, is_norm, is_emb, has_bias = _node_flags(module)

        x[idx, 0] = float(_layer_type_id(module))
        x[idx, 1] = n_params / 1e6
        x[idx, 2] = feat2
        x[idx, 3] = feat3
        x[idx, 4] = idx / max(num_nodes - 1, 1)      # depth_ratio
        x[idx, 5] = 1.0                              # is_encoder (no decoders in vision)
        x[idx, 6] = mean
        x[idx, 7] = std
        x[idx, 8] = norm
        x[idx, 9] = is_attn
        x[idx, 10] = is_ff
        x[idx, 11] = is_norm
        x[idx, 12] = is_emb
        x[idx, 13] = has_bias
        x[idx, 14] = n_params / max(total_params, 1)  # rel_size
        x[idx, 15] = _kernel_size(module)             # deviation: kernel size

    names = [n for n, _ in node_modules]

    def hier_pairs():
        out = set()
        for i, ni in enumerate(names):
            if not ni:
                continue
            pre = ni + "."
            for j, nj in enumerate(names):
                if nj.startswith(pre):
                    out.add((i, j))
        return out

    # typed pairs: kind 0 = flow (chain or fx dataflow), 1 = containment
    typed: Dict[Tuple[int, int], int] = {}
    if topo == "dataflow":
        try:
            for s, d in dataflow_edges(model, set(layer_to_node_idx)):
                typed[(layer_to_node_idx[s], layer_to_node_idx[d])] = 0
        except Exception as e:  # noqa: BLE001 — untraceable model
            logger.warning(f"fx trace failed for {model_name} ({e}); "
                           "falling back to chain topology")
            topo = "chain"
        else:
            for pair in hier_pairs():
                typed.setdefault(pair, 1)
    if topo in ("chain", "rich"):
        for i in range(num_nodes - 1):
            typed[(i, i + 1)] = 0
    if topo == "rich":
        for pair in hier_pairs():
            typed.setdefault(pair, 1)
        block_ids = [i for i, (_, m) in enumerate(node_modules)
                     if isinstance(m, BLOCK_TYPES)]
        for a, b in zip(block_ids, block_ids[1:]):
            typed.setdefault((a, b), 0)

    edge_dim = 3 if topo == "dataflow" else 0
    if typed:
        src = [a for a, b in typed] + [b for a, b in typed]
        dst = [b for a, b in typed] + [a for a, b in typed]
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        kinds = torch.tensor(list(typed.values()) * 2, dtype=torch.long)
    else:
        edge_index = torch.zeros(2, 0, dtype=torch.long)
        kinds = torch.zeros(0, dtype=torch.long)

    if edge_dim:
        edge_attr = torch.zeros(edge_index.size(1), 3)
        edge_attr[torch.arange(len(kinds)), kinds] = 1.0
        edge_index, edge_attr = add_self_loops(
            edge_index, edge_attr, fill_value=torch.tensor([0.0, 0.0, 1.0]),
            num_nodes=num_nodes)
    else:
        edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
        edge_attr = None

    # Every FiLM-hooked block must own a node, so it is modulated by its own
    # embedding (UniLearnLM's T5/Qwen/SmolLM2 clients fell back to one pooled
    # embedding for all blocks; that cannot happen here).
    targets = FAMILY_TARGETS.get(model_name)
    if targets:
        missing = [n for n, m in model.named_modules()
                   if isinstance(m, targets) and n not in layer_to_node_idx]
        assert not missing, f"{model_name}: hooked blocks without a node: {missing[:3]}"

    raw_x = x.to(device)
    data_x = _standardize(raw_x).contiguous() if normalize else raw_x
    data = Data(x=data_x, edge_index=edge_index.to(device),
                edge_attr=edge_attr.to(device) if edge_attr is not None else None)
    logger.info(
        f"Graph built for {model_name}: {num_nodes} nodes, "
        f"{edge_index.size(1)} edges (incl. self-loops), feat_dim={feat_dim}, "
        f"normalize={normalize}, topology={topo}"
    )
    return GraphData(
        data=data,
        layer_to_node_idx=layer_to_node_idx,
        node_modules=node_modules,
        num_nodes=num_nodes,
        model_name=model_name,
        raw_x=raw_x,
        normalize=normalize,
        feat_dim=feat_dim,
    )


def refresh_graph_features(graph_data: GraphData, func_stats=None) -> None:
    """Update dynamic features in-place for all nodes.

    dims 6..8: live weight statistics (always).
    dims 16..18: functional statistics (activation mean/std EMA, gradient RMS
    EMA) from a ``FunctionalStats`` collector — only when the graph was built
    with feat_dim >= 20 and a collector is supplied.
    """
    if not isinstance(graph_data, GraphData):       # v2 block graph: no weight features
        return
    x = graph_data.raw_x if graph_data.raw_x is not None else graph_data.data.x
    for idx, (name, module) in enumerate(graph_data.node_modules):
        mean, std, norm = get_weight_stats(module)
        x[idx, 6] = mean
        x[idx, 7] = std
        x[idx, 8] = norm
        if func_stats is not None and graph_data.feat_dim >= 20:
            s = func_stats.get(name)
            if s is not None:
                x[idx, 16] = s["act_mean"]
                x[idx, 17] = s["act_std"]
                x[idx, 18] = s["grad_rms"]
    graph_data.sync()
