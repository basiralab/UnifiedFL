"""Port-correctness tests: zoo, graphs, FiLM no-harm, grad flow, data, metrics.

Run:  python -m pytest tests/ -q     (CPU, seconds, no downloads)
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from unifiedfl.data.pathmnist import dirichlet_proportions, partition_by_proportions
from unifiedfl.evaluation.metrics import binary_auc, classification_metrics, macro_f1
from unifiedfl.models.film_adapter import FiLMAdapter
from unifiedfl.models.gnn import ArchitectureGNN
from unifiedfl.models.graph_constructor import build_graph, refresh_graph_features
from unifiedfl.models.zoo import FAMILY_TARGETS, build_model, count_params, film_d_model

FAMILIES = ["simplecnn", "vgg9", "resnet18", "vit_tiny", "mixer_s"]
DEVICE = torch.device("cpu")
N_CLASSES = 9

EXPECTED_PARAM_RANGE = {  # millions, generous bounds
    "simplecnn": (0.2, 1.5),
    "vgg9": (3.0, 8.0),
    "resnet18": (9.0, 13.0),
    "vit_tiny": (3.0, 7.0),
    "mixer_s": (1.0, 4.0),
}


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    return {f: build_model(f, N_CLASSES) for f in FAMILIES}


# ── Zoo ───────────────────────────────────────────────────────────────────────

def test_zoo_forward_shapes(models):
    x = torch.randn(2, 3, 28, 28)
    for f, m in models.items():
        out = m(x)
        assert out.shape == (2, N_CLASSES), f
        assert torch.isfinite(out).all(), f


def test_zoo_param_counts(models):
    for f, m in models.items():
        lo, hi = EXPECTED_PARAM_RANGE[f]
        mp = count_params(m) / 1e6
        assert lo <= mp <= hi, f"{f}: {mp:.2f}M outside [{lo}, {hi}]M"


# ── Architecture graphs ───────────────────────────────────────────────────────

def test_graph_build_all_families(models):
    for f, m in models.items():
        g = build_graph(m, f, DEVICE)
        assert g.num_nodes > 5, f
        assert torch.isfinite(g.data.x).all(), f
        assert g.data.x.shape == (g.num_nodes, 16), f
        # every FiLM-hooked block must resolve to its own node
        targets = FAMILY_TARGETS[f]
        block_names = [n for n, mod in m.named_modules() if isinstance(mod, targets)]
        assert block_names, f
        for name in block_names:
            assert name in g.layer_to_node_idx, f"{f}: block {name} has no graph node"


def test_graph_refresh_tracks_weight_change(models):
    m = models["simplecnn"]
    g = build_graph(m, "simplecnn", DEVICE)
    before = g.data.x[:, 6:9].clone()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    refresh_graph_features(g)
    assert not torch.allclose(before, g.data.x[:, 6:9])
    with torch.no_grad():  # restore
        for p in m.parameters():
            p.sub_(1.0)
    refresh_graph_features(g)


# ── FiLM ──────────────────────────────────────────────────────────────────────

def _conditioned(family, model):
    g = build_graph(model, family, DEVICE)
    film = FiLMAdapter(d_model=film_d_model(model, family), model_family=family)
    gnn = ArchitectureGNN()
    return g, film, gnn


@pytest.mark.parametrize("family", FAMILIES)
def test_film_no_harm_at_init(family, models):
    """alpha=0 => hooked forward is bit-identical to the plain forward."""
    model = models[family].eval()
    g, film, gnn = _conditioned(family, model)
    x = torch.randn(2, 3, 28, 28)
    with torch.no_grad():
        ref = model(x)
        node, graph = gnn(g.data)
    film.register_hooks(model, node, g.layer_to_node_idx, graph)
    try:
        with torch.no_grad():
            out = model(x)
    finally:
        film.remove_hooks()
    assert torch.equal(ref, out), f"{family}: FiLM at alpha=0 is not identity"


@pytest.mark.parametrize("family", ["simplecnn", "vit_tiny"])
def test_grad_reaches_gat_after_alpha_warmup(family):
    """Step 1: only alpha gets gradient (zero-conv). Step 2+: GAT gets gradient."""
    torch.manual_seed(0)
    model = build_model(family, N_CLASSES)
    g, film, gnn = _conditioned(family, model)
    x = torch.randn(4, 3, 28, 28)
    y = torch.randint(0, N_CLASSES, (4,))
    opt = torch.optim.SGD(
        list(model.parameters()) + list(film.parameters()) + list(gnn.parameters()), lr=0.1
    )

    def one_step():
        opt.zero_grad()
        node, graph = gnn(g.data)
        film.update_embeddings(node, graph, g.layer_to_node_idx)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()

    node, graph = gnn(g.data)
    film.register_hooks(model, node, g.layer_to_node_idx, graph)
    try:
        one_step()
        assert film.alpha.grad is not None and film.alpha.grad.abs().item() > 0
        gat_grad0 = max(p.grad.abs().max().item() for p in gnn.parameters()
                        if p.grad is not None)
        assert gat_grad0 == 0.0, "GAT should get NO gradient while alpha == 0"
        assert film.alpha.item() != 0.0, "alpha must move after step 1"

        one_step()
        gat_grad1 = max(p.grad.abs().max().item() for p in gnn.parameters()
                        if p.grad is not None)
        assert gat_grad1 > 0.0, "GAT must receive gradient once alpha != 0"
    finally:
        film.remove_hooks()


# ── Dirichlet partitioning ────────────────────────────────────────────────────

def test_dirichlet_partition_disjoint_and_complete():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 9, size=20000)
    fracs = [0.05, 0.10, 0.20, 0.30, 0.35]
    P = dirichlet_proportions(9, 5, alpha=0.3, fracs=fracs, rng=rng)
    parts = partition_by_proportions(labels, P, rng)
    allidx = np.concatenate(parts)
    assert len(allidx) == len(labels)
    assert len(np.unique(allidx)) == len(labels)


def test_dirichlet_fracs_respected_at_high_alpha():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 9, size=90000)
    fracs = [0.05, 0.10, 0.20, 0.30, 0.35]
    P = dirichlet_proportions(9, 5, alpha=1000.0, fracs=fracs, rng=rng)
    parts = partition_by_proportions(labels, P, rng)
    got = np.array([len(p) for p in parts]) / len(labels)
    assert np.allclose(got, fracs, atol=0.02)


def test_dirichlet_low_alpha_is_skewed():
    rng = np.random.default_rng(0)
    P_low = dirichlet_proportions(9, 5, 0.05, [0.2] * 5, rng)
    P_high = dirichlet_proportions(9, 5, 1000.0, [0.2] * 5, np.random.default_rng(0))
    assert P_low.max(axis=1).mean() > P_high.max(axis=1).mean() + 0.2


# ── Metrics ───────────────────────────────────────────────────────────────────

def test_binary_auc_known_value():
    scores = np.array([0.1, 0.4, 0.35, 0.8])
    y = np.array([0, 0, 1, 1])
    # pairs: (0.35 vs 0.1)=1, (0.35 vs 0.4)=0, (0.8 vs 0.1)=1, (0.8 vs 0.4)=1 -> 3/4
    assert abs(binary_auc(scores, y) - 0.75) < 1e-9


def test_binary_auc_ties():
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    y = np.array([0, 1, 0, 1])
    assert abs(binary_auc(scores, y) - 0.5) < 1e-9


def test_macro_f1_perfect_and_metrics_dict():
    y = np.array([0, 1, 2, 2])
    assert abs(macro_f1(y, y.copy(), 3) - 1.0) < 1e-9
    probs = np.eye(3)[y] * 0.9 + 0.05
    m = classification_metrics(y, probs, 3)
    assert m["accuracy"] == 1.0 and m["n"] == 4
    assert m["macro_auc"] == 1.0


# ── Baseline support (forward_features, public split, ProtoModel) ────────────

def test_forward_features_consistent_with_forward(models):
    x = torch.randn(2, 3, 28, 28)
    for f, m in models.items():
        m.eval()
        with torch.no_grad():
            feats = m.forward_features(x)
            assert feats.shape == (2, m.feat_dim), f
            assert torch.allclose(m(x), m.head(feats), atol=1e-6), f


def test_public_split_disjoint_from_all_shards():
    from unifiedfl.data.pathmnist import load_federated_pathmnist
    import os
    npz = "data/pathmnist.npz"
    if not os.path.exists(npz):
        pytest.skip("PathMNIST npz not on this machine")
    data = load_federated_pathmnist(npz, 3, alpha=0.3, fracs=[0.2, 0.3, 0.5],
                                    seed=0, public_size=900)
    pub = set(data.public_idx.tolist())
    assert len(pub) == 900
    for c in data.clients:
        assert not pub & set(c.train_idx.tolist())
    # same seed without public split -> different shards would break method
    # comparability; with it, shards must be reproducible:
    data2 = load_federated_pathmnist(npz, 3, alpha=0.3, fracs=[0.2, 0.3, 0.5],
                                     seed=0, public_size=900)
    assert np.array_equal(data.clients[0].train_idx, data2.clients[0].train_idx)


def test_proto_model_shapes():
    from unifiedfl.train_baselines import ProtoModel
    m = ProtoModel(build_model("vit_tiny", N_CLASSES), proto_dim=128,
                   num_classes=N_CLASSES)
    x = torch.randn(2, 3, 28, 28)
    assert m.features(x).shape == (2, 128)
    assert m(x).shape == (2, N_CLASSES)


def test_proto_regularizer_is_per_sample():
    """FedProto Eq. 8 as the paper and its released code compute it: the mean
    squared distance of EACH embedding to its class's global prototype, so
    embeddings symmetric around the prototype still give a positive penalty
    (the class-mean form would give zero)."""
    from unifiedfl.train_baselines import proto_regularizer
    gp = torch.zeros(3, 4)
    gm = torch.tensor([True, True, False])
    # class 0: two embeddings symmetric around the zero prototype
    feats = torch.tensor([[1.0, -2.0, 3.0, 0.5],
                          [-1.0, 2.0, -3.0, -0.5]])
    y = torch.tensor([0, 0])
    # per element: (1 + 4 + 9 + 0.25) / 4 = 3.5625 for each sample
    assert abs(proto_regularizer(feats, y, gp, gm).item() - 3.5625) < 1e-6
    # shifted class mean -> positive penalty
    feats2 = feats + 1.0
    assert proto_regularizer(feats2, y, gp, gm).item() > 0.0
    # class without a global prototype -> ignored (zero, but with grad path)
    y3 = torch.tensor([2, 2])
    reg = proto_regularizer(feats2.requires_grad_(), y3, gp, gm)
    assert reg.item() == 0.0 and reg.requires_grad


def test_film_no_harm_on_proto_wrapped_model():
    """unifiedproto: FiLM at alpha=0 must be identity through the ProtoModel
    wrapper too (hooks fire on backbone blocks inside the wrapper)."""
    from unifiedfl.training.proto import ProtoModel
    torch.manual_seed(1)
    m = ProtoModel(build_model("simplecnn", N_CLASSES), 128, N_CLASSES).eval()
    g = build_graph(m, "simplecnn", DEVICE)
    film = FiLMAdapter(d_model=film_d_model(m, "simplecnn"),
                       model_family="simplecnn")
    gnn = ArchitectureGNN()
    x = torch.randn(2, 3, 28, 28)
    with torch.no_grad():
        ref_logits, ref_feats = m(x), m.features(x)
        node, graph = gnn(g.data)
    film.register_hooks(m, node, g.layer_to_node_idx, graph)
    try:
        with torch.no_grad():
            assert torch.equal(ref_logits, m(x))
            assert torch.equal(ref_feats, m.features(x))
    finally:
        film.remove_hooks()


# ── v3 improvements ───────────────────────────────────────────────────────────

def test_feature_standardization():
    from unifiedfl.models.graph_constructor import _standardize
    x = torch.randn(50, 16) * torch.arange(1, 17).float()
    x[:, 5] = 1.0  # constant dim
    z = _standardize(x)
    assert torch.allclose(z.mean(0), torch.zeros(16), atol=1e-5)
    assert torch.allclose(z[:, 5], torch.zeros(50), atol=1e-5)
    nonconst = [i for i in range(16) if i != 5]
    assert torch.allclose(z[:, nonconst].std(0), torch.ones(15), atol=1e-2)


def test_graph_v3_options(models):
    m = models["resnet18"]
    g_plain = build_graph(m, "resnet18", DEVICE)
    g_v3 = build_graph(m, "resnet18", DEVICE, feat_dim=20, normalize=True,
                       rich_edges=True)
    assert g_v3.data.x.shape == (g_v3.num_nodes, 20)
    assert g_v3.data.edge_index.shape[1] > g_plain.data.edge_index.shape[1]
    assert torch.isfinite(g_v3.data.x).all()
    # normalized: per-dim std <= ~1
    assert g_v3.data.x.std(0).max() < 1.5
    # refresh keeps normalization in sync
    refresh_graph_features(g_v3)
    assert torch.isfinite(g_v3.data.x).all()


def test_alpha_per_block_no_harm_and_indexing(models):
    model = build_model("vgg9", N_CLASSES).eval()
    from unifiedfl.models.zoo import FAMILY_TARGETS
    n_blocks = sum(1 for m in model.modules()
                   if isinstance(m, FAMILY_TARGETS["vgg9"]))
    g = build_graph(model, "vgg9", DEVICE)
    film = FiLMAdapter(d_model=film_d_model(model, "vgg9"),
                       model_family="vgg9", n_alpha=n_blocks)
    assert film.alpha.shape == (n_blocks,)
    gnn = ArchitectureGNN()
    x = torch.randn(2, 3, 28, 28)
    with torch.no_grad():
        ref = model(x)
        node, graph = gnn(g.data)
    film.register_hooks(model, node, g.layer_to_node_idx, graph)
    try:
        with torch.no_grad():
            assert torch.equal(ref, model(x)), "vector alpha=0 must be identity"
        # opening ONE gate changes the output; others stay closed
        with torch.no_grad():
            film.alpha[2] = 0.5
            assert not torch.equal(ref, model(x))
            film.alpha[2] = 0.0
    finally:
        film.remove_hooks()


def test_functional_stats_collect_and_refresh():
    from unifiedfl.models.zoo import FAMILY_TARGETS
    from unifiedfl.training.func_stats import FunctionalStats
    torch.manual_seed(0)
    model = build_model("simplecnn", N_CLASSES)
    g = build_graph(model, "simplecnn", DEVICE, feat_dim=20)
    fs = FunctionalStats()
    fs.register(model, FAMILY_TARGETS["simplecnn"])
    try:
        x = torch.randn(4, 3, 28, 28)
        y = torch.randint(0, N_CLASSES, (4,))
        loss = F.cross_entropy(model(x), y)
        loss.backward()
    finally:
        fs.remove()
    block_names = [n for n, m in model.named_modules()
                   if isinstance(m, FAMILY_TARGETS["simplecnn"])]
    for n in block_names:
        s = fs.get(n)
        assert s is not None and s["act_std"] != 0.0 and s["grad_rms"] != 0.0
    refresh_graph_features(g, fs)
    idx = g.layer_to_node_idx[block_names[0]]
    assert g.data.x[idx, 16:19].abs().sum() > 0


def test_batches_per_round_step_budget():
    from unifiedfl.training.trainer import (FederatedClient, TrainConfig,
                                               train_round)
    from unifiedfl.data.pathmnist import ImageClsDataset
    torch.manual_seed(0)
    imgs = (np.random.rand(40, 28, 28, 3) * 255).astype(np.uint8)
    labs = np.random.randint(0, N_CLASSES, 40)
    mean = np.zeros(3, dtype=np.float32) + 0.5
    std = np.ones(3, dtype=np.float32)
    ds = ImageClsDataset(imgs, labs, mean, std)
    client = FederatedClient(0, "simplecnn", build_model("simplecnn", N_CLASSES),
                             torch.device("cpu"), ds, ds, 40)
    cfg = TrainConfig(batches_per_round=7, batch_size=16, num_workers=0)
    stats = train_round(client, cfg, 1)
    assert stats["steps"] == 7  # 40/16 = 3 batches/epoch, so this must cycle


def test_proto_distance_inference():
    from unifiedfl.training.common import evaluate_proto_probs
    from unifiedfl.training.trainer import FederatedClient, TrainConfig
    from unifiedfl.training.proto import ProtoModel
    from unifiedfl.data.pathmnist import ImageClsDataset
    torch.manual_seed(0)
    model = ProtoModel(build_model("simplecnn", N_CLASSES), 8, N_CLASSES)
    imgs = (np.random.rand(6, 28, 28, 3) * 255).astype(np.uint8)
    labs = np.random.randint(0, N_CLASSES, 6)
    ds = ImageClsDataset(imgs, labs, np.full(3, 0.5, np.float32),
                         np.ones(3, np.float32))
    client = FederatedClient(0, "simplecnn", model, torch.device("cpu"),
                             ds, ds, 6)
    protos = torch.randn(N_CLASSES, 8)
    mask = torch.ones(N_CLASSES, dtype=torch.bool)
    mask[3] = False
    out = evaluate_proto_probs(client, ds, TrainConfig(num_workers=0),
                               protos, mask)
    assert out["probs"].shape == (6, N_CLASSES)
    assert np.allclose(out["probs"].sum(1), 1.0, atol=1e-5)
    assert (out["probs"][:, 3] < 1e-6).all()  # masked class never predicted


def test_dataflow_topology_captures_skips():
    """fx-traced dataflow must contain real merge structure the chain lacks."""
    from unifiedfl.models.graph_constructor import dataflow_edges
    torch.manual_seed(0)
    # ResNet: after a strided BasicBlock, the next conv must receive BOTH the
    # main path (bn2) and the shortcut (down.1)
    r = build_model("resnet18", N_CLASSES)
    e = dataflow_edges(r, set(build_graph(r, "r", DEVICE).layer_to_node_idx))
    assert ("blocks.2.bn2", "blocks.3.conv1") in e
    assert ("blocks.2.down.1", "blocks.3.conv1") in e
    # ViT: ln2 consumes the residual add -> edges from BOTH attn and the
    # pre-attention stream (patch_embed)
    v = build_model("vit_tiny", N_CLASSES)
    ev = dataflow_edges(v, set(build_graph(v, "v", DEVICE).layer_to_node_idx))
    assert ("blocks.0.attn", "blocks.0.ln2") in ev
    assert ("patch_embed", "blocks.0.ln2") in ev


def test_dataflow_graph_builds_all_families(models):
    for f, m in models.items():
        g = build_graph(m, f, DEVICE, topology="dataflow")
        assert g.data.edge_attr is not None
        assert g.data.edge_attr.shape == (g.data.edge_index.shape[1], 3)
        # every FiLM block node connected beyond its self-loop (containment)
        from unifiedfl.models.zoo import FAMILY_TARGETS
        for name, mod in m.named_modules():
            if isinstance(mod, FAMILY_TARGETS[f]):
                i = g.layer_to_node_idx[name]
                nbrs = g.data.edge_index[1][g.data.edge_index[0] == i]
                assert (nbrs != i).any(), f"{f}:{name} isolated"


def test_gat_with_typed_edges(models):
    m = models["simplecnn"]
    g = build_graph(m, "simplecnn", DEVICE, topology="dataflow")
    gnn = ArchitectureGNN(edge_dim=3)
    node, graph = gnn(g.data)
    assert node.shape == (g.num_nodes, 64) and torch.isfinite(node).all()
