"""v2pj and v2pj_ng checks (5 Nov 2026), on a cnn_ap proxy: with the adapter at 0 the client gives the logits of its v2p twin
(the same run without the adapter) exactly; the GNN reads the same input tensors as in v2p and v2pa; a set adapter adds
A LN(z) + b with z the proxy's pooled features; in training the client's loss reaches the proxy through the adapter only (no
gradient with the adapter at 0, none through the GNN) and the proxy's own loss reuses the same training pass; with the gates
frozen at 0 (v2pj_ng) an optimizer step leaves them at 0 and the GNN cannot move the prediction.

Run: python tests/check_proxy_joint.py   (PYTHONPATH=.)
"""
import torch
import torch.nn.functional as F

from unifiedfl.models.model_graph import (N_STATIC, N_STATS, GraphProbe, ModelGraphGNN, PortFiLM, ProxyBridge,
                                          build_block_graph, graph_embeddings, join_graphs)
from unifiedfl.models.zoo import build_model


class Client:
    pass


def client(family: str, adapter: bool, joint: bool, K: int = 5, img: int = 28):
    torch.manual_seed(0)
    dev = torch.device("cpu")
    c = Client()
    c.model = build_model(family, K, in_ch=3, img=img)
    g = build_block_graph(c.model, family, dev, 3, img, K, topology="hub")
    c.film = PortFiLM(g, port="evidence", evidence=True, readout=True)
    c.probe = GraphProbe(g, c.model)
    net = build_model("cnn_ap", K, in_ch=3, img=img)
    c.bridge = ProxyBridge(net, build_block_graph(net, "cnn_ap", dev, 3, img, K, topology="hub"))
    c.graph = join_graphs(g, c.bridge.graph)
    if joint:
        c.bridge.enable_joint()
    if adapter:
        c.film.enable_proxy_adapter(net.feat_dim if joint else c.bridge.graph.widths[-1])
    c.gnn = ModelGraphGNN(N_STATIC + 1 + N_STATS + K + 1, code_dim=2 * (16 + K), n_classes=K)
    seen = []                                                 # the GNN's input tensors, per call
    fwd = c.gnn.forward
    c.gnn.forward = lambda d, f=fwd: (seen.append(d.x.detach().clone()), f(d))[1]
    c.seen = seen
    return c


def logits(c, x, update=False, train=False):
    node, graph = graph_embeddings(c, x, update=update)
    c.film.register_hooks(c.model, node, c.graph.layer_to_node_idx, graph)
    try:
        if train and c.bridge.joint:                          # as the trainer does
            c.film._proxy_feats = c.bridge.joint_forward(x)
        out = c.model(x)
    finally:
        c.film.remove_hooks()
    return out, graph


def set_gates(*cs):
    for cl in cs:
        cl.model.eval(), cl.gnn.eval(), cl.bridge.net.eval()
        with torch.no_grad():                                 # nonzero gates, as after training
            cl.film.fuse_w.fill_(0.3)
            cl.film.alpha.fill_(0.2)


for fam in ("cnn_b", "unet", "mlp_c"):
    x, y = torch.randn(8, 3, 28, 28), torch.randint(0, 5, (8,))
    twin, pa, pj = client(fam, False, False), client(fam, True, False), client(fam, True, True)
    for a, b in ((twin, pj), (twin, pa)):
        assert all(torch.equal(p, q) for p, q in zip(a.gnn.parameters(), b.gnn.parameters())), f"{fam}: GNN start differs"
        assert all(torch.equal(p, q) for p, q in zip(a.bridge.net.parameters(), b.bridge.net.parameters())), f"{fam}: proxy start differs"
    set_gates(twin, pa, pj)
    with torch.no_grad():
        a, _ = logits(twin, x)
        b, _ = logits(pj, x)
        logits(pa, x)
    assert torch.equal(a, b), f"{fam}: v2pj with the adapter at 0 is not its v2p twin ({(a - b).abs().max():.3g})"
    assert torch.equal(twin.seen[-1], pj.seen[-1]) and torch.equal(twin.seen[-1], pa.seen[-1]), f"{fam}: the GNN's inputs differ"
    # a set adapter adds A LN(z) + b, z = the proxy's pooled features (eval mode)
    with torch.no_grad():
        pj.film.adapter_w.normal_(0, .1)
        pj.film.adapter_b.fill_(.05)
        b2, _ = logits(pj, x)
        z = pj.bridge.net.forward_features(x)
        want = F.linear(F.layer_norm(z, z.shape[-1:]), pj.film.adapter_w, pj.film.adapter_b)
    assert z.shape == (8, 128), z.shape
    assert torch.allclose(b2 - a, want, atol=1e-5), f"{fam}: the logits do not move by A LN(pooled) + b"
    assert torch.equal(pj.seen[-1], twin.seen[-1]), f"{fam}: a set adapter changed the GNN's inputs"
    # training pass: the client's loss reaches the proxy through the adapter only
    for cl in (pj,):
        cl.model.train(), cl.gnn.train(), cl.bridge.net.train()
    out, graph = logits(pj, x, update=True, train=True)
    F.cross_entropy(out, y).backward(retain_graph=True)
    g_adapter = sum(float(q.grad.abs().sum()) for q in pj.bridge.net.parameters() if q.grad is not None)
    assert g_adapter > 0, f"{fam}: the client's loss does not reach the proxy"
    own = pj.bridge.loss(x, y)                                # reuses the training pass
    assert pj.bridge._train_logits is None, f"{fam}: the proxy's training logits were not consumed"
    pj.bridge.net.zero_grad()
    F.cross_entropy(graph, y).backward()                      # the GNN's prediction: no path into the proxy
    g_gnn = sum(float(q.grad.abs().sum()) for q in pj.bridge.net.parameters() if q.grad is not None)
    assert g_gnn == 0.0, f"{fam}: the GNN's prediction reached the proxy ({g_gnn:.3g})"
    with torch.no_grad():                                     # the adapter at 0: no gradient into the proxy from the client's loss
        pj.film.adapter_w.zero_()
        pj.film.adapter_b.zero_()
    pj.bridge.net.zero_grad()
    out, _ = logits(pj, x, update=False, train=True)
    pj.bridge._train_logits = None
    F.cross_entropy(out, y).backward()
    g0 = sum(float(q.grad.abs().sum()) for q in pj.bridge.net.parameters() if q.grad is not None)
    assert g0 == 0.0, f"{fam}: with the adapter at 0 the client's loss still reaches the proxy ({g0:.3g})"
    with torch.no_grad():
        logits(pj, torch.randn(3, 3, 28, 28))                 # the next batch, another size
    print(f"OK {fam}: adapter=0 equals the v2p twin; GNN inputs equal v2p and v2pa; A LN(pooled)+b; client loss -> proxy "
          f"{g_adapter:.3g} via the adapter only (0 via the GNN, 0 with A=0); own loss {float(own):.3f} on the same pass")

    # v2pj_ng: gates frozen at 0; a step keeps them at 0 and the GNN cannot move the prediction
    ng = client(fam, True, True)
    ng.film.alpha.requires_grad_(False)
    ng.film.fuse_w.requires_grad_(False)
    with torch.no_grad():
        ng.film.adapter_w.normal_(0, .1)
    opt = torch.optim.AdamW([p for p in list(ng.film.parameters()) + list(ng.gnn.parameters()) + list(ng.model.parameters())
                             + list(ng.bridge.net.parameters())], lr=1e-2, weight_decay=0.01)
    ng.model.train(), ng.gnn.train(), ng.bridge.net.train()
    out, graph = logits(ng, x, update=True, train=True)
    (F.cross_entropy(out, y) + ng.film.aux_loss(y) + ng.bridge.loss(x, y)).backward()
    opt.step()
    assert float(ng.film.alpha.abs().sum()) == 0.0 and float(ng.film.fuse_w) == 0.0, f"{fam}: v2pj_ng's gates moved"
    ng.model.eval(), ng.gnn.eval(), ng.bridge.net.eval()
    with torch.no_grad():
        a, _ = logits(ng, x)
        fwd = ng.gnn.forward                                  # the GNN's outputs replaced by noise
        ng.gnn.forward = lambda d, f=fwd: tuple(torch.randn_like(t) for t in f(d))
        b, _ = logits(ng, x)
        ng.gnn.forward = fwd
    assert torch.equal(a, b), f"{fam}: in v2pj_ng the GNN still moves the prediction"
    print(f"OK {fam}: v2pj_ng's gates stay 0 after a step; the GNN's outputs do not reach the prediction")
print("all checks passed")
