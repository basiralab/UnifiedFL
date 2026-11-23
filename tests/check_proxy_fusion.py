"""v2pg and v2pa checks (5 Nov 2026): with fuse_p at 0 the fused client gives v2p's logits exactly; with fuse_p = c the logits move by exactly
c times the proxy's logits; the training loss reaches fuse_p but not the proxy through the fused path (the proxy learns only from its
own loss); the probe pass never sees the proxy's logits of another batch.

Run: python tests/check_proxy_fusion.py
"""
import torch
import torch.nn.functional as F

from unifiedfl.models.model_graph import (N_STATIC, N_STATS, GraphProbe, ModelGraphGNN, PortFiLM, ProxyBridge,
                                          build_block_graph, graph_embeddings, join_graphs)
from unifiedfl.models.zoo import build_model


class Client:
    pass


def client(family: str, fusion: bool, K: int = 5, img: int = 28, adapter: bool = False):
    torch.manual_seed(0)
    dev = torch.device("cpu")
    c = Client()
    c.model = build_model(family, K, in_ch=3, img=img)
    g = build_block_graph(c.model, family, dev, 3, img, K, topology="hub")
    c.film = PortFiLM(g, port="evidence", evidence=True, readout=True, proxy_fusion=fusion)
    c.probe = GraphProbe(g, c.model)
    net = build_model("cnn_a", K, in_ch=3, img=img)
    c.bridge = ProxyBridge(net, build_block_graph(net, "cnn_a", dev, 3, img, K, topology="hub"))
    c.graph = join_graphs(g, c.bridge.graph)
    if adapter:
        c.film.enable_proxy_adapter(c.bridge.graph.widths[-1])
    c.gnn = ModelGraphGNN(N_STATIC + 1 + N_STATS + K + 1, code_dim=2 * (16 + K), n_classes=K)
    return c


def logits(c, x, update=False):
    node, graph = graph_embeddings(c, x, update=update)
    c.film.register_hooks(c.model, node, c.graph.layer_to_node_idx, graph)
    try:
        out = c.model(x)
    finally:
        c.film.remove_hooks()
    return out


for fam in ("cnn_b", "unet", "mlp_c"):
    x, y = torch.randn(8, 3, 28, 28), torch.randint(0, 5, (8,))
    base, fused = client(fam, False), client(fam, True)
    for cl in (base, fused):
        cl.model.eval(), cl.gnn.eval()
        with torch.no_grad():                               # a nonzero GNN read-out gate, as after training
            cl.film.fuse_w.fill_(0.3)
            cl.film.alpha.fill_(0.2)
    with torch.no_grad():
        a, b = logits(base, x), logits(fused, x)
    assert torch.equal(a, b), f"{fam}: fuse_p = 0 does not reproduce v2p ({(a - b).abs().max():.3g})"
    with torch.no_grad():
        fused.film.fuse_p.fill_(0.7)
        b2 = logits(fused, x)
        p = fused.bridge.net.eval()(x)
    assert torch.allclose(b2 - b, 0.7 * p, atol=1e-5), f"{fam}: the fused logits do not move by fuse_p * proxy logits"
    # training pass: the gate learns, the proxy gets no gradient from the fused loss
    fused.model.train(), fused.gnn.train()
    out = logits(fused, x, update=True)
    F.cross_entropy(out, y).backward()
    gp = fused.film.fuse_p.grad
    proxy_grad = sum(float(q.grad.abs().sum()) for q in fused.bridge.net.parameters() if q.grad is not None)
    assert gp is not None and float(gp.abs()) > 0, f"{fam}: no gradient on fuse_p"
    assert proxy_grad == 0.0, f"{fam}: the fused loss reached the proxy ({proxy_grad:.3g})"
    # the probe pass of the next batch (other size) runs with the fusion off
    x3 = torch.randn(3, 3, 28, 28)
    with torch.no_grad():
        logits(fused, x3)
    print(f"OK {fam}: fuse_p=0 equals v2p; fuse_p=0.7 adds 0.7 x proxy logits; d loss/d fuse_p {float(gp):+.4f}; proxy grad 0")

    # v2pa: the adapter at 0 is v2p; a set adapter adds A LN(z) + b; the loss reaches A, not the proxy; the GNN's weights start equal
    base, ad = client(fam, False), client(fam, False, adapter=True)
    assert all(torch.equal(p, q) for p, q in zip(base.gnn.parameters(), ad.gnn.parameters())), f"{fam}: the adapter changed the initialization"
    assert all(torch.equal(p, q) for p, q in zip(base.model.parameters(), ad.model.parameters())), f"{fam}: the adapter changed the backbone's start"
    for cl in (base, ad):
        cl.model.eval(), cl.gnn.eval()
        with torch.no_grad():
            cl.film.fuse_w.fill_(0.3)
            cl.film.alpha.fill_(0.2)
    with torch.no_grad():
        a, b = logits(base, x), logits(ad, x)
    assert torch.equal(a, b), f"{fam}: adapter = 0 does not reproduce v2p ({(a - b).abs().max():.3g})"
    with torch.no_grad():
        ad.film.adapter_w.normal_(0, .1)
        ad.film.adapter_b.fill_(.05)
        b2 = logits(ad, x)
        z = ad.bridge.last_feats
        want = F.linear(F.layer_norm(z, z.shape[-1:]), ad.film.adapter_w, ad.film.adapter_b)
    assert ad.bridge.last_feats.shape == (8, ad.bridge.graph.widths[-1]), ad.bridge.last_feats.shape
    assert torch.allclose(b2 - b, want, atol=1e-5), f"{fam}: the logits do not move by A LN(z) + b"
    ad.model.train(), ad.gnn.train()
    out = logits(ad, x, update=True)
    F.cross_entropy(out, y).backward()
    ga = float(ad.film.adapter_w.grad.abs().sum())
    proxy_grad = sum(float(q.grad.abs().sum()) for q in ad.bridge.net.parameters() if q.grad is not None)
    assert ga > 0, f"{fam}: no gradient on the adapter"
    assert proxy_grad == 0.0, f"{fam}: the adapter's loss reached the proxy ({proxy_grad:.3g})"
    with torch.no_grad():
        logits(ad, x3)
    print(f"OK {fam}: adapter=0 equals v2p; set adapter adds A LN(z)+b (width {ad.bridge.graph.widths[-1]}); |dL/dA| {ga:.3g}; proxy grad 0")
print("all checks passed")
