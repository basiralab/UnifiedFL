"""v2f check: the auxiliary losses reach the backbone only with --align (the prototype pull through
the GNN held fixed), and the alignment pass leaves the GNN's gradient unchanged.

Run: python tests/check_v2f_grad.py
"""
import torch

from unifiedfl.models.model_graph import (N_STATIC, N_STATS, GraphProbe, ModelGraphGNN, PortFiLM,
                                          build_block_graph, graph_embeddings)
from unifiedfl.models.zoo import build_model


class Client:
    pass


def grads(align: bool, family: str):
    torch.manual_seed(0)
    K, dev = 4, torch.device("cpu")
    c = Client()
    c.model = build_model(family, K, in_ch=3, img=28)
    c.graph = build_block_graph(c.model, family, dev, 3, 28, K, topology="hub")
    c.film = PortFiLM(c.graph, port="evidence", evidence=True, readout=True, protos=True, align=align)
    c.probe = GraphProbe(c.graph, c.model)
    c.gnn = ModelGraphGNN(N_STATIC + N_STATS + K + 1, code_dim=2 * (16 + K), n_classes=K, protos=True)
    c.gnn.protos.copy_(torch.randn(K, 64))                 # prototypes as after a server round
    x, y = torch.randn(8, 3, 28, 28), torch.randint(0, K, (8,))
    graph_embeddings(c, x, update=True)
    c.film.aux_loss(y).backward()
    bb = sum(float(p.grad.abs().sum()) for n, p in c.model.named_parameters() if p.grad is not None)
    gnn = sum(float(p.grad.abs().sum()) for p in c.gnn.parameters() if p.grad is not None)
    return bb, gnn


for fam in ("cnn_a", "unet", "mlp_c"):
    (b0, g0), (b1, g1) = grads(False, fam), grads(True, fam)
    assert b0 == 0.0, f"{fam}: backbone gets gradient without --align"
    assert b1 > 0.0, f"{fam}: no backbone gradient with --align"
    assert abs(g0 - g1) < 1e-4 * max(g0, 1e-12), f"{fam}: alignment changed the GNN gradient {g0} vs {g1}"
    print(f"OK {fam}: backbone |grad| {b0:.3g} -> {b1:.3g}, GNN |grad| {g0:.5g} = {g1:.5g}")
