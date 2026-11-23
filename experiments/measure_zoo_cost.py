"""Training cost of the zoo members, for pricing the zoo3 (ViT) cohort runs (8 Nov 2026).

Per family of zoo1 and zoo3 at 32 and 64 px (3 channels, --classes classes):
  flops       training FLOPs per image: forward + backward of the backbone with a cross-entropy loss
              (torch.utils.flop_counter; attention through the math SDPA backend, the MHA fast path off, so the counter
              sees every matmul; the default CPU attention kernel is invisible to it)
  ms          CPU time of one forward + backward at batch 64, median of --reps after 2 warm-up passes, threads from
              OMP_NUM_THREADS; (family, size) in QUARTER is timed at batch 16 and scaled x4 (activations too big here)
  ufl_flops   the same for one UnifiedFL training step of a client built as train_nmi builds the v2pg client (block graph,
  ufl_ms      evidence port, read-out, proxy cnn_a, proxy fusion): probe passes of both networks, GNN, forward, the three
              losses, backward, gradient clipping and the AdamW step (the FLOPs count matmuls and convolutions only)
  eval_flops  one evaluation batch of that client: probe passes, GNN and forward, no grad
  eval_ms
Ratios to cnn_a and to the mean over zoo1 are printed; everything goes to --out as json.

Run: OMP_NUM_THREADS=2 python experiments/measure_zoo_cost.py --out runs/zoo_cost.json
"""
import argparse
import json
import statistics
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from unifiedfl.models.dynamic_graph import N_STATS, dynamic_embeddings
from unifiedfl.models.model_graph import (N_STATIC, GraphProbe, ModelGraphGNN, PortFiLM, ProxyBridge, build_block_graph,
                                          join_graphs)
from unifiedfl.models.zoo import ZOOS, build_model, count_params
from unifiedfl.training.trainer import FederatedClient

CPU = torch.device("cpu")
QUARTER = {("unet", 64)}         # about 1 GB of activations at batch 64


def flops(fn) -> float:
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as fc:
            fn()
    finally:
        torch.backends.mha.set_fastpath_enabled(True)
    return float(fc.get_total_flops())


def timed(fn, reps: int) -> float:
    for _ in range(2):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1000.0


def ufl_client(fam: str, img: int, K: int) -> FederatedClient:
    """The v2pg client of train_nmi.main (--graph v2 --evidence --readout --film-port evidence --proxy --proxy-fusion)."""
    model = build_model(fam, K, in_ch=3, img=img)
    c = FederatedClient(client_id=0, family=fam, model=model, device=CPU, train_ds=None, val_ds=None, n_train=0)
    c.graph = build_block_graph(model, fam, CPU, 3, img, K, topology="hub")
    c.film = PortFiLM(c.graph, port="evidence", rank=16, hidden=64, evidence=True, readout=True, seed=0, proxy_fusion=True)
    c.probe = GraphProbe(c.graph, model)
    net = build_model("cnn_a", K, in_ch=3, img=img)
    c.bridge = ProxyBridge(net, build_block_graph(net, "cnn_a", CPU, 3, img, K, topology="hub"))
    c.graph = join_graphs(c.graph, c.bridge.graph)
    c.gnn = ModelGraphGNN(in_channels=N_STATIC + 1 + N_STATS + K + 1, hidden=64, layers=4, code_dim=2 * (16 + K), n_classes=K)
    return c


def measure(fam: str, img: int, K: int, reps: int) -> dict:
    B = 16 if (fam, img) in QUARTER else 64
    scale = 64 // B
    torch.manual_seed(0)
    x, y = torch.randn(B, 3, img, img), torch.randint(0, K, (B,))
    model = build_model(fam, K, in_ch=3, img=img).train()

    def fwd_bwd():
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y).backward()

    r = {"family": fam, "img": img, "params": count_params(model), "batch_timed": B,
         "flops": flops(fwd_bwd) / B, "ms": timed(fwd_bwd, reps) * scale}
    del model

    c = ufl_client(fam, img, K)
    params = (list(c.model.parameters()) + list(c.gnn.parameters()) + list(c.film.parameters())
              + list(c.bridge.net.parameters()))
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
    c.film.register_hooks(c.model, None, c.graph.layer_to_node_idx, None)

    def step():                                    # trainer.train_round's per-batch body
        c.model.train(), c.gnn.train(), c.bridge.net.train()
        opt.zero_grad()
        node, graph = dynamic_embeddings(c, x, update=True)
        c.film.update_embeddings(node, graph)
        loss = F.cross_entropy(c.model(x), y) + c.film.aux_loss(y) + c.bridge.loss(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    @torch.no_grad()
    def evaluate():                                # trainer.evaluate_probs' per-batch body
        c.model.eval(), c.gnn.eval()
        node, graph = dynamic_embeddings(c, x, update=False)
        c.film.update_embeddings(node, graph)
        c.model(x)

    r.update(ufl_flops=flops(step) / B, ufl_ms=timed(step, reps) * scale, graph_nodes=c.graph.num_nodes,
             eval_flops=flops(evaluate) / B, eval_ms=timed(evaluate, reps) * scale)
    c.film.remove_hooks()
    return r


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--classes", type=int, default=10)
    p.add_argument("--sizes", default="32,64")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--families", default="", help="dry run on these families only (no ratios)")
    a = p.parse_args()
    old, new = ZOOS["zoo1"].split(","), ZOOS["zoo3"].split(",")
    fams = list(dict.fromkeys(old + new))
    if a.families:
        for img in (int(s) for s in a.sizes.split(",")):
            for fam in a.families.split(","):
                print(json.dumps(measure(fam, img, a.classes, a.reps)), flush=True)
        return
    res = {}
    for img in (int(s) for s in a.sizes.split(",")):
        rows = {}
        for fam in fams:
            rows[fam] = measure(fam, img, a.classes, a.reps)
            print(json.dumps(rows[fam]), flush=True)
        res[img] = rows
        keys = ("flops", "ms", "ufl_flops", "ufl_ms", "eval_flops", "eval_ms")
        mean = {k: statistics.mean(rows[f][k] for f in old) for k in keys}
        print(f"\n{img} px, {a.classes} classes: training FLOPs/image (fwd+bwd), CPU ms at batch 64; ratios to cnn_a | zoo1 mean")
        print(f"{'family':8s} {'params':>8s} {'GFLOP':>7s} {'/cnn_a':>6s} {'/zoo1':>6s} {'ms':>7s} {'/cnn_a':>6s} {'/zoo1':>6s}"
              f" {'UFL ms':>7s} {'/cnn_a':>6s} {'/zoo1':>6s} {'eval ms':>7s}")
        for fam in fams:
            q = rows[fam]
            print(f"{fam:8s} {q['params'] / 1e6:7.3f}M {q['flops'] / 1e9:7.3f} {q['flops'] / rows['cnn_a']['flops']:6.2f} "
                  f"{q['flops'] / mean['flops']:6.2f} {q['ms']:7.1f} {q['ms'] / rows['cnn_a']['ms']:6.2f} "
                  f"{q['ms'] / mean['ms']:6.2f} {q['ufl_ms']:7.1f} {q['ufl_ms'] / rows['cnn_a']['ufl_ms']:6.2f} "
                  f"{q['ufl_ms'] / mean['ufl_ms']:6.2f} {q['eval_ms']:7.1f}")
        for k in keys:
            s_old, s_new = sum(rows[f][k] for f in old), sum(rows[f][k] for f in new)
            print(f"zoo3 / zoo1, sum over the 10 members of {k}: {s_new / s_old:.3f}")
        # a UnifiedFL round, per training image of a client: one step, plus validation on half as many images (3-fold CV)
        # twice (train_round's and --select-after-sync's); equal shard sizes across architectures
        rnd = lambda fams, a, b: sum(rows[f][a] + rows[f][b] for f in fams)
        print(f"UnifiedFL round, zoo3 / zoo1: CPU time {rnd(new, 'ufl_ms', 'eval_ms') / rnd(old, 'ufl_ms', 'eval_ms'):.3f}, "
              f"FLOPs {rnd(new, 'ufl_flops', 'eval_flops') / rnd(old, 'ufl_flops', 'eval_flops'):.3f}", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
