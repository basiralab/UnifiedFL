"""UnifiedFL (NMI): graph-based unified federation with two-stage dynamic clustering.

Every client keeps its own backbone (any architecture) and data. Its backbone is
represented as a block-level architecture graph; a shared 3-layer GAT (phi) reads
the graph, and a private FiLM adapter turns the node embeddings into a scale and
shift for each block (h <- h + alpha (gamma * h + beta), alpha starts at 0). The
backbone, the FiLM adapter and the client's copy of phi train locally; only phi is
ever sent to the server.

Methods
  local     individual training, no GNN / FiLM (Indiv)
  nofed     GNN + FiLM, phi never shared (GL ablation: isolates the sharing)
  fedavg    phi averaged over all clients every round (GFL, "vanilla")
  twostage  UnifiedFL two-stage schedule: sample-weighted average of phi inside each
            cluster every t_ic rounds, across all clients every t_bc rounds after a
            warm-up of t_init rounds; clusters from --cluster-by:
              update   Ward + silhouette on the directions of the clients' GNN updates
                       since the last re-clustering, recomputed every t_update rounds;
                       starts from one cluster, so no architecture prior enters
              params   Ward + silhouette on ||phi_i - phi_j||, recomputed every t_update,
                       starting from the static clusters (pilot; "dynamic" is its alias)
              static   Ward + silhouette on topology descriptors, fixed (architecture)
              random   update's cluster sizes, random membership (control)
              single   one cluster (same schedule, no grouping)
              domain   fixed groups from the split's client_domain (multi-domain; add a huge --t-bc to stay inside them)
--graph v2 (models/model_graph.py) replaces the graph and the GNN: block-level nodes plus input
and output nodes, data-flow edges both ways and an output hub (--graph-topo hub | flow | none),
class probabilities on the graph (--evidence adds per-block read-outs), a residual GATv2 phi that
emits the FiLM code itself (--film-port fixed: the client owns only a fixed random port), and with
--readout a GNN prediction added to the logits through a private gate.
--proxy-fusion (v2pg) also adds the shared proxy's class logits through a second private gate, 0 at start;
--proxy-adapter (v2pa) adds a private linear map, 0 at start, of the proxy's last-block features.
--proxy-joint (v2pj, with --proxy-adapter and --proxy-family cnn_ap) feeds that map the proxy's pooled features with grad,
so the client's loss also trains the proxy through it, as FedMRL trains its shared network; --gnn-off (v2pj_ng, the
FedMRL-style control) keeps the FiLM gates and the GNN's prediction gate at 0, so the GNN never reaches a prediction.
--protos (v2e) adds class prototypes of the GNN's output node, averaged by the server over the clients
that share phi; --align (v2f) also sends the pull towards them through phi, held fixed, into the class
probabilities of the graph, so the private backbone learns where the federation puts each class.
--late i,j,... (transfer test) keeps those clients out of the federation; afterwards they train alone
for --late-rounds, starting from the federation's phi and prototypes or from the untrained phi; with
--proxy also from the federation's shared network or the untrained one (and a third start, shared_gnn:
the federation's phi with the untrained shared network).
--freeze-gnn keeps phi at its shared random initialization (is a trained GNN needed?).
After training, the val-selected snapshot of every conditioned client is evaluated
under interventions: FiLM off, zero node embeddings, the global phi, the phi of
the most distant client (does the shared GNN carry client-specific information?),
and, with dynamic node features, every sample's activation profile replaced by the
running mean (dyn_mean) or by another sample's profile (dyn_shuffle): does the
per-sample signal matter? --interventions-only reruns these tests on a finished run.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from unifiedfl.data.medmnist_kfold import load_federated_kfold
from unifiedfl.evaluation.metrics import classification_metrics
from sklearn.metrics import adjusted_rand_score

from unifiedfl.federation.clustering import (labels_of, random_like, topology_descriptor, update_clusters,
                                             ward_silhouette)
from unifiedfl.models.dynamic_graph import N_STATS, DynamicProbe
from unifiedfl.models.film_adapter import FiLMAdapter
from unifiedfl.models.gnn import ArchitectureGNN
from unifiedfl.models.graph_constructor import build_graph
from unifiedfl.models.model_graph import (N_STATIC, GraphProbe, ModelGraphGNN, PortFiLM, ProxyBridge, build_block_graph,
                                          join_graphs, share_protos)
from unifiedfl.models.zoo import FAMILY_TARGETS, ZOOS, build_model, count_params, film_d_model
from unifiedfl.training.common import final_evaluation, load_snapshot, own_class_eval, save_snapshot
from unifiedfl.training.trainer import FederatedClient, TrainConfig, evaluate_probs, train_round


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", required=True, help="MedMNIST-style .npz")
    p.add_argument("--splits", required=True, help="split file from data/medmnist_kfold.py")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--split-kind", choices=["noniid", "iid"], default="noniid")
    p.add_argument("--zoo", default="zoo1", help="zoo1 | zoo2 | comma-separated families")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--method", choices=["local", "nofed", "fedavg", "twostage"], default="twostage")
    p.add_argument("--cluster-by", choices=["update", "params", "dynamic", "static", "random", "single", "domain"],
                   default="update")
    p.add_argument("--t-ic", type=int, default=5)
    p.add_argument("--t-bc", type=int, default=20)
    p.add_argument("--t-init", type=int, default=30)
    p.add_argument("--t-update", type=int, default=20)
    p.add_argument("--max-clusters", type=int, default=0, help="0 = up to m-1")
    p.add_argument("--freeze-gnn", action="store_true")
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr-backbone", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--lr-gnn", type=float, default=1e-3)
    p.add_argument("--lr-film", type=float, default=1e-3)
    p.add_argument("--lr-alpha", type=float, default=0.01)
    p.add_argument("--wd-cond", type=float, default=0.0,
                   help="weight decay on GAT/FiLM/gates; 0 because decay suppressed the gates (GFL)")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--refresh-every", type=int, default=100, help="graph-feature refresh period (batches)")
    p.add_argument("--graph", choices=["v1", "v2"], default="v1", help="v2 = models/model_graph.py")
    p.add_argument("--graph-topo", choices=["chain", "rich", "dataflow", "hub", "flow", "none"], default=None,
                   help="v1: chain (default) | rich | dataflow; v2: hub (default) | flow; "
                        "none = self-loops only (is the graph needed?)")
    p.add_argument("--gnn-hidden", type=int, default=64, help="v2")
    p.add_argument("--gnn-layers", type=int, default=4, help="v2")
    p.add_argument("--film-port", choices=["fixed", "linear", "evidence", "mlp"], default="fixed", help="v2")
    p.add_argument("--port-rank", type=int, default=16, help="v2")
    p.add_argument("--evidence", action="store_true", help="v2: per-block class read-outs on the graph")
    p.add_argument("--readout", action="store_true", help="v2: GNN prediction added to the logits")
    p.add_argument("--readout-weight", type=float, default=0.5, help="v2: weight of the GNN prediction's loss")
    p.add_argument("--protos", action="store_true",
                   help="v2e: class prototypes of the GNN's output node, averaged by the server (needs --readout)")
    p.add_argument("--proto-weight", type=float, default=0.5, help="v2e: weight of the pull towards the prototype")
    p.add_argument("--align", action="store_true",
                   help="v2f: the prototype pull also reaches the backbone, through the GNN held fixed (needs --protos)")
    p.add_argument("--align-weight", type=float, default=0.5, help="v2f: weight of that pull")
    p.add_argument("--proxy", action="store_true",
                   help="v2p: a small averaged network on every client; the GNN reads both networks (join_graphs)")
    p.add_argument("--proxy-family", default="cnn_a", help="v2p: architecture of that network")
    p.add_argument("--proxy-fusion", action="store_true",
                   help="v2pg: the proxy's class logits (detached) added to the client's logits through a private "
                        "scalar gate, 0 at start (needs --proxy and --readout)")
    p.add_argument("--proxy-adapter", action="store_true",
                   help="v2pa: the proxy's last-block channel means (detached, layer-normed) added to the client's logits "
                        "through a private linear map, 0 at start (needs --proxy and --readout)")
    p.add_argument("--proxy-joint", action="store_true",
                   help="v2pj: the adapter reads the proxy's pooled features with grad, so the client's loss also trains the "
                        "proxy through it (needs --proxy-adapter and --proxy-family cnn_ap)")
    p.add_argument("--gnn-off", action="store_true",
                   help="v2pj_ng: the FiLM gates and the GNN's prediction gate stay at 0 and are not trained (needs --graph v2)")
    p.add_argument("--no-cond", action="store_true",
                   help="control (v2pg_nocond): the FiLM gates stay at their 0 start and are not trained, so the GNN never changes "
                        "a layer; its class scores still reach the prediction (needs a conditioned --graph v2 run)")
    p.add_argument("--static-code", action="store_true",
                   help="control (v2pg_staticcode): every node's per-sample statistics are replaced by their running mean (0 after "
                        "standardization) in training and evaluation, the proxy's nodes included; the class features stay per "
                        "sample (needs a conditioned --graph v2 run)")
    p.add_argument("--own-class-eval", default="", help="no training: evaluate this finished run's fed_best snapshots on "
                                                       "the clients' own tests, also masked to their classes")
    p.add_argument("--own-class-snapshot", default="fed_best", choices=["fed_best", "fed_final"],
                   help="which snapshots --own-class-eval reads")
    p.add_argument("--select-after-sync", action="store_true",
                   help="select the best round on what the round's averaging produced, not on the state before it")
    p.add_argument("--avg-model", action="store_true",
                   help="FedAvg of the whole network every round (--method local, identical architectures only)")
    p.add_argument("--no-proxy-share", action="store_true", help="v2p: the proxy stays private (ablation)")
    p.add_argument("--restricted", action="store_true",
                   help="restricted softmax: classes a client has no images of leave its training losses")
    p.add_argument("--late", default="", help="transfer test: comma-separated client indices held out of the "
                                              "federation; they join after it and train alone for --late-rounds")
    p.add_argument("--late-rounds", type=int, default=20)
    p.add_argument("--late-eval", default="1,2,5,10,20", help="rounds at which the late clients' global test is logged")
    p.add_argument("--node-feats", choices=["dynamic", "static"], default="dynamic",
                   help="dynamic = static structure + per-sample activation statistics (models/dynamic_graph.py); "
                        "static = GFL's 20-dim features (weight stats + EMA functional stats)")
    p.add_argument("--no-func-feats", action="store_true", help="static mode: drop the EMA functional features")
    p.add_argument("--no-feat-norm", action="store_true")
    p.add_argument("--scalar-alpha", action="store_true", help="one gate instead of one per block")
    p.add_argument("--select-by", choices=["acc", "loss"], default="loss")
    p.add_argument("--no-interventions", action="store_true")
    p.add_argument("--interventions-only", action="store_true",
                   help="no training: rerun the interventions on the fed_best snapshots in --out-dir")
    p.add_argument("--max-train-per-client", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=-1, help="-1 = 42 + fold")
    p.add_argument("--device", default=None)
    p.add_argument("--init-gnn", default="", help="Test B: state dict (results/gnn_final.pt of an oracle run) "
                                                 "loaded into the server GNN before the clients copy it; "
                                                 "keys and shapes must match")
    p.add_argument("--save-gnn", action="store_true", help="Test B: write the server GNN after the training "
                                                           "loop to results/gnn_final.pt (fedavg only)")
    return p.parse_args()


def fedavg(states: List[Dict[str, torch.Tensor]], weights: List[float]) -> Dict[str, torch.Tensor]:
    total = float(sum(weights))
    return {k: sum(sd[k].detach().float() * (w / total) for sd, w in zip(states, weights))
            for k in states[0]}


def flat(sd: Dict[str, torch.Tensor]) -> torch.Tensor:
    """phi as one vector; v2e prototypes are server state, not part of phi."""
    return torch.cat([v.detach().float().flatten().cpu() for k, v in sd.items() if not k.endswith("protos")])


def zeta_stats(deltas: List[torch.Tensor]) -> Dict[str, float]:
    norms = [float(d.norm()) for d in deltas]
    cos = []
    for i in range(len(deltas)):
        for j in range(i + 1, len(deltas)):
            den = max(norms[i] * norms[j], 1e-12)
            cos.append(float(torch.dot(deltas[i], deltas[j]) / den))
    mean = torch.stack(deltas).mean(0)
    return {"mean_pairwise_cos": float(np.mean(cos)) if cos else float("nan"),
            "mean_update_norm": float(np.mean(norms)),
            "update_dispersion": float(np.mean([float((d - mean).norm()) ** 2 for d in deltas]))}


@torch.no_grad()
def eval_global(client: FederatedClient, data, cfg) -> Dict[str, Dict]:
    out = {}
    for name, ds in (("global_test", data.global_test_dataset()),
                     ("test", data.client_dataset(client.client_id, "test"))):
        pr = evaluate_probs(client, ds, cfg)
        out[name] = classification_metrics(pr["labels"], pr["probs"], data.num_classes)
    return out


def interventions(clients: List[FederatedClient], data, cfg, out_dir: Path) -> Dict:
    """Evaluation-only tests on the val-selected snapshots (no retraining)."""
    cond = [c for c in clients if c.conditioned]
    if not cond:
        return {}
    for c in cond:
        load_snapshot(out_dir, "fed_best", c)
    states = {c.client_id: copy.deepcopy(c.gnn.state_dict()) for c in cond}
    glob = fedavg(list(states.values()), [float(c.n_train) for c in cond])
    vecs = {k: flat(v) for k, v in states.items()}
    res: Dict = {}
    for c in cond:
        k = c.client_id
        r = {"none": eval_global(c, data, cfg)}
        a0 = c.film.alpha.detach().clone()                  # FiLM off: gates to 0
        c.film.alpha.data.zero_()
        r["film_off"] = eval_global(c, data, cfg)
        c.film.alpha.data.copy_(a0)
        if getattr(c.film, "fuse_w", None) is not None:     # v2: the GNN's prediction off
            w0 = c.film.fuse_w.detach().clone()
            c.film.fuse_w.data.zero_()
            r["readout_off"] = eval_global(c, data, cfg)
            c.film.fuse_w.data.copy_(w0)
            r["fuse_w"] = float(w0)
        if getattr(c.film, "fuse_p", None) is not None:     # v2pg: the proxy's prediction off
            p0 = c.film.fuse_p.detach().clone()
            c.film.fuse_p.data.zero_()
            r["proxy_fusion_off"] = eval_global(c, data, cfg)
            c.film.fuse_p.data.copy_(p0)
            r["fuse_p"] = float(p0)
        if getattr(c.film, "adapter_w", None) is not None:  # v2pa: the proxy's features off
            w0, b0 = c.film.adapter_w.detach().clone(), c.film.adapter_b.detach().clone()
            c.film.adapter_w.data.zero_()
            c.film.adapter_b.data.zero_()
            r["proxy_adapter_off"] = eval_global(c, data, cfg)
            c.film.adapter_w.data.copy_(w0)
            c.film.adapter_b.data.copy_(b0)
            r["adapter_norm"] = float(w0.norm())
        fwd = c.gnn.forward                               # zero node/graph embeddings
        c.gnn.forward = lambda d, f=fwd: tuple(torch.zeros_like(t) for t in f(d))
        r["z_zero"] = eval_global(c, data, cfg)
        c.gnn.forward = fwd
        c.gnn.load_state_dict(glob)                         # the federation-average phi
        r["phi_global"] = eval_global(c, data, cfg)
        others = [j for j in vecs if j != k]
        if others:                                          # phi of the most distant client
            j = max(others, key=lambda j: float((vecs[j] - vecs[k]).norm()))
            c.gnn.load_state_dict(states[j])
            r["phi_swap"] = eval_global(c, data, cfg)
            r["phi_swap_from"] = j
        c.gnn.load_state_dict(states[k])
        if getattr(c, "probe", None) is not None:         # is the per-sample signal used?
            torch.manual_seed(0)
            for mode in ("mean", "shuffle"):
                c.probe.override = mode
                r[f"dyn_{mode}"] = eval_global(c, data, cfg)
            c.probe.override = None
        r["alpha_abs_mean"] = float(c.film.alpha.detach().abs().mean())
        res[k] = r
        d = lambda key: (r[key]["global_test"]["macro_f1"] - r["none"]["global_test"]["macro_f1"]
                         if key in r else float("nan"))
        print(f"client {k} ({c.family}) |alpha|={r['alpha_abs_mean']:.4f} dF1 " + " ".join(
            f"{key}={d(key):+.4f}" for key in ("film_off", "readout_off", "proxy_fusion_off", "proxy_adapter_off", "z_zero", "phi_global", "phi_swap",
                                                "dyn_mean", "dyn_shuffle") if key in r),
            flush=True)
    (out_dir / "results" / "interventions.json").write_text(json.dumps(res, indent=2))
    return res


def late_join(late: List[FederatedClient], starts: Dict[str, Dict], init: Dict, data, cfg, args,
              out_dir: Path, proxies: Dict[str, Dict] = None) -> Dict:
    """Transfer test: the held-out clients join after the federation and train alone for --late-rounds
    rounds from their untrained start, once with the federation's GNN and prototypes (shared: the
    sample-weighted average over all clients at the last round) and once with the untrained initial
    GNN and prototypes built from their own data (fresh: the method without a federation). With
    --proxy, proxies gives each arm's shared network (the federation's average or the untrained one).
    Each arm keeps the val-selected snapshot and logs the global test at the --late-eval rounds; the
    snapshots are deleted once results/late.json is written."""
    at = {int(r) for r in args.late_eval.split(",") if r.strip()}
    res: Dict = {}
    start = {arm: {"gnn_l2": round(float(flat(state).norm()), 6)} for arm, state in starts.items()}    # which start each arm got
    for arm in proxies or {}:
        start[arm]["proxy_l2"] = round(float(flat(proxies[arm]).norm()), 6)
    for arm, state in starts.items():
        torch.manual_seed(1000 + args.fold)               # both arms see the same batch order
        best = {c.client_id: (float("inf"), 0) for c in late}
        curve: Dict = {c.client_id: {} for c in late}
        for c in late:
            c.model.load_state_dict(init[c.client_id]["model"])
            c.film.load_state_dict(init[c.client_id]["film"])
            c.probe.mu = c.probe.var = c.probe.present = c.probe.cls_mu = None
            c.gnn.load_state_dict(state)
            if proxies:                                   # the shared network of this arm, its probe from scratch
                c.bridge.net.load_state_dict(proxies[arm])
                c.bridge.probe.mu = c.bridge.probe.var = c.bridge.probe.present = c.bridge.probe.cls_mu = None
                c.bridge.last_logits = c.bridge.last_feats = None
        for t in range(1, args.late_rounds + 1):
            for c in late:
                stats = train_round(c, cfg, t)
                score = stats["val_loss"] if args.select_by == "loss" else -stats["val_acc"]
                b = best[c.client_id][0]
                if score <= b if args.select_by == "loss" else score < b:
                    best[c.client_id] = (score, t)
                    save_snapshot(out_dir, f"late_{arm}", c)
                if t in at:
                    curve[c.client_id][t] = eval_global(c, data, cfg)["global_test"]["macro_f1"]
            if args.protos:                               # shared: the federation's prototypes stay
                share_protos(late, [[i] for i in range(len(late))] if arm == "fresh" else [])
        res[arm] = {}
        for c in late:
            load_snapshot(out_dir, f"late_{arm}", c)
            res[arm][c.client_id] = {"family": c.family, "best_round": best[c.client_id][1], "start": start[arm],
                                     "curve": curve[c.client_id], **eval_global(c, data, cfg)}
        print(f"late {arm}: global-test macro-F1 " + " ".join(
            f"{k}:{r['global_test']['macro_f1']:.4f}" for k, r in res[arm].items()), flush=True)
    (out_dir / "results" / "late.json").write_text(json.dumps(res, indent=2))
    for arm in starts:
        shutil.rmtree(out_dir / f"late_{arm}", ignore_errors=True)
    return res


def main() -> None:
    args = parse_args()
    seed = 42 + args.fold if args.seed < 0 else args.seed
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    families = [f.strip() for f in ZOOS.get(args.zoo, args.zoo).split(",") if f.strip()]

    out_dir = Path(args.out_dir)
    if args.cluster_by == "dynamic":                      # pilot name
        args.cluster_by = "params"
    if not args.interventions_only and not args.own_class_eval:   # keep the finished run's config
        for sub in ("results/best", "fed_best", "fed_final"):
            (out_dir / sub).mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps({**vars(args), "seed_used": seed}, indent=2))

    data = load_federated_kfold(args.npz, args.splits, args.fold, args.split_kind, args.max_train_per_client)
    assert len(data.clients) == len(families), f"split has {len(data.clients)} clients, zoo has {len(families)}"
    in_ch = data.train_images.shape[-1]
    img = data.train_images.shape[1]

    cfg = TrainConfig(local_epochs=args.local_epochs, batch_size=args.batch_size,
                      lr_backbone=args.lr_backbone, lr_gnn=args.lr_gnn, lr_film=args.lr_film,
                      lr_alpha=args.lr_alpha, weight_decay=args.weight_decay, wd_cond=args.wd_cond,
                      grad_clip=args.grad_clip, warmup_ratio=args.warmup_ratio,
                      refresh_every=args.refresh_every, num_workers=args.num_workers, augment=False,
                      func_feats=args.node_feats == "static" and not args.no_func_feats)
    dynamic = args.node_feats == "dynamic"
    feat_dim = 16 if (dynamic or args.no_func_feats) else 20     # static graph schema
    gnn_in = feat_dim + (N_STATS if dynamic else 0)
    conditioned = args.method != "local"
    v2 = args.graph == "v2"
    assert not v2 or dynamic, "--graph v2 uses dynamic node features"
    assert not args.protos or (v2 and args.readout), "--protos needs --graph v2 and --readout"
    assert not args.align or args.protos, "--align needs --protos"
    assert not args.avg_model or (args.method == "local" and len(set(families)) == 1),         "--avg-model needs --method local and identical architectures"
    assert not args.proxy or (v2 and not args.align), "--proxy needs --graph v2, without --align"
    assert not args.proxy_fusion or (args.proxy and args.readout), "--proxy-fusion needs --proxy and --readout"
    assert not args.proxy_adapter or (args.proxy and args.readout), "--proxy-adapter needs --proxy and --readout"
    assert not args.proxy_joint or (args.proxy_adapter and args.proxy_family == "cnn_ap"), \
        "--proxy-joint needs --proxy-adapter and --proxy-family cnn_ap"
    assert not args.gnn_off or (v2 and conditioned), "--gnn-off needs a conditioned --graph v2 run"
    assert not (args.no_cond or args.static_code) or (v2 and conditioned), "--no-cond and --static-code need a conditioned --graph v2 run"
    assert not args.static_code or not args.align, "--static-code: the v2f pull reads the statistics before the probe's finish"
    late_ids =[int(i) for i in args.late.split(",") if i.strip()]
    assert not late_ids or (args.method == "twostage" and v2 and not args.freeze_gnn), \
        "the transfer test needs a shared, trained v2 GNN"
    topo = args.graph_topo or ("hub" if v2 else "chain")
    assert (topo in ("hub", "flow", "none")) if v2 else (topo in ("chain", "rich", "dataflow", "none")), topo
    K = data.num_classes

    def new_gnn():
        if not v2:
            return ArchitectureGNN(in_channels=gnn_in).to(device)
        return ModelGraphGNN(in_channels=N_STATIC + int(args.proxy) + N_STATS + K + 1, hidden=args.gnn_hidden,
                             layers=args.gnn_layers,
                             code_dim={"mlp": 0, "evidence": 2 * (args.port_rank + K)}.get(args.film_port, 2 * args.port_rank),
                             n_classes=K if args.readout else 0, protos=args.protos).to(device)

    server_gnn = new_gnn() if conditioned else None
    assert not args.save_gnn or args.method == "fedavg", "--save-gnn is for --method fedavg (the server average)"
    if args.init_gnn:                                     # Test B: every client starts from the oracle GNN
        assert conditioned, "--init-gnn needs a conditioned run"
        state = torch.load(args.init_gnn, map_location=device, weights_only=True)
        cur = server_gnn.state_dict()
        assert list(state.keys()) == list(cur.keys()), "--init-gnn: key mismatch"
        bad = [k for k in cur if tuple(state[k].shape) != tuple(cur[k].shape)]
        assert not bad, f"--init-gnn: shape mismatch in {bad[:3]}"
        server_gnn.load_state_dict(state)
        print(f"init-gnn loaded from {args.init_gnn}", flush=True)
    proxy0 = build_model(args.proxy_family, K, in_ch=in_ch, img=img).state_dict() if args.proxy else None
    model0 = build_model(families[0], data.num_classes, in_ch=in_ch, img=img).state_dict() if args.avg_model else None
    clients: List[FederatedClient] = []
    for k, family in enumerate(families):
        model = build_model(family, data.num_classes, in_ch=in_ch, img=img).to(device)
        if args.avg_model:                                # FedAvg averages models that started from one initialization
            model.load_state_dict(model0)
        train_ds = data.client_dataset(k, "train")
        c = FederatedClient(client_id=k, family=family, model=model, device=device, train_ds=train_ds,
                            val_ds=data.client_dataset(k, "val"), n_train=len(train_ds))
        if conditioned and v2:
            c.graph = build_block_graph(model, family, device, in_ch, img, K, topology=topo)
            c.film = PortFiLM(c.graph, port=args.film_port, rank=args.port_rank, hidden=args.gnn_hidden,
                              evidence=args.evidence, readout=args.readout, readout_weight=args.readout_weight,
                              seed=seed * 1000 + k, protos=args.protos, proto_weight=args.proto_weight,
                              align=args.align, align_weight=args.align_weight,
                              proxy_fusion=args.proxy_fusion).to(device)
            c.probe = GraphProbe(c.graph, model)
            if args.proxy:
                net = build_model(args.proxy_family, K, in_ch=in_ch, img=img).to(device)
                net.load_state_dict(proxy0)
                c.bridge = ProxyBridge(net, build_block_graph(net, args.proxy_family, device, in_ch, img, K, topology=topo))
                c.graph = join_graphs(c.graph, c.bridge.graph)
                if args.proxy_joint:
                    c.bridge.enable_joint()
                if args.proxy_adapter:
                    c.film.enable_proxy_adapter(net.feat_dim if args.proxy_joint else c.bridge.graph.widths[-1])
            if args.gnn_off:                              # v2pj_ng: the gates stay at their 0 start
                c.film.alpha.requires_grad_(False)
                if c.film.fuse_w is not None:
                    c.film.fuse_w.requires_grad_(False)
            if args.no_cond:                              # v2pg_nocond: the GNN reaches the prediction through its class scores only
                c.film.alpha.requires_grad_(False)
            if args.static_code:                          # v2pg_staticcode: no per-sample statistics on any node
                c.probe.static_code = True
                if args.proxy:
                    c.bridge.probe.static_code = True
            if args.restricted:
                held = torch.as_tensor(np.bincount(data.train_labels[data.clients[k].train_idx], minlength=K) > 0,
                                       device=device)
                c.held = c.film.held = held
                if args.proxy:
                    c.bridge.held = held
        elif conditioned:
            c.graph = build_graph(model, family, device, feat_dim=feat_dim,
                                  normalize=not args.no_feat_norm, topology=topo)
            n_alpha = 1 if args.scalar_alpha else sum(
                1 for m in model.modules() if isinstance(m, FAMILY_TARGETS[family]))
            c.film = FiLMAdapter(d_model=film_d_model(model, family), model_family=family,
                                 n_alpha=n_alpha).to(device)
        if conditioned:
            c.gnn = new_gnn()
            c.gnn.load_state_dict(server_gnn.state_dict())
            if args.freeze_gnn:
                for p_ in c.gnn.parameters():
                    p_.requires_grad_(False)
            if dynamic and not v2:                        # v2: GraphProbe above
                c.probe = DynamicProbe(c.graph.node_modules)
            elif not dynamic and not args.no_func_feats:
                from unifiedfl.training.func_stats import FunctionalStats
                c.func_stats = FunctionalStats()
        clients.append(c)
        print(f"client {k}: {family:10s} params={count_params(model) / 1e6:6.3f}M train={c.n_train} "
              f"val={len(c.val_ds)} test={len(data.clients[k].test_idx)} "
              f"graph_nodes={c.graph.num_nodes if c.graph else '-'}", flush=True)

    late = [c for c in clients if c.client_id in late_ids]
    if late:                                              # transfer test: kept out until the federation ends
        init = {c.client_id: copy.deepcopy({"model": c.model.state_dict(), "film": c.film.state_dict()})
                for c in late}
        gnn0 = copy.deepcopy(server_gnn.state_dict())
        clients = [c for c in clients if c.client_id not in late_ids]

    if args.interventions_only:
        interventions(clients, data, cfg, out_dir)
        print(f"DONE interventions -> {out_dir}", flush=True)
        return
    if args.own_class_eval:
        own_class_eval(clients, data, cfg, Path(args.own_class_eval), out_dir, args.own_class_snapshot)
        print(f"DONE own-class evaluation -> {out_dir}", flush=True)
        return

    m = len(clients)
    weights = [float(c.n_train) for c in clients]
    clusters: List[List[int]] = [list(range(m))]
    arch: List[List[int]] = [list(range(m))]
    if args.method == "twostage":                         # architecture clusters (reference for every arm)
        desc = np.array([topology_descriptor(build_graph(c.model, c.family, device) if v2 else c.graph, c.model)
                         for c in clients])                # v2: same descriptor, from the v1 module graph
        arch = ward_silhouette(desc, standardize=True, max_clusters=args.max_clusters)
        if args.cluster_by in ("static", "params"):
            clusters = arch
        elif args.cluster_by == "domain":                 # multi-domain: fixed groups, the clients of one dataset
            dom = np.load(args.splits)["client_domain"]
            clusters = [[i for i, c in enumerate(clients) if dom[c.client_id] == d] for d in np.unique(dom)]
    info = {"families": families, "n_train": [c.n_train for c in clients],
            "params": [count_params(c.model) for c in clients], "init_clusters": clusters,
            "arch_clusters": arch, "late": late_ids,
            "phi_params": sum(p.numel() for p in server_gnn.parameters()) if conditioned else 0}
    acc_update = None                                     # summed local GNN updates since the last re-clustering
    (out_dir / "info.json").write_text(json.dumps(info, indent=2))

    log: List[Dict] = []
    best_score = [float("inf")] * len(families)           # indexed by client_id (late clients included)
    best_round = [0] * len(families)
    t_start = time.time()

    def update_best(c, val_loss, val_acc, t):
        score = val_loss if args.select_by == "loss" else -val_acc
        improved = score <= best_score[c.client_id] if args.select_by == "loss" else score < best_score[c.client_id]
        if improved:
            best_score[c.client_id], best_round[c.client_id] = score, t
            save_snapshot(out_dir, "fed_best", c)

    for t in range(1, args.rounds + 1):
        t0 = time.time()
        rec: Dict = {"round": t, "clients": {}}
        deltas = []
        for c in clients:
            if args.method == "fedavg":
                c.gnn.load_state_dict(server_gnn.state_dict())
            phi0 = flat(c.gnn.state_dict()) if conditioned else None
            stats = train_round(c, cfg, t)
            rec["clients"][c.client_id] = {"family": c.family, **{k2: float(v) for k2, v in stats.items()}}
            if conditioned:
                deltas.append(flat(c.gnn.state_dict()) - phi0)
            if not args.select_after_sync:
                update_best(c, stats["val_loss"], stats["val_acc"], t)
        if conditioned and not args.freeze_gnn:
            rec["zeta"] = zeta_stats(deltas)
        if args.method == "twostage":
            D_t = torch.stack(deltas)
            acc_update = D_t if acc_update is None else acc_update + D_t

        with torch.no_grad():
            if args.method == "fedavg":
                server_gnn.load_state_dict(fedavg([c.gnn.state_dict() for c in clients], weights))
            elif args.method == "twostage":
                if args.cluster_by in ("update", "random") and t % args.t_update == 0:
                    new, cos = update_clusters(acc_update.numpy(), max_clusters=args.max_clusters)
                    rec["update_cos"] = cos.round(4).tolist()
                    rec["update_clusters"] = new
                    clusters = new if args.cluster_by == "update" else random_like(new, rng)
                    acc_update = None
                if args.cluster_by == "params" and t % args.t_update == 0:
                    V = torch.stack([flat(c.gnn.state_dict()) for c in clients]).numpy()
                    D = np.linalg.norm(V[:, None] - V[None], axis=-1)
                    rec["phi_dist"] = D.round(5).tolist()
                    if D.max() < 1e-9:
                        clusters = [list(range(m))]
                    else:
                        clusters = ward_silhouette(V, max_clusters=args.max_clusters)
                if t % args.t_ic == 0:
                    for C in clusters:
                        avg = fedavg([clients[i].gnn.state_dict() for i in C], [weights[i] for i in C])
                        for i in C:
                            clients[i].gnn.load_state_dict(avg)
                    rec["sync"] = "intra"
                if t > args.t_init and t % args.t_bc == 0:
                    avg = fedavg([c.gnn.state_dict() for c in clients], weights)
                    for c in clients:
                        c.gnn.load_state_dict(avg)
                    rec["sync"] = "intra+inter" if t % args.t_ic == 0 else "inter"
            if args.protos:                               # v2e: prototypes shared by the clients that share phi
                everyone, alone = [list(range(m))], [[i] for i in range(m)]
                groups = (everyone if args.method == "fedavg" else alone if args.method == "nofed" else
                          {"intra": clusters, "inter": everyone, "intra+inter": everyone}.get(rec.get("sync"), []))
                share_protos(clients, groups)
                if args.method == "fedavg":
                    server_gnn.protos.copy_(clients[0].gnn.protos)
        if args.avg_model:
            avg = fedavg([c.model.state_dict() for c in clients], weights)
            for c in clients:
                c.model.load_state_dict(avg)
        if args.proxy and not args.no_proxy_share:         # v2p: averaged every round, also when the GNN stays private
            avg = fedavg([c.bridge.net.state_dict() for c in clients], weights)
            for c in clients:
                c.bridge.net.load_state_dict(avg)
        if args.select_after_sync:                         # the state a client would use: after the round's averaging
            for c in clients:
                val = evaluate_probs(c, c.val_ds, cfg)
                n = len(val["labels"])
                p_true = val["probs"][np.arange(n), val["labels"]]
                vl, va = float(-np.log(np.clip(p_true, 1e-12, None)).mean()), float((val["probs"].argmax(1) == val["labels"]).mean())
                rec["clients"][c.client_id].update(val_loss_synced=vl, val_acc_synced=va)
                update_best(c, vl, va, t)
        rec["clusters"] = clusters
        if args.method == "twostage":                    # 1.0 = the clusters are the architecture families
            rec["ari_vs_arch"] = float(adjusted_rand_score(labels_of(arch), labels_of(clusters)))
        rec["seconds"] = round(time.time() - t0, 1)
        log.append(rec)
        (out_dir / "training_log.json").write_text(json.dumps(log))
        vl = " ".join(f"{c.client_id}:{rec['clients'][c.client_id]['val_loss']:.3f}" for c in clients)
        print(f"round {t:3d}/{args.rounds} val_loss[{vl}] clusters={clusters} ({rec['seconds']}s)", flush=True)

    if args.save_gnn:                                     # Test B: the oracle phi is the server average after the last round
        (out_dir / "results").mkdir(parents=True, exist_ok=True)
        torch.save(server_gnn.state_dict(), out_dir / "results" / "gnn_final.pt")
        print(f"save-gnn wrote {out_dir / 'results' / 'gnn_final.pt'}", flush=True)
    fed_state = fedavg([c.gnn.state_dict() for c in clients], weights) if late else None
    fed_proxy = fedavg([c.bridge.net.state_dict() for c in clients], weights) if late and args.proxy else None
    for c in clients:
        save_snapshot(out_dir, "fed_final", c)
    summary = final_evaluation(clients, data, cfg, out_dir, best_round,
                               {"method": args.method, "cluster_by": args.cluster_by, "node_feats": args.node_feats, "fold": args.fold,
                                "split_kind": args.split_kind, "zoo": args.zoo,
                                "train_seconds": round(time.time() - t_start, 1)})
    if args.proxy:                                        # the proxy alone, final snapshot (last one loaded above)
        res = {}
        for c in clients:
            logits, labels = [], []
            c.bridge.net.eval()
            with torch.no_grad():
                for x, y in torch.utils.data.DataLoader(data.global_test_dataset(), batch_size=cfg.batch_size):
                    logits.append(c.bridge.net(x.to(device)).softmax(-1).cpu().numpy())
                    labels.append(y.numpy())
            res[c.client_id] = classification_metrics(np.concatenate(labels), np.concatenate(logits), K)
        (out_dir / "results" / "proxy_eval.json").write_text(json.dumps(res))
    if conditioned and not args.no_interventions:
        interventions(clients, data, cfg, out_dir)
    if late and args.proxy:                               # v2pg: phi and the shared network; shared_gnn: phi alone
        late_join(late, {"shared": fed_state, "fresh": gnn0, "shared_gnn": fed_state}, init, data, cfg, args, out_dir,
                  proxies={"shared": fed_proxy, "fresh": proxy0, "shared_gnn": proxy0})
    elif late:
        late_join(late, {"shared": fed_state, "fresh": gnn0}, init, data, cfg, args, out_dir)
    f1 = [summary["clients"][c.client_id]["global_test"]["macro_f1"] for c in clients]
    print(f"DONE {out_dir} mean global-test macro-F1 {np.nanmean(f1):.4f}", flush=True)


if __name__ == "__main__":
    main()
