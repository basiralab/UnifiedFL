"""UnifiedFL over classification and segmentation clients in ONE federation (9 Nov 2026), arm v2pgmix.

The classification clients run exactly as train_nmi.py runs v2pg (--graph v2 --evidence --readout --film-port evidence --proxy
--method twostage --cluster-by update --select-after-sync --proxy-fusion) and the segmentation clients exactly as dense/train_dense.py
runs UnifiedFL (--method twostage --cluster-by update --proxy), but every client of both tasks shares one GNN: one two-stage schedule,
with the update grouping (Ward + silhouette on the directions of the clients' GNN updates) over all clients, at positions 0..N-1.

Shared, and by whom (sample-weighted averages, train_nmi.fedavg, weights = training-image counts)
  GNN (phi)     every client: inside each update group every t_ic rounds, across all clients every t_bc rounds after t_init
  proxy         the classification clients, every round (train_nmi --proxy)
  DenseBridge   the clients of one segmentation dataset, every round, as in that dataset's segmentation-only run
Segmentation clients have no gate (as in train_dense). Same rounds, schedule, selection rule, seed (42 + fold) and step guard as the
two drivers; no --late, no interventions.

Union class space. The GNN reads every graph in one label space of K_u = K_cls + the K of every segmentation part, in the order given
(mdom 0..246, ISIC lesion 247, PlantSeg lesion 248), and every graph carries the task column of dense/graph.py (0 classification,
1 segmentation). UnionGNN, one per client around its copy of the shared ModelGraphGNN, writes the client's K_c class columns into
the union at the client's offset (zeros elsewhere) and cuts the GNN's code (a gamma and a beta part, each K_u class entries then
port_rank entries, the layout of PortFiLM's evidence port) and its read-out back to the client's K_c, so the client's port
(PortFiLM / DensePortFiLM, d = port_rank + K_c) and head see the shapes of the single-task driver. Its state_dict is the shared
GNN's, under ModelGraphGNN's keys: that is what is averaged, flattened and saved.

Outputs: one standard run directory per part, so the readers of either driver work unchanged.
  --out-dir            what train_nmi writes for v2pg: config.json, info.json, training_log.json, results/summary.json,
                       results/proxy_eval.json, results/best|final/, fed_best/, fed_final/ (no interventions.json: not run)
  --out-dir/seg_<tag>  what train_dense writes: config.json, info.json, training_log.json, results/summary.json, fed_best/,
                       fed_final/; and run.log, the part's own lines as train_dense prints them (on stdout behind [seg_<tag>])
  --out-dir/mixed.json every client's global position (task, part, local id), the union offsets, and per round the groups in
                       effect, the update grouping over all positions with its ARI against task, part and dataset, and
                       fingerprints of every client's GNN and proxy after the round's averaging
The groups in each part's training_log.json are the run's groups restricted to that part, in its local ids. A client keeps its
local id within its part for data access, port seed (seed * 1000 + k) and snapshots. The segmentation parts are evaluated first,
so the run's results/summary.json (the workers' finished test) is written last; stdout ends with train_nmi's DONE line.

Usage: python -m unifiedfl.train_mixed <train_nmi flags of the v2pg run> --seg-tag isic --seg-npz I.npz --seg-splits IS.npz
           --seg-tag plantseg --seg-npz P.npz --seg-splits PS.npz [--seg-zoo seg1] --out-dir OUT
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import adjusted_rand_score

from unifiedfl import train_nmi
from unifiedfl.data.medmnist_kfold import load_federated_kfold
from unifiedfl.dense import train_dense
from unifiedfl.dense.data import load_dense
from unifiedfl.dense.graph import DenseBridge, DensePortFiLM, with_task_column
from unifiedfl.dense.metrics import seg_metrics
from unifiedfl.dense.models import DENSE_ZOOS, build_dense
from unifiedfl.dense.train_dense import dense_round, forward_all, peak_gb
from unifiedfl.evaluation.metrics import classification_metrics
from unifiedfl.federation.clustering import labels_of, topology_descriptor, update_clusters, ward_silhouette
from unifiedfl.models.dynamic_graph import N_STATS, _Batch
from unifiedfl.models.graph_constructor import build_graph
from unifiedfl.models.model_graph import N_STATIC, GraphProbe, ModelGraphGNN, PortFiLM, ProxyBridge, build_block_graph, join_graphs
from unifiedfl.models.zoo import ZOOS, build_model, count_params
from unifiedfl.train_nmi import fedavg, flat, zeta_stats
from unifiedfl.training.common import final_evaluation, save_snapshot
from unifiedfl.training.trainer import FederatedClient, TrainConfig, evaluate_probs, train_round

ARM = "v2pgmix"
V2PG = {"graph": "v2", "evidence": True, "readout": True, "film_port": "evidence", "proxy": True, "method": "twostage",
        "cluster_by": "update", "select_after_sync": True, "proxy_fusion": True}
OFF = {"protos": False, "align": False, "proxy_adapter": False, "proxy_joint": False, "gnn_off": False, "no_cond": False,
       "static_code": False, "freeze_gnn": False, "avg_model": False, "no_proxy_share": False, "restricted": False, "late": "",
       "own_class_eval": "", "interventions_only": False, "init_gnn": "", "save_gnn": False, "node_feats": "dynamic",
       "select_by": "loss"}
# train_nmi flags the segmentation parts take over, so both tasks run the same rounds, schedule, optimizer and seed
SHARED = ("fold", "t_ic", "t_bc", "t_init", "t_update", "max_clusters", "rounds", "local_epochs", "batch_size", "lr_backbone",
          "weight_decay", "lr_gnn", "lr_film", "lr_alpha", "wd_cond", "grad_clip", "warmup_ratio", "gnn_hidden", "gnn_layers",
          "port_rank", "readout_weight", "max_train_per_client", "num_workers", "seed")
N_FRONT = N_STATIC + 1 + 1 + N_STATS    # node input before the class slots: static features, proxy column (join_graphs), task column, statistics


def parse_args():
    """The mixed flags here; every other flag is train_nmi's, parsed by train_nmi.parse_args, so config.json holds what a v2pg run's
    holds. The segmentation parts get train_dense.parse_args on the shared values, as their own config.json."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    p.add_argument("--seg-tag", action="append", default=[], help="name of a segmentation part (directory seg_<tag>), one per part")
    p.add_argument("--seg-npz", action="append", default=[], help="that part's npz (dense/data.py)")
    p.add_argument("--seg-splits", action="append", default=[], help="that part's split file")
    p.add_argument("--seg-zoo", action="append", default=[], help="that part's DENSE_ZOOS key or families; given once: every part (default seg1)")
    p.add_argument("--seg-proxy-family", default="fcn_a", help="the DenseBridge network (train_dense --proxy-family)")
    mix, rest = p.parse_known_args()
    with mock.patch.object(sys, "argv", [sys.argv[0]] + rest):
        a = train_nmi.parse_args()
    n = len(mix.seg_tag)
    if not n or len(mix.seg_npz) != n or len(mix.seg_splits) != n:
        p.error("one --seg-tag, --seg-npz and --seg-splits per segmentation part, at least one part")
    if len(set(mix.seg_tag)) != n or not all(re.fullmatch(r"[a-z0-9]+", t) for t in mix.seg_tag):
        p.error(f"--seg-tag: distinct lower-case names, got {mix.seg_tag}")
    zoos = mix.seg_zoo or ["seg1"]
    zoos = zoos * n if len(zoos) == 1 else zoos
    if len(zoos) != n:
        p.error("--seg-zoo: once, or once per segmentation part")
    bad = {k: getattr(a, k) for k, v in V2PG.items() if getattr(a, k) != v}
    if bad:
        p.error(f"the classification part runs v2pg: pass train_nmi's v2pg flags ({', '.join(f'{k}={v!r}' for k, v in bad.items())} differ)")
    bad = sorted(k for k, v in OFF.items() if getattr(a, k) != v)
    if bad or a.graph_topo not in (None, "hub"):
        p.error(f"not offered in a mixed run: {bad or ['--graph-topo ' + str(a.graph_topo)]}")
    a.no_interventions = True                             # interventions are not run (no results/interventions.json)
    segs = []
    for tag, npz, splits, zoo in zip(mix.seg_tag, mix.seg_npz, mix.seg_splits, zoos):
        argv = ["--npz", npz, "--splits", splits, "--zoo", zoo, "--out-dir", str(Path(a.out_dir) / f"seg_{tag}"),
                "--method", "twostage", "--cluster-by", "update", "--proxy", "--proxy-family", mix.seg_proxy_family]
        for k in SHARED:
            argv += ["--" + k.replace("_", "-"), str(getattr(a, k))]
        if a.device:
            argv += ["--device", a.device]
        with mock.patch.object(sys, "argv", [sys.argv[0]] + argv):
            s = train_dense.parse_args()
        assert all(getattr(s, k) == getattr(a, k) for k in SHARED), "a shared flag did not reach the segmentation part unchanged"
        segs.append(s)
    return a, segs, list(mix.seg_tag)


class UnionGNN(nn.Module):
    """One client's view of the shared GNN in the union class space. pad: the client's node input (N_FRONT + K_c + 1 columns:
    N_FRONT columns, K_c class slots, the entropy slot) -> N_FRONT + K_u + 1, its class slots at offset..offset + K_c, zeros at the
    other classes, the entropy slot last. cut: the GNN's code, gamma then beta, each [K_u class entries | rank entries] -> each
    [the client's K_c class entries | the rank entries], and the read-out (K_u) -> the client's K_c. Every other attribute the
    trainers read (parameters, train/eval, last_out, protos, state_dict, load_state_dict) is the shared GNN's."""

    def __init__(self, gnn: ModelGraphGNN, offset: int, k: int, k_union: int, rank: int, n_front: int = N_FRONT) -> None:
        super().__init__()
        assert 0 <= offset and offset + k <= k_union, (offset, k, k_union)
        assert gnn.inp[0].in_features == n_front + k_union + 1, "GNN input: N_FRONT + K_u + 1"
        assert gnn.code is not None and gnn.code.out_features == 2 * (rank + k_union), "GNN code: gamma and beta, each K_u + rank"
        assert gnn.readout is not None and gnn.readout.out_features == k_union, "GNN read-out: K_u"
        self.gnn = gnn
        self.offset, self.k, self.k_union, self.rank, self.n_front = offset, k, k_union, rank, n_front

    def state_dict(self, *args, **kwargs):
        return self.gnn.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, *args, **kwargs):
        return self.gnn.load_state_dict(state_dict, *args, **kwargs)

    @property
    def last_out(self):
        return self.gnn.last_out

    @property
    def protos(self):
        return self.gnn.protos

    def pad(self, x: torch.Tensor) -> torch.Tensor:
        f, o, k, K = self.n_front, self.offset, self.k, self.k_union
        assert x.shape[1] == f + k + 1, f"node input of {x.shape[1]} columns, expected {f} + {k} + 1"
        u = x.new_zeros(x.shape[0], f + K + 1)
        u[:, :f] = x[:, :f]
        u[:, f + o:f + o + k] = x[:, f:f + k]
        u[:, f + K] = x[:, f + k]
        return u

    def cut(self, node: torch.Tensor, graph: torch.Tensor):
        o, k, K = self.offset, self.k, self.k_union
        d = self.rank + K
        node = torch.cat([node[:, o:o + k], node[:, K:d], node[:, d + o:d + o + k], node[:, d + K:]], dim=1)
        assert node.shape[1] == 2 * (self.rank + k)
        return node, graph[:, o:o + k]

    def forward(self, data):
        b = _Batch(self.pad(data.x), data.edge_index, None)
        b.edge_attr, b.num_graphs, b.nodes_per_graph = data.edge_attr, data.num_graphs, data.nodes_per_graph
        return self.cut(*self.gnn(b))


class PartLog:
    """stdout of one segmentation part (with part: ...): every line goes to the part's run.log as train_dense prints it, and to the
    run's stdout behind [seg_<tag>]."""

    def __init__(self, path: Path, tag: str) -> None:
        self.f = open(path, "w")
        self.prefix = f"[seg_{tag}] "
        self.buf = ""
        self.out = None
        self._redirect = None

    def __enter__(self):
        self.out = sys.stdout
        self._redirect = contextlib.redirect_stdout(self)
        self._redirect.__enter__()
        return self

    def __exit__(self, *exc):
        self._redirect.__exit__(*exc)
        if self.buf:
            self.out.write(self.prefix + self.buf + "\n")
            self.buf = ""
        self.flush()
        return False

    def write(self, s: str) -> int:
        self.f.write(s)
        self.buf += s
        *lines, self.buf = self.buf.split("\n")
        for line in lines:
            self.out.write(self.prefix + line + "\n")
        return len(s)

    def flush(self) -> None:
        self.f.flush()
        if self.out is not None:
            self.out.flush()

    def isatty(self) -> bool:
        return False

    def close(self) -> None:
        self.f.close()


def within(groups: List[List[int]], positions: List[int]) -> List[List[int]]:
    """Groups over all positions -> the groups of one part, in its local ids (position positions[k] is local id k)."""
    local = {p: k for k, p in enumerate(positions)}
    out = [[local[i] for i in g if i in local] for g in groups]
    return [g for g in out if g]


def fingerprint(sd: Dict[str, torch.Tensor]) -> str:
    return hashlib.sha1(flat(sd).numpy().tobytes()).hexdigest()[:12]


def main() -> None:
    a, segs, tags = parse_args()
    seed = 42 + a.fold if a.seed < 0 else a.seed
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)
    families = [f.strip() for f in ZOOS.get(a.zoo, a.zoo).split(",") if f.strip()]
    out_dir = Path(a.out_dir)
    seg_dirs = [Path(s.out_dir) for s in segs]
    about = {"module": "unifiedfl.train_mixed", "arm": ARM, "classification": {"dir": ".", "npz": a.npz, "splits": a.splits},
             "segmentation": [{"tag": t, "dir": f"seg_{t}", "npz": s.npz, "splits": s.splits, "zoo": s.zoo} for t, s in zip(tags, segs)]}
    for sub in ("results/best", "fed_best", "fed_final"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({**vars(a), "seed_used": seed, "mixed": about}, indent=2))
    for s, d in zip(segs, seg_dirs):
        for sub in ("results", "fed_best", "fed_final"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps({**vars(s), "seed_used": seed, "mixed": about}, indent=2))
    logs = [PartLog(d / "run.log", t) for d, t in zip(seg_dirs, tags)]

    # data: the full data of every part, all its clients (normalization and validation fallbacks as in the single-task runs)
    data = load_federated_kfold(a.npz, a.splits, a.fold, a.split_kind, a.max_train_per_client)
    assert len(data.clients) == len(families), f"split has {len(data.clients)} clients, zoo has {len(families)}"
    in_ch = data.train_images.shape[-1]
    img = data.train_images.shape[1]
    sdata = [load_dense(s.npz, s.splits, s.fold, max_train_per_client=s.max_train_per_client) for s in segs]
    cfg = TrainConfig(local_epochs=a.local_epochs, batch_size=a.batch_size,                  # train_nmi's
                      lr_backbone=a.lr_backbone, lr_gnn=a.lr_gnn, lr_film=a.lr_film,
                      lr_alpha=a.lr_alpha, weight_decay=a.weight_decay, wd_cond=a.wd_cond,
                      grad_clip=a.grad_clip, warmup_ratio=a.warmup_ratio,
                      refresh_every=a.refresh_every, num_workers=a.num_workers, augment=False,
                      func_feats=a.node_feats == "static" and not a.no_func_feats)
    s0 = segs[0]                                                                             # train_dense's (shared values)
    cfg_s = TrainConfig(local_epochs=s0.local_epochs, batch_size=s0.batch_size, lr_backbone=s0.lr_backbone, lr_gnn=s0.lr_gnn, lr_film=s0.lr_film,
                        lr_alpha=s0.lr_alpha, weight_decay=s0.weight_decay, wd_cond=s0.wd_cond, grad_clip=s0.grad_clip, warmup_ratio=s0.warmup_ratio,
                        num_workers=s0.num_workers, augment=False)
    K = data.num_classes
    seg_K = [d.num_classes for d in sdata]
    offsets = [K + sum(seg_K[:p]) for p in range(len(segs))]
    K_u = K + sum(seg_K)
    topo = a.graph_topo or "hub"

    def new_gnn() -> ModelGraphGNN:
        return ModelGraphGNN(in_channels=N_FRONT + K_u + 1, hidden=a.gnn_hidden, layers=a.gnn_layers,
                             code_dim=2 * (a.port_rank + K_u), n_classes=K_u).to(device)

    server_gnn = new_gnn()

    # classification clients: train_nmi's build for v2pg; the graph also gets the task column (0 = classification)
    proxy0 = build_model(a.proxy_family, K, in_ch=in_ch, img=img).state_dict()
    cls: List[FederatedClient] = []
    for k, family in enumerate(families):
        model = build_model(family, data.num_classes, in_ch=in_ch, img=img).to(device)
        train_ds = data.client_dataset(k, "train")
        c = FederatedClient(client_id=k, family=family, model=model, device=device, train_ds=train_ds,
                            val_ds=data.client_dataset(k, "val"), n_train=len(train_ds))
        c.graph = build_block_graph(model, family, device, in_ch, img, K, topology=topo)
        c.film = PortFiLM(c.graph, port=a.film_port, rank=a.port_rank, hidden=a.gnn_hidden,
                          evidence=a.evidence, readout=a.readout, readout_weight=a.readout_weight,
                          seed=seed * 1000 + k, protos=a.protos, proto_weight=a.proto_weight,
                          align=a.align, align_weight=a.align_weight,
                          proxy_fusion=a.proxy_fusion).to(device)
        c.probe = GraphProbe(c.graph, model)
        net = build_model(a.proxy_family, K, in_ch=in_ch, img=img).to(device)
        net.load_state_dict(proxy0)
        c.bridge = ProxyBridge(net, build_block_graph(net, a.proxy_family, device, in_ch, img, K, topology=topo))
        c.graph = with_task_column(join_graphs(c.graph, c.bridge.graph), 0.0)
        c.gnn = UnionGNN(new_gnn(), 0, K, K_u, a.port_rank)
        c.gnn.load_state_dict(server_gnn.state_dict())
        cls.append(c)
        print(f"client {k}: {family:10s} params={count_params(model) / 1e6:6.3f}M train={c.n_train} "
              f"val={len(c.val_ds)} test={len(data.clients[k].test_idx)} "
              f"graph_nodes={c.graph.num_nodes if c.graph else '-'}", flush=True)

    # segmentation clients: train_dense's build for twostage --proxy, one part per dataset
    parts: List[List[FederatedClient]] = []
    for p, (s, d) in enumerate(zip(segs, sdata)):
        Kp, in_ch_p, img_p = d.num_classes, d.pool_images.shape[-1], d.img
        fams = [f.strip() for f in DENSE_ZOOS.get(s.zoo, s.zoo).split(",") if f.strip()]
        assert len(fams) == len(d.clients), f"seg_{tags[p]}: split has {len(d.clients)} clients, zoo has {len(fams)}"
        members: List[FederatedClient] = []
        with logs[p]:
            proxy0_p = build_dense(s.proxy_family, Kp, in_ch_p).state_dict()
            for k, family in enumerate(fams):
                model = build_dense(family, Kp, in_ch_p).to(device)
                train_ds = d.client_dataset(k, "train")
                c = FederatedClient(client_id=k, family=family, model=model, device=device, train_ds=train_ds, val_ds=d.client_dataset(k, "val"), n_train=len(train_ds))
                c.n_pixel_classes = Kp + 1
                g = build_block_graph(model, family, device, in_ch_p, img_p, Kp, topology="hub")
                c.film = DensePortFiLM(g, port="evidence", rank=s.port_rank, hidden=s.gnn_hidden, readout_weight=s.readout_weight, seed=seed * 1000 + k).to(device)
                c.probe = GraphProbe(g, model)
                net = build_dense(s.proxy_family, Kp, in_ch_p).to(device)
                net.load_state_dict(proxy0_p)
                c.bridge = DenseBridge(net, build_block_graph(net, s.proxy_family, device, in_ch_p, img_p, Kp, topology="hub"))
                g = join_graphs(g, c.bridge.graph)
                c.graph = with_task_column(g)
                c.gnn = UnionGNN(new_gnn(), offsets[p], Kp, K_u, s.port_rank)
                c.gnn.load_state_dict(server_gnn.state_dict())
                members.append(c)
                print(f"client {k}: {family:10s} params={count_params(model) / 1e6:6.3f}M train={c.n_train} val={len(c.val_ds)} test={len(d.clients[k].test_idx)} "
                      f"held={int(d.clients[k].held[1:].sum())} graph_nodes={c.graph.num_nodes if c.graph else '-'}", flush=True)
        parts.append(members)

    # global positions: the classification clients, then every segmentation part in the order given
    allc = cls + [c for m in parts for c in m]
    M = len(allc)
    pos_cls = list(range(len(cls)))
    pos_seg, i0 = [], len(cls)
    for m in parts:
        pos_seg.append(list(range(i0, i0 + len(m))))
        i0 += len(m)
    weights = [float(c.n_train) for c in allc]
    sp, zc = np.load(a.splits), np.load(a.npz)            # multi-domain sets: the dataset of every classification client
    cdom = [int(x) for x in sp["client_domain"]] if "client_domain" in sp.files else None
    dnames = [str(x) for x in zc["domain_names"]] if "domain_names" in zc.files else None
    dataset = ["cls" if cdom is None else "cls:" + (dnames[cdom[k]] if dnames else str(cdom[k])) for k in range(len(cls))]
    dataset += [tags[p] for p, m in enumerate(parts) for _ in m]
    task_lab = [0] * len(cls) + [1] * (M - len(cls))
    part_lab = [0] * len(cls) + [p + 1 for p, m in enumerate(parts) for _ in m]
    data_lab = [sorted(set(dataset)).index(x) for x in dataset]
    mixed = {"arm": ARM, "k_union": K_u, "n_front": N_FRONT, "port_rank": a.port_rank,
             "offsets": {"cls": [0, K], **{t: [o, kp] for t, o, kp in zip(tags, offsets, seg_K)}},
             "positions": [{"pos": i, "task": "classification" if i < len(cls) else "segmentation", "part": "cls" if i < len(cls) else tags[part_lab[i] - 1],
                            "dir": "." if i < len(cls) else f"seg_{tags[part_lab[i] - 1]}", "local_id": c.client_id, "family": c.family,
                            "n_train": c.n_train, "dataset": dataset[i]} for i, c in enumerate(allc)],
             "rounds": []}

    # info.json of every part, as its driver writes it (phi: the union GNN every client shares)
    phi_params = sum(p_.numel() for p_ in server_gnn.parameters())
    desc = np.array([topology_descriptor(build_graph(c.model, c.family, device), c.model) for c in cls])
    arch = ward_silhouette(desc, standardize=True, max_clusters=a.max_clusters)    # architecture clusters, the reference of train_nmi's logs
    (out_dir / "info.json").write_text(json.dumps({"families": families, "n_train": [c.n_train for c in cls],
                                                   "params": [count_params(c.model) for c in cls], "init_clusters": [pos_cls],
                                                   "arch_clusters": arch, "late": [], "phi_params": phi_params}, indent=2))
    for d, m in zip(seg_dirs, parts):
        (d / "info.json").write_text(json.dumps({"families": [c.family for c in m], "n_train": [c.n_train for c in m], "params": [count_params(c.model) for c in m],
                                                 "phi_params": phi_params}, indent=2))
    (out_dir / "mixed.json").write_text(json.dumps(mixed))

    log: List[Dict] = []
    seg_logs: List[List[Dict]] = [[] for _ in parts]
    best_score = [float("inf")] * len(families)           # per part, indexed by local id
    best_round = [0] * len(families)
    seg_best = [[float("inf")] * len(m) for m in parts]
    seg_round = [[0] * len(m) for m in parts]
    clusters: List[List[int]] = [list(range(M))]          # one group of every client at start (update clustering)
    acc_update = None                                     # summed local GNN updates since the last re-clustering, all positions
    t_start = time.time()

    def update_best(c, val_loss, val_acc, t):             # train_nmi's (select_by loss)
        score = val_loss if a.select_by == "loss" else -val_acc
        improved = score <= best_score[c.client_id] if a.select_by == "loss" else score < best_score[c.client_id]
        if improved:
            best_score[c.client_id], best_round[c.client_id] = score, t
            save_snapshot(out_dir, "fed_best", c)

    for t in range(1, a.rounds + 1):
        t0 = time.time()
        rec: Dict = {"round": t, "clients": {}}           # the classification part's record, as train_nmi's
        recs: List[Dict] = [{"round": t, "clients": {}} for _ in parts]   # every segmentation part's, as train_dense's
        mrec: Dict = {"round": t, "train_seconds": {}}
        deltas = []
        tp = time.time()
        for c in cls:
            phi0 = flat(c.gnn.state_dict())
            stats = train_round(c, cfg, t)
            rec["clients"][c.client_id] = {"family": c.family, **{k2: float(v) for k2, v in stats.items()}}
            deltas.append(flat(c.gnn.state_dict()) - phi0)
        mrec["train_seconds"]["cls"] = round(time.time() - tp, 1)
        for p, m in enumerate(parts):
            tp = time.time()
            for c in m:
                phi0 = flat(c.gnn.state_dict())
                recs[p]["clients"][c.client_id] = {"family": c.family, **dense_round(c, cfg_s)}
                deltas.append(flat(c.gnn.state_dict()) - phi0)
            mrec["train_seconds"][tags[p]] = round(time.time() - tp, 1)
        rec["zeta"] = zeta_stats(deltas[:len(cls)])
        D_t = torch.stack(deltas)
        acc_update = D_t if acc_update is None else acc_update + D_t

        with torch.no_grad():
            for p in range(len(parts)):
                recs[p]["zeta"] = zeta_stats([deltas[i] for i in pos_seg[p]])
            mrec["zeta"] = zeta_stats(deltas)
            if t % a.t_update == 0:                       # cluster_by update, over every client of both tasks
                new, cos = update_clusters(acc_update.numpy(), max_clusters=a.max_clusters)
                lab = labels_of(new)
                mrec.update(update_clusters=new, update_cos=cos.round(4).tolist(),
                            **{f"ari_vs_{nm}": float(adjusted_rand_score(ref, lab)) for nm, ref in (("task", task_lab), ("part", part_lab), ("dataset", data_lab))})
                rec["update_cos"] = cos[np.ix_(pos_cls, pos_cls)].round(4).tolist()
                rec["update_clusters"] = within(new, pos_cls)
                for p in range(len(parts)):
                    recs[p]["update_clusters"] = within(new, pos_seg[p])
                clusters = new
                acc_update = None
            sync = None
            if t % a.t_ic == 0:
                for C in clusters:
                    avg = fedavg([allc[i].gnn.state_dict() for i in C], [weights[i] for i in C])
                    for i in C:
                        allc[i].gnn.load_state_dict(avg)
                sync = "intra"
            if t > a.t_init and t % a.t_bc == 0:
                avg = fedavg([c.gnn.state_dict() for c in allc], weights)
                for c in allc:
                    c.gnn.load_state_dict(avg)
                sync = "intra+inter" if t % a.t_ic == 0 else "inter"
            if sync:
                for r in [rec, mrec] + recs:
                    r["sync"] = sync
            for group in [cls] + parts:                   # the classification proxy over its clients; each DenseBridge within its dataset
                avg = fedavg([c.bridge.net.state_dict() for c in group], [float(c.n_train) for c in group])
                for c in group:
                    c.bridge.net.load_state_dict(avg)
            mrec["phi_sha1"] = [fingerprint(c.gnn.state_dict()) for c in allc]
            mrec["proxy_sha1"] = [fingerprint(c.bridge.net.state_dict()) for c in allc]

        for c in cls:                                     # train_nmi --select-after-sync: the state after the round's averaging
            val = evaluate_probs(c, c.val_ds, cfg)
            n = len(val["labels"])
            p_true = val["probs"][np.arange(n), val["labels"]]
            vl, va = float(-np.log(np.clip(p_true, 1e-12, None)).mean()), float((val["probs"].argmax(1) == val["labels"]).mean())
            rec["clients"][c.client_id].update(val_loss_synced=vl, val_acc_synced=va)
            update_best(c, vl, va, t)
        for p, m in enumerate(parts):                     # train_dense: selection after the round's averaging, on the validation pixel loss
            for c in m:
                conf, vl = forward_all(c, c.val_ds, cfg_s)
                sm = seg_metrics(conf)
                recs[p]["clients"][c.client_id].update(val_loss=vl, val_miou=sm["miou"], val_fg_iou=sm["fg_iou"], val_pixel_accuracy=sm["pixel_accuracy"],
                                                       val_fg_pred_share=sm["fg_pred_share"])
                if vl <= seg_best[p][c.client_id]:
                    seg_best[p][c.client_id], seg_round[p][c.client_id] = vl, t
                    save_snapshot(seg_dirs[p], "fed_best", c)

        sec = round(time.time() - t0, 1)
        rec["clusters"] = within(clusters, pos_cls)
        rec["ari_vs_arch"] = float(adjusted_rand_score(labels_of(arch), labels_of(rec["clusters"])))
        rec["seconds"] = sec
        log.append(rec)
        (out_dir / "training_log.json").write_text(json.dumps(log))
        for p, m in enumerate(parts):
            recs[p]["clusters"], recs[p]["seconds"], recs[p]["peak_gb"] = within(clusters, pos_seg[p]), sec, peak_gb(device)
            seg_logs[p].append(recs[p])
            (seg_dirs[p] / "training_log.json").write_text(json.dumps(seg_logs[p]))
        mrec["clusters"], mrec["seconds"] = clusters, sec
        mixed["rounds"].append(mrec)
        (out_dir / "mixed.json").write_text(json.dumps(mixed))
        vl = " ".join(f"{c.client_id}:{rec['clients'][c.client_id]['val_loss']:.3f}" for c in cls)
        print(f"round {t:3d}/{a.rounds} val_loss[{vl}] clusters={rec['clusters']} ({rec['seconds']}s)", flush=True)
        for p, m in enumerate(parts):
            r = recs[p]
            with logs[p]:
                vl = " ".join(f"{c.client_id}:{r['clients'][c.client_id]['val_loss']:.3f}" for c in m)
                miou = np.nanmean([r["clients"][c.client_id]["val_miou"] for c in m])
                val_mean = lambda key: np.nanmean([r["clients"][c.client_id][key] for c in m])
                print(f"round {t:3d}/{a.rounds} val_loss[{vl}] val_miou={miou:.4f} val_fg_iou={val_mean('val_fg_iou'):.4f} val_pixel_accuracy={val_mean('val_pixel_accuracy'):.4f} "
                      f"val_fg_pred_share={val_mean('val_fg_pred_share'):.4f} peak={r['peak_gb']}GB ({r['seconds']}s)", flush=True)
        print(f"[mixed] round {t:3d}/{a.rounds} groups={clusters} sync={sync or '-'}"
              + (f" ari_vs_task={mrec['ari_vs_task']:.2f} ari_vs_dataset={mrec['ari_vs_dataset']:.2f}" if "update_clusters" in mrec else ""), flush=True)

    for c in cls:
        save_snapshot(out_dir, "fed_final", c)
    for d, m in zip(seg_dirs, parts):
        for c in m:
            save_snapshot(d, "fed_final", c)
    train_seconds = round(time.time() - t_start, 1)
    seg_done = []
    for p, (s, d, m) in enumerate(zip(segs, seg_dirs, parts)):    # train_dense's evaluation and last line, into the part's run.log
        with logs[p]:
            summ = train_dense.final_evaluation(m, sdata[p], cfg_s, d, seg_round[p], {"method": s.method, "fold": s.fold, "zoo": s.zoo, "proxy": s.proxy,
                                                                                     "restricted": s.restricted, "train_seconds": train_seconds,
                                                                                     "peak_gb": peak_gb(device), "num_classes": sdata[p].num_classes})
            own = np.nanmean([summ['clients'][c.client_id]['test']['miou'] for c in m])
            glob = np.nanmean([summ['clients'][c.client_id]['global_test']['miou'] for c in m])
            print(f"DONE {d} mean own miou {own:.4f} global miou {glob:.4f}", flush=True)
        seg_done.append(f"seg_{tags[p]} own miou {own:.4f} global miou {glob:.4f}")
        logs[p].close()
    res = {}                                              # train_nmi's proxy_eval.json: the proxy alone on the final state (= fed_final),
    for c in cls:                                         # written before summary.json, so that file is the run's last
        logits, labels = [], []
        c.bridge.net.eval()
        with torch.no_grad():
            for x, y in torch.utils.data.DataLoader(data.global_test_dataset(), batch_size=cfg.batch_size):
                logits.append(c.bridge.net(x.to(device)).softmax(-1).cpu().numpy())
                labels.append(y.numpy())
        res[c.client_id] = classification_metrics(np.concatenate(labels), np.concatenate(logits), K)
    (out_dir / "results" / "proxy_eval.json").write_text(json.dumps(res))
    summary = final_evaluation(cls, data, cfg, out_dir, best_round,
                               {"method": a.method, "cluster_by": a.cluster_by, "node_feats": a.node_feats, "fold": a.fold,
                                "split_kind": a.split_kind, "zoo": a.zoo, "train_seconds": train_seconds})
    f1 = [summary["clients"][c.client_id]["global_test"]["macro_f1"] for c in cls]
    print("[mixed] " + "; ".join(seg_done), flush=True)
    print(f"DONE {out_dir} mean global-test macro-F1 {np.nanmean(f1):.4f}", flush=True)


if __name__ == "__main__":
    main()
