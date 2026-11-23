"""Federated segmentation: one entry point for the GNN arms and the dense baselines, with the training settings of the classification runs and results layout.

Methods
  local     individual training, no GNN (Indiv)
  nofed     GNN + port, nothing shared (with --proxy --no-proxy-share: the control of v2p)
  twostage  the two-stage GNN schedule of train_nmi.py (with --proxy: v2p; add --restricted: v2p_r)
  fedproto  dense FedProto; fedmrl  dense FedMRL (dense/baselines.py)
  pooled    the first family of --zoo trained on all clients' data (reference)
Selection: per client, on its validation pixel loss after the round's averaging. fed_best and fed_final are evaluated on the client's own test and on the global test; dense/metrics.py defines the scores.
Writes results/summary.json, training_log.json and, per round, seconds and peak GPU memory. Last line: DONE.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from unifiedfl.dense.baselines import MRLDense, ProtoDense, pooled_class_features, proto_pixel_logits
from unifiedfl.dense.data import load_dense
from unifiedfl.dense.graph import DenseBridge, DensePortFiLM, dense_embeddings, restrict_pixels, with_task_column
from unifiedfl.dense.metrics import add_confusion, seg_metrics
from unifiedfl.dense.models import DENSE_ZOOS, build_dense
from unifiedfl.federation.clustering import random_like, update_clusters
from unifiedfl.models.dynamic_graph import N_STATS
from unifiedfl.models.model_graph import N_STATIC, GraphProbe, ModelGraphGNN, build_block_graph, join_graphs
from unifiedfl.models.zoo import count_params
from unifiedfl.train_nmi import fedavg, flat, zeta_stats
from unifiedfl.training.common import load_snapshot, save_snapshot
from unifiedfl.training.proto import aggregate_prototypes
from unifiedfl.training.trainer import FederatedClient, TrainConfig, _cosine_warmup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--zoo", default="seg1")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--method", choices=["local", "nofed", "twostage", "fedproto", "fedmrl", "pooled"], default="twostage")
    p.add_argument("--cluster-by", choices=["update", "random", "single"], default="update")
    p.add_argument("--t-ic", type=int, default=5)
    p.add_argument("--t-bc", type=int, default=20)
    p.add_argument("--t-init", type=int, default=30)
    p.add_argument("--t-update", type=int, default=20)
    p.add_argument("--max-clusters", type=int, default=0)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr-backbone", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--lr-gnn", type=float, default=1e-3)
    p.add_argument("--lr-film", type=float, default=1e-3)
    p.add_argument("--lr-alpha", type=float, default=0.01)
    p.add_argument("--wd-cond", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--gnn-hidden", type=int, default=64)
    p.add_argument("--gnn-layers", type=int, default=4)
    p.add_argument("--port-rank", type=int, default=16)
    p.add_argument("--readout-weight", type=float, default=0.5)
    p.add_argument("--proxy", action="store_true", help="v2p: the small averaged network; the GNN reads both networks")
    p.add_argument("--proxy-family", default="fcn_a")
    p.add_argument("--no-proxy-share", action="store_true", help="the proxy stays private (the control of v2p)")
    p.add_argument("--proxy-fusion", action="store_true",
                   help="F4b: add the shared network's pixel scores (detached, as train_nmi.py --proxy-fusion) to the client's through a "
                        "private scalar gate, 0 at start, trained with the client; twostage with --proxy only")
    p.add_argument("--fuse-frozen", action="store_true", help="check only: with --proxy-fusion, the gate stays at 0 and is not trained")
    p.add_argument("--restricted", action="store_true", help="classes without training pixels leave the client's training losses")
    p.add_argument("--no-cond", action="store_true",
                   help="control (no conditioning): the FiLM gates stay at their 0 start and are not trained, as train_nmi.py --no-cond")
    p.add_argument("--proto-dim", type=int, default=128)
    p.add_argument("--proto-lambda", type=float, default=1.0)
    p.add_argument("--mrl-global", default="fcn_a")
    p.add_argument("--mrl-d1", type=int, default=32)
    p.add_argument("--mrl-d2", type=int, default=64)
    p.add_argument("--max-train-per-client", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=-1, help="-1 = 42 + fold")
    p.add_argument("--device", default=None)
    return p.parse_args()


def fused_eval_logits(client, x):
    """Evaluation: the client's pixel scores plus, with --proxy-fusion, the gate times the shared network's (called under no_grad)."""
    logits = client.model(x)
    g = getattr(client, "fuse_g", None)
    return logits if g is None else logits + g * client.bridge.net(x)


@torch.no_grad()
def forward_all(client, dataset, cfg, predict=None):
    """Pixel confusion matrix and mean pixel loss under the client's conditioned forward pass. predict: other logits from the features of the client (prototype inference), or another network."""
    device = client.device
    K1 = client.n_pixel_classes
    conf = torch.zeros(K1, K1, dtype=torch.long, device=device)
    loss_sum, n = 0.0, 0
    conditioned = client.conditioned
    was = client.model.training
    client.model.eval()
    if getattr(client, "fuse_g", None) is not None:          # back to train mode at the start of the next dense_round (bridge.net.train())
        client.bridge.net.eval()
    if conditioned:
        gnn_was = client.gnn.training
        client.gnn.eval()
        client.film.register_hooks(client.model, None, client.graph.layer_to_node_idx, None)
    try:
        for x, y in DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers):
            x, y = x.to(device), y.to(device)
            if conditioned:
                node, graph = dense_embeddings(client, x, update=False)
                client.film.update_embeddings(node, graph)
            logits = fused_eval_logits(client, x) if predict is None else predict(x)
            add_confusion(conf, y, logits.argmax(1))
            loss_sum += float(F.cross_entropy(logits.float(), y, reduction="sum"))
            n += y.numel()
    finally:
        if conditioned:
            client.film.remove_hooks()
            client.gnn.train(gnn_was)
        client.model.train(was)
    return conf.cpu().numpy(), loss_sum / max(n, 1)


def dense_round(client, cfg: TrainConfig, loss_fn=None) -> Dict[str, float]:
    """One local round: as trainer.train_round, with pixel losses."""
    device = client.device
    loader = DataLoader(client.train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=device.type == "cuda")
    groups = [{"params": [p for p in client.model.parameters() if p.requires_grad], "lr": cfg.lr_backbone, "weight_decay": cfg.weight_decay}]
    if client.conditioned:
        groups.append({"params": list(client.gnn.parameters()), "lr": cfg.lr_gnn, "weight_decay": cfg.wd_cond})
        groups.append({"params": [p for n, p in client.film.named_parameters() if n != "alpha"], "lr": cfg.lr_film, "weight_decay": cfg.wd_cond})
        groups.append({"params": [client.film.alpha], "lr": cfg.lr_alpha or cfg.lr_film, "weight_decay": cfg.wd_cond})
        client.film.register_hooks(client.model, None, client.graph.layer_to_node_idx, None)
    bridge = getattr(client, "bridge", None)
    if bridge is not None:
        groups.append({"params": list(bridge.net.parameters()), "lr": cfg.lr_backbone, "weight_decay": cfg.weight_decay})
        if getattr(client, "fuse_g", None) is not None and client.fuse_g.requires_grad:
            groups.append({"params": [client.fuse_g], "lr": cfg.lr_alpha or cfg.lr_film, "weight_decay": 0.0})
        bridge.net.train()
    opt = torch.optim.AdamW(groups)
    total = max(1, len(loader) * cfg.local_epochs)
    sched = _cosine_warmup(opt, max(1, int(cfg.warmup_ratio * total)), total)
    params = [p for g in groups for p in g["params"]]
    losses: List[float] = []
    held = getattr(client, "held", None)
    bridge_train_first = None
    try:
        client.model.train()
        for _ in range(cfg.local_epochs):
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                if client.conditioned:
                    node, graph = dense_embeddings(client, x, update=True)
                    client.film.update_embeddings(node, graph)
                fused = loss_fn is None and getattr(client, "fuse_g", None) is not None
                if fused:                                     # one pass of the shared network: its own loss below, and detached here
                    if bridge_train_first is None:
                        bridge_train_first = bool(bridge.net.training)
                    blog = bridge.net(x)
                    loss = F.cross_entropy(restrict_pixels(client.model(x) + client.fuse_g * blog.detach(), held), y)
                else:
                    loss = F.cross_entropy(restrict_pixels(client.model(x), held), y) if loss_fn is None else loss_fn(client.model, x, y)
                if client.conditioned:
                    loss = loss + client.film.aux_loss(y)
                if bridge is not None:                        # = DenseBridge.loss(x, y), from the same pass when fused
                    loss = loss + (F.cross_entropy(restrict_pixels(blog, bridge.held), y) if fused else bridge.loss(x, y))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                opt.step()
                sched.step()
                losses.append(loss.item())
    finally:
        if client.conditioned:
            client.film.remove_hooks()
    r = {"train_loss": float(np.mean(losses)) if losses else float("nan"), "alpha": client.film.get_alpha() if client.conditioned else 0.0, "steps": len(losses)}
    if bridge_train_first is not None:                   # F4b only: the gate and the shared network's mode at the round's first step
        r.update(fuse_g=float(client.fuse_g), bridge_train_first_step=bridge_train_first)
    return r


def bridge_logits(client):
    client.bridge.net.eval()
    return client.bridge.net


def evaluate_snapshot(client, data, cfg, global_ds, own_ds, snap) -> Dict:
    held = data.clients[client.client_id].held
    out = {}
    for name, ds in (("test", own_ds), ("global_test", global_ds)):
        out[name] = seg_metrics(forward_all(client, ds, cfg)[0], held)
        if snap.get("protos") is not None:
            protos, mask = snap["protos"].to(client.device).float(), snap["proto_mask"].to(client.device)
            pi = lambda x: proto_pixel_logits(client.model.features(x), protos, mask)
            out[f"{name}_proto"] = seg_metrics(forward_all(client, ds, cfg, predict=pi)[0], held)
        if getattr(client, "bridge", None) is not None:
            out[f"{name}_proxy"] = seg_metrics(forward_all(client, ds, cfg, predict=bridge_logits(client))[0], held)
        if hasattr(client.model, "forward_both"):
            out[f"{name}_global_head"] = seg_metrics(forward_all(client, ds, cfg, predict=lambda x: client.model.forward_both(x)[1])[0], held)
    return out


def final_evaluation(clients, data, cfg, out_dir: Path, best_round: List[int], extra: Dict) -> Dict:
    summary: Dict = {**extra, "best_round": best_round, "clients": {}}
    global_ds = data.global_test_dataset()
    for c in clients:
        own_ds = data.client_dataset(c.client_id, "test")
        entry: Dict = {"family": c.family, "n_train": c.n_train, "best_round": best_round[c.client_id], "n_held": int(data.clients[c.client_id].held[1:].sum())}
        for subdir, label in (("fed_best", "best"), ("fed_final", "final")):
            snap = load_snapshot(out_dir, subdir, c)
            if snap is not None and getattr(c, "fuse_g", None) is not None:
                c.fuse_g.data.copy_(snap["fuse_g"])
            if snap is None:
                continue
            res = evaluate_snapshot(c, data, cfg, global_ds, own_ds, snap)
            if label == "best":
                entry.update(res)
            else:
                entry["final"] = res
        summary["clients"][c.client_id] = entry
        print(f"client {c.client_id} ({c.family}) best@{best_round[c.client_id]} own miou best={entry['test']['miou']:.4f} final={entry['final']['test']['miou']:.4f} "
              f"global miou best={entry['global_test']['miou']:.4f} final={entry['final']['global_test']['miou']:.4f}", flush=True)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    (out_dir / "results" / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def peak_gb(device) -> float:
    return round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2) if device.type == "cuda" else 0.0


def main() -> None:
    args = parse_args()
    seed = 42 + args.fold if args.seed < 0 else args.seed
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    out_dir = Path(args.out_dir)
    for sub in ("results", "fed_best", "fed_final"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({**vars(args), "seed_used": seed}, indent=2))

    data = load_dense(args.npz, args.splits, args.fold, max_train_per_client=args.max_train_per_client)
    K = data.num_classes
    in_ch, img = data.pool_images.shape[-1], data.img
    families = [f.strip() for f in DENSE_ZOOS.get(args.zoo, args.zoo).split(",") if f.strip()]
    assert len(families) == len(data.clients), f"split has {len(data.clients)} clients, zoo has {len(families)}"
    cfg = TrainConfig(local_epochs=args.local_epochs, batch_size=args.batch_size, lr_backbone=args.lr_backbone, lr_gnn=args.lr_gnn, lr_film=args.lr_film, lr_alpha=args.lr_alpha,
                      weight_decay=args.weight_decay, wd_cond=args.wd_cond, grad_clip=args.grad_clip, warmup_ratio=args.warmup_ratio, num_workers=args.num_workers, augment=False)
    conditioned = args.method in ("nofed", "twostage")
    assert not args.restricted or conditioned, "--restricted is for the GNN arms"
    assert not args.proxy or conditioned, "--proxy is for the GNN arms"
    assert not args.proxy_fusion or (args.proxy and args.method == "twostage"), "--proxy-fusion is for twostage with --proxy (F4b)"
    assert not args.fuse_frozen or args.proxy_fusion, "--fuse-frozen needs --proxy-fusion"

    new_gnn = lambda: ModelGraphGNN(in_channels=N_STATIC + int(args.proxy) + 1 + N_STATS + K + 1, hidden=args.gnn_hidden, layers=args.gnn_layers,
                                    code_dim=2 * (args.port_rank + K), n_classes=K).to(device)
    server_gnn = new_gnn() if conditioned else None
    proxy0 = build_dense(args.proxy_family, K, in_ch).state_dict() if args.proxy else None
    clients: List[FederatedClient] = []
    if args.method == "pooled":
        families = families[:1] if args.zoo != "seg1" else ["unet4_32"]
    for k, family in enumerate(families):
        base = build_dense(family, K, in_ch)
        if args.method == "fedproto":
            base = ProtoDense(base, args.proto_dim, K)
        elif args.method == "fedmrl":
            base = MRLDense(base, build_dense(args.mrl_global, K, in_ch), K, d1=args.mrl_d1, d2=args.mrl_d2)
        model = base.to(device)
        pooled = args.method == "pooled"
        train_ds = data.pooled_dataset("train") if pooled else data.client_dataset(k, "train")
        c = FederatedClient(client_id=k, family=family, model=model, device=device, train_ds=train_ds, val_ds=data.pooled_dataset("val") if pooled else data.client_dataset(k, "val"), n_train=len(train_ds))
        c.n_pixel_classes = K + 1
        if conditioned:
            g = build_block_graph(model, family, device, in_ch, img, K, topology="hub")
            c.film = DensePortFiLM(g, port="evidence", rank=args.port_rank, hidden=args.gnn_hidden, readout_weight=args.readout_weight, seed=seed * 1000 + k).to(device)
            if args.no_cond:
                c.film.alpha.requires_grad_(False)
            c.probe = GraphProbe(g, model)
            if args.proxy:
                net = build_dense(args.proxy_family, K, in_ch).to(device)
                net.load_state_dict(proxy0)
                c.bridge = DenseBridge(net, build_block_graph(net, args.proxy_family, device, in_ch, img, K, topology="hub"))
                if args.proxy_fusion:
                    c.fuse_g = torch.nn.Parameter(torch.zeros((), device=device), requires_grad=not args.fuse_frozen)
                g = join_graphs(g, c.bridge.graph)
            c.graph = with_task_column(g)
            if args.restricted:
                held = torch.as_tensor(data.clients[k].held, device=device)
                c.held = c.film.held = held
                if args.proxy:
                    c.bridge.held = held
            c.gnn = new_gnn()
            c.gnn.load_state_dict(server_gnn.state_dict())
        clients.append(c)
        print(f"client {k}: {family:10s} params={count_params(model) / 1e6:6.3f}M train={c.n_train} val={len(c.val_ds)} test={len(data.clients[k].test_idx)} "
              f"held={int(data.clients[k].held[1:].sum())} graph_nodes={c.graph.num_nodes if c.graph else '-'}", flush=True)
    m = len(clients)
    weights = [float(c.n_train) for c in clients]
    (out_dir / "info.json").write_text(json.dumps({"families": families, "n_train": [c.n_train for c in clients], "params": [count_params(c.model) for c in clients],
                                                   "phi_params": sum(p.numel() for p in server_gnn.parameters()) if conditioned else 0}, indent=2))

    log: List[Dict] = []
    best_score, best_round = [float("inf")] * m, [0] * m
    clusters: List[List[int]] = [list(range(m))]
    acc_update = None
    protos = proto_mask = None
    mrl_state = None
    if args.method == "fedmrl":
        mrl_state = clients[0].model.global_state()
        for c in clients:
            c.model.load_global_state(mrl_state)
    t_start = time.time()

    def extra_of() -> Dict:
        return {"protos": protos, "proto_mask": proto_mask} if args.method == "fedproto" else {}

    def proto_loss(model, x, y, gp, gm):
        feats = model.features(x)
        loss = F.cross_entropy(model.head(feats), y)
        if gp is not None:
            rows, cls = pooled_class_features(feats, y)
            keep = gm[cls]
            if keep.any():
                loss = loss + args.proto_lambda * F.mse_loss(rows[keep], gp[cls[keep]])
        return loss

    def mrl_loss(model, x, y):
        out, out_g = model.forward_both(x)
        return F.cross_entropy(out, y) + F.cross_entropy(out_g, y)

    for t in range(1, args.rounds + 1):
        t0 = time.time()
        rec: Dict = {"round": t, "clients": {}}
        deltas = []
        sums, counts = torch.zeros(K + 1, args.proto_dim), torch.zeros(K + 1)
        for c in clients:
            phi0 = flat(c.gnn.state_dict()) if conditioned else None
            fn = None
            if args.method == "fedproto":
                gp, gm = (protos.to(device), proto_mask.to(device)) if protos is not None else (None, None)
                fn = lambda model, x, y, gp=gp, gm=gm: proto_loss(model, x, y, gp, gm)
            elif args.method == "fedmrl":
                c.model.load_global_state(mrl_state)
                fn = mrl_loss
            rec["clients"][c.client_id] = {"family": c.family, **dense_round(c, cfg, fn)}
            if conditioned:
                deltas.append(flat(c.gnn.state_dict()) - phi0)
            if args.method == "fedproto":
                c.model.eval()
                with torch.no_grad():
                    for x, y in DataLoader(c.train_ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers):
                        rows, cls = pooled_class_features(c.model.features(x.to(device)), y.to(device))
                        sums.index_add_(0, cls.cpu(), rows.cpu())
                        counts.index_add_(0, cls.cpu(), torch.ones(len(cls)))
                c.model.train()
        with torch.no_grad():
            if conditioned:
                rec["zeta"] = zeta_stats(deltas)
            if args.method == "twostage":
                D_t = torch.stack(deltas)
                acc_update = D_t if acc_update is None else acc_update + D_t
                if args.cluster_by in ("update", "random") and t % args.t_update == 0:
                    new, cos = update_clusters(acc_update.numpy(), max_clusters=args.max_clusters)
                    rec["update_clusters"] = new
                    clusters = new if args.cluster_by == "update" else random_like(new, rng)
                    acc_update = None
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
            if args.proxy and not args.no_proxy_share:
                avg = fedavg([c.bridge.net.state_dict() for c in clients], weights)
                for c in clients:
                    c.bridge.net.load_state_dict(avg)
            if args.method == "fedmrl":
                states = [c.model.global_state() for c in clients]
                total = sum(weights)
                mrl_state = {k2: sum(s[k2].float() * w for s, w in zip(states, weights)).div_(total).to(states[0][k2].dtype) for k2 in mrl_state}
                for c in clients:
                    c.model.load_global_state(mrl_state)
        for c in clients:                                  # selection after the round's averaging; FedProto's global prototypes of this round are saved with it
            conf, vl = forward_all(c, c.val_ds, cfg)
            sm = seg_metrics(conf)
            rec["clients"][c.client_id].update(val_loss=vl, val_miou=sm["miou"], val_fg_iou=sm["fg_iou"], val_pixel_accuracy=sm["pixel_accuracy"], val_fg_pred_share=sm["fg_pred_share"])
            if vl <= best_score[c.client_id]:
                best_score[c.client_id], best_round[c.client_id] = vl, t
                save_snapshot(out_dir, "fed_best", c, extra={**extra_of(), **({"fuse_g": c.fuse_g.detach()} if getattr(c, "fuse_g", None) is not None else {})})
        if args.method == "fedproto":
            protos, proto_mask = aggregate_prototypes(sums, counts)
        rec["clusters"], rec["seconds"], rec["peak_gb"] = clusters, round(time.time() - t0, 1), peak_gb(device)
        log.append(rec)
        (out_dir / "training_log.json").write_text(json.dumps(log))
        vl = " ".join(f"{c.client_id}:{rec['clients'][c.client_id]['val_loss']:.3f}" for c in clients)
        miou = np.nanmean([rec["clients"][c.client_id]["val_miou"] for c in clients])
        val_mean = lambda key: np.nanmean([rec["clients"][c.client_id][key] for c in clients])
        print(f"round {t:3d}/{args.rounds} val_loss[{vl}] val_miou={miou:.4f} val_fg_iou={val_mean('val_fg_iou'):.4f} val_pixel_accuracy={val_mean('val_pixel_accuracy'):.4f} "
              f"val_fg_pred_share={val_mean('val_fg_pred_share'):.4f} peak={rec['peak_gb']}GB ({rec['seconds']}s)", flush=True)

    for c in clients:
        save_snapshot(out_dir, "fed_final", c, extra={**extra_of(), **({"fuse_g": c.fuse_g.detach()} if getattr(c, "fuse_g", None) is not None else {})})
    train_seconds = round(time.time() - t_start, 1)
    summary = final_evaluation(clients, data, cfg, out_dir, best_round, {"method": args.method, "fold": args.fold, "zoo": args.zoo, "proxy": args.proxy, "restricted": args.restricted,
                                                                         "train_seconds": train_seconds, "peak_gb": peak_gb(device), "num_classes": K})
    print(f"DONE {out_dir} mean own miou {np.nanmean([summary['clients'][c.client_id]['test']['miou'] for c in clients]):.4f} "
          f"global miou {np.nanmean([summary['clients'][c.client_id]['global_test']['miou'] for c in clients]):.4f}", flush=True)


if __name__ == "__main__":
    main()
