"""Shared snapshot / final-evaluation helpers for all training entry points,
so every method writes the identical results layout:

    fed_best/client_k/snapshot.pt
    results/best/client_k_metrics_{test,global_test}.json
    results/summary.json
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from unifiedfl.data.pathmnist import FederatedData
from unifiedfl.evaluation.metrics import classification_metrics
from unifiedfl.training.losses import fuse_probs
from unifiedfl.training.trainer import FederatedClient, TrainConfig, evaluate_probs


def by_group_metrics(labels, probs, group, num_classes, pos_class=1):
    """Subgroup metrics for the equity table (HAM10000): accuracy / macro-AUC /
    positive-class recall (malignant sensitivity) within each protected group,
    plus the male-female gaps. `group` is aligned to the global-test order.
    Returns None-safe entries for empty groups."""
    group = np.asarray(group)
    preds = probs.argmax(axis=1)
    res: Dict = {}
    for g, gname in ((0, "female"), (1, "male")):
        mk = group == g
        if not mk.any():
            res[gname] = None
            continue
        sub = classification_metrics(labels[mk], probs[mk], num_classes)
        pos = labels[mk] == pos_class
        sub["pos_recall"] = (float((preds[mk][pos] == pos_class).mean())
                             if pos.any() else float("nan"))
        sub["n_pos"] = int(pos.sum())
        res[gname] = sub
    f, m = res.get("female"), res.get("male")
    if f and m:
        res["acc_gap"] = abs(m["accuracy"] - f["accuracy"])
        res["pos_recall_gap"] = abs(m["pos_recall"] - f["pos_recall"])
        res["auc_gap"] = abs(m["macro_auc"] - f["macro_auc"])
    return res


def save_snapshot(out_dir: Path, subdir: str, client: FederatedClient,
                  extra: Dict = None) -> None:
    cdir = out_dir / subdir / f"client_{client.client_id}"
    cdir.mkdir(parents=True, exist_ok=True)
    snap = {"model": client.model.state_dict()}
    if client.conditioned:
        snap["film"] = client.film.state_dict()
        snap["gnn"] = client.gnn.state_dict()
        if getattr(client, "probe", None) is not None and client.probe.mu is not None:
            snap["probe"] = client.probe.state()
        bridge = getattr(client, "bridge", None)
        if bridge is not None:
            snap["bridge"] = bridge.net.state_dict()
            snap["bridge_probe"] = bridge.probe.state()
    if extra:
        snap.update({k: v for k, v in extra.items() if v is not None})
    torch.save(snap, cdir / "snapshot.pt")


def load_snapshot(out_dir: Path, subdir: str, client: FederatedClient):
    """Load into the client; returns the raw snapshot dict (for extras like
    class prototypes) or None if absent."""
    path = out_dir / subdir / f"client_{client.client_id}" / "snapshot.pt"
    if not path.exists():
        return None
    snap = torch.load(path, map_location=client.device, weights_only=True)
    client.model.load_state_dict(snap["model"])
    if client.conditioned:
        client.film.load_state_dict(snap["film"])
        client.gnn.load_state_dict(snap["gnn"])
        if "probe" in snap and getattr(client, "probe", None) is not None:
            client.probe.load(snap["probe"])
        if "bridge" in snap:
            client.bridge.net.load_state_dict(snap["bridge"])
            client.bridge.probe.load(snap["bridge_probe"])
    return snap


def own_class_eval(clients, data, cfg, run_dir: Path, out_dir: Path, snapshot: str = "fed_best") -> None:
    """Post-hoc evaluation of a finished run on each client's own test, from its fed_best (or fed_final) snapshots: as trained, and with
    the predictions masked to the classes the client has training images of. Applied the same way to every arm. FedProto
    and FedTGP also get their prototype inference, the proxy of v2p and the global head of FedMRL their own scores. No training. Writes results/own_class_eval.json."""
    import numpy as np
    from torch.utils.data import DataLoader

    def both(labels, probs, held):
        masked = probs * held
        masked = masked / np.clip(masked.sum(1, keepdims=True), 1e-12, None)
        return {"standard": classification_metrics(labels, probs, data.num_classes),
                "masked": classification_metrics(labels, masked, data.num_classes)}

    res = {}
    for c in clients:
        snap = load_snapshot(run_dir, snapshot, c)
        if snap is None:
            res[c.client_id] = None
            continue
        held = (np.bincount(data.train_labels[data.clients[c.client_id].train_idx], minlength=data.num_classes) > 0).astype(float)
        ds = data.client_dataset(c.client_id, "test")
        pr = evaluate_probs(c, ds, cfg)
        entry = {"client": both(pr["labels"], pr["probs"], held), "n_test": int(len(pr["labels"])), "n_held": int(held.sum())}
        if snap.get("protos") is not None and hasattr(c.model, "features"):
            pp = evaluate_proto_probs(c, ds, cfg, snap["protos"], snap["proto_mask"])
            if pp["probs"].shape == pr["probs"].shape:
                entry["prototype"] = both(pp["labels"], pp["probs"], held)
        bridge = getattr(c, "bridge", None)
        if bridge is not None:
            bridge.net.eval()
            out = []
            with torch.no_grad():
                for x, _ in DataLoader(ds, batch_size=cfg.batch_size):
                    out.append(bridge.net(x.to(c.device)).softmax(-1).cpu().numpy())
            entry["proxy"] = both(pr["labels"], np.concatenate(out), held)
        if hasattr(c.model, "forward_both"):   # FedMRL: its global head on the shared part of the representation
            c.model.eval()                        # (the quantity of results/global_head_eval.json, here on the own test)
            out = []
            with torch.no_grad():
                for x, _ in DataLoader(ds, batch_size=cfg.batch_size):
                    out.append(c.model.forward_both(x.to(c.device))[1].float().softmax(-1).cpu().numpy())
            if out:
                entry["global_head"] = both(pr["labels"], np.concatenate(out), held)
        res[c.client_id] = entry
    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    (out_dir / "results" / "own_class_eval.json").write_text(json.dumps(res))


@torch.no_grad()
def evaluate_proto_probs(
    client: FederatedClient,
    dataset,
    cfg: TrainConfig,
    protos: torch.Tensor,        # (C, d)
    proto_mask: torch.Tensor,    # (C,) bool
):
    """FedProto-style prototype-distance inference: softmax over negative
    squared distances to the global prototypes. Lets a client predict classes
    it never observed (its head cannot). Runs under the client's conditioned
    forward when applicable."""
    import numpy as np
    from torch.utils.data import DataLoader

    from unifiedfl.models.graph_constructor import refresh_graph_features

    device = client.device
    protos = protos.to(device).float()
    neg_inf = torch.full((protos.shape[0],), -1e9, device=device)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=cfg.num_workers)
    hooked_here = False
    if client.conditioned and not client.film._hook_handles:
        refresh_graph_features(client.graph, getattr(client, "func_stats", None))
        node_emb, graph_emb = client.gnn(client.graph.data)
        client.film.register_hooks(
            client.model, node_emb, client.graph.layer_to_node_idx, graph_emb)
        hooked_here = True
    was_training = client.model.training
    client.model.eval()
    probs, labels = [], []
    try:
        for x, y in loader:
            f = client.model.features(x.to(device)).float()      # (B, d)
            d2 = torch.cdist(f, protos).pow(2)                    # (B, C)
            logits = torch.where(proto_mask.to(device), -d2, neg_inf)
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            labels.append(y.numpy())
    finally:
        if hooked_here:
            client.film.remove_hooks()
        if was_training:
            client.model.train()
    # A client's local shard can be empty under extreme skew (alpha=0.1 starves
    # the smallest client to 0 test samples) -> the loader yields no batches.
    # Mirror evaluate_probs' guard so the run still completes; its global-test
    # evaluation, which is what the sweep tables report, remains valid.
    return {
        "probs": (np.concatenate(probs) if probs
                  else np.zeros((0, protos.shape[0]))),
        "labels": (np.concatenate(labels) if labels
                   else np.zeros((0,), dtype=np.int64)),
    }


def final_evaluation(
    clients: List[FederatedClient],
    data: FederatedData,
    cfg: TrainConfig,
    out_dir: Path,
    best_round: List[int],
    summary_extra: Dict,
) -> Dict:
    """Load each client's best snapshot and evaluate on its local test shard
    and the full official (global) test split."""
    summary: Dict = {**summary_extra, "best_round": best_round, "clients": {}}
    global_ds = data.global_test_dataset()
    # Protected attribute for the equity table (HAM10000 only); aligned to the
    # global-test order. Absent on PathMNIST -> subgroup metrics skipped.
    group = getattr(data, "sex_test", None)
    for client in clients:
        entry: Dict = {"family": client.family, "n_train": client.n_train,
                       "best_round": best_round[client.client_id]}
        # Evaluate both snapshots when available: "best" (val-selected) and
        # "final" (last round — immune to val-selection saturation).
        for subdir, label in [("fed_best", "best"), ("fed_final", "final")]:
            snap = load_snapshot(out_dir, subdir, client)
            if snap is None:
                continue
            (out_dir / "results" / label).mkdir(parents=True, exist_ok=True)
            protos = snap.get("protos")
            proto_mask = snap.get("proto_mask")
            out = {}
            for name, ds in [("test", data.client_dataset(client.client_id, "test")),
                             ("global_test", global_ds)]:
                pred = evaluate_probs(client, ds, cfg)
                m = classification_metrics(pred["labels"], pred["probs"],
                                           data.num_classes)
                out[name] = m
                if name == "global_test" and group is not None:
                    out["global_test_by_sex"] = by_group_metrics(
                        pred["labels"], pred["probs"], group, data.num_classes)
                path = (out_dir / "results" / label /
                        f"client_{client.client_id}_metrics_{name}.json")
                path.write_text(json.dumps(
                    {**m, "family": client.family,
                     "best_round": best_round[client.client_id]}, indent=2))
                # Prototype-distance inference (fedproto/unifiedproto): can
                # predict classes the client's head has never seen.
                if protos is not None and hasattr(client.model, "features"):
                    pp = evaluate_proto_probs(client, ds, cfg, protos,
                                              proto_mask)
                    out[f"{name}_proto"] = classification_metrics(
                        pp["labels"], pp["probs"], data.num_classes)
                    if name == "global_test" and group is not None:
                        out["global_test_proto_by_sex"] = by_group_metrics(
                            pp["labels"], pp["probs"], group, data.num_classes)
                    # Head + prototype fusion: the head is accurate but
                    # majority-biased, prototype inference is balanced but
                    # blunter. Shapes differ only when the shard is empty.
                    if pred["probs"].shape == pp["probs"].shape:
                        fused = fuse_probs(pred["probs"], pp["probs"])
                        out[f"{name}_fused"] = classification_metrics(
                            pp["labels"], fused, data.num_classes)
                        if name == "global_test" and group is not None:
                            out["global_test_fused_by_sex"] = by_group_metrics(
                                pp["labels"], fused, group, data.num_classes)
            if label == "best":
                entry.update(out)                # backward-compatible layout
            else:
                entry["final"] = out
        summary["clients"][client.client_id] = entry
        gbest = entry.get("global_test", {}).get("accuracy", float("nan"))
        gfin = entry.get("final", {}).get("global_test", {}).get("accuracy",
                                                                 float("nan"))
        print(f"client {client.client_id} ({client.family}) "
              f"best@{best_round[client.client_id]}"
              f"  global acc best={gbest:.4f} final={gfin:.4f}")
    (out_dir / "results" / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
