"""MIMIC-CXR loading + Dirichlet non-IID client partitioning.

Third dataset for UnifiedMedFL — a real chest-radiograph modality, distinct from
PathMNIST (histopathology) and HAM10000 (dermatoscopy). Task: BINARY finding
detection, so the whole single-label pipeline (CE, prototype channel, balanced
softmax, macro-F1/AUC) applies unchanged, exactly as for HAM. Chest X-ray is
natively multi-label; we reduce to one binary target (native multi-label would
break prototype-distance inference, which assumes one class per sample).

Source: `cache_mimic.npz` (40,000 studies, 224x224 GRAYSCALE, six binary
CheXbert findings; one image per patient, so no leakage grouping is needed).
This is the normal-enriched Kaggle subset — every finding is rare (~1-12%), so
the Dirichlet alpha must be high (>=1.0) to avoid the all-negative-shard collapse
that broke HAM at alpha=0.3. No demographics in this cache (unlike HAM's sex),
so there is no equity-by-attribute channel here.

TARGET options (set via load_federated_mimiccxr(..., target=...)):
  - a single finding name (default "cardiomegaly": ~12% prevalence, and the
    cleanest signal at low resolution since cardiac silhouette is a global
    feature); or
  - "abnormal": any of the six findings vs none (~29% prevalence, partition-
    robust, but a noisier label at 28px because subtle findings vanish).

Images are grayscale 224x224 -> resized to 28x28 and replicated to 3 channels
(the zoo expects 3ch/28px — a true drop-in). Cache built once next to the source.
"""
from __future__ import annotations

import os
from typing import List, Sequence

import numpy as np

from unifiedfl.data.pathmnist import (
    ClientShards,
    FederatedData,
    dirichlet_proportions,
    partition_by_proportions,
)

SRC_CACHE = "data/cache_mimic.npz"
FINDINGS = ["pleural_effusion", "cardiomegaly", "edema",
            "consolidation", "atelectasis", "pneumothorax"]
DEFAULT_TARGET = "cardiomegaly"
SPLIT_SEED = 0
SPLIT_FRACS = (0.6, 0.2, 0.2)


def _cache_path(target: str) -> str:
    return f"data/mimic_cxr_28_{target}.npz"


def build_cache(target: str = DEFAULT_TARGET, out_path: str | None = None) -> str:
    """Downsample 224->28, grayscale->3ch, binary label for `target`."""
    import torch
    import torch.nn.functional as F

    out_path = out_path or _cache_path(target)
    z = np.load(SRC_CACHE, allow_pickle=True)
    X = z["X"]                                    # (N,224,224) uint8
    if target == "abnormal":
        y = (np.stack([z[f"y_{f}"] for f in FINDINGS], 1).sum(1) > 0).astype(np.int64)
    else:
        assert target in FINDINGS, f"unknown target {target}"
        y = z[f"y_{target}"].astype(np.int64)

    N = len(X)
    out = np.zeros((N, 28, 28, 3), dtype=np.uint8)
    for i in range(0, N, 2000):                   # chunked to bound memory
        chunk = torch.from_numpy(X[i:i + 2000]).float().unsqueeze(1)   # (b,1,224,224)
        r = F.interpolate(chunk, size=(28, 28), mode="bilinear", align_corners=False)
        r = r.round().clamp(0, 255).byte().squeeze(1)                  # (b,28,28)
        out[i:i + 2000] = r.unsqueeze(-1).repeat(1, 1, 1, 3).numpy()   # 3ch replicate

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, images=out, y=y)
    print(f"[mimiccxr] wrote {out_path}  images={out.shape}  "
          f"target={target}  positive={y.mean():.3f}")
    return out_path


def _stratified_split(labels: np.ndarray, seed: int, fracs: Sequence[float]):
    """Fixed stratified random split (one study per patient — no grouping)."""
    rng = np.random.RandomState(seed)
    tr = np.zeros(len(labels), bool); va = np.zeros(len(labels), bool); te = np.zeros(len(labels), bool)
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        idx = idx[rng.permutation(len(idx))]
        n = len(idx); n_tr = int(round(fracs[0] * n)); n_va = int(round(fracs[1] * n))
        tr[idx[:n_tr]] = True; va[idx[n_tr:n_tr + n_va]] = True; te[idx[n_tr + n_va:]] = True
    assert (tr | va | te).all() and not (tr & te).any()
    return tr, va, te


def load_federated_mimiccxr(
    npz_path: str,
    n_clients: int,
    alpha: float,
    fracs: Sequence[float],
    seed: int = 42,
    public_size: int = 0,
    target: str = DEFAULT_TARGET,
) -> FederatedData:
    """Drop-in analogue of load_federated_pathmnist for MIMIC-CXR (binary)."""
    if not os.path.exists(npz_path):
        build_cache(target, npz_path)
    z = np.load(npz_path, allow_pickle=True)
    images = z["images"]                          # (N,28,28,3) uint8
    y = z["y"].astype(np.int64)
    num_classes = int(y.max()) + 1                # == 2

    tr_m, va_m, te_m = _stratified_split(y, SPLIT_SEED, SPLIT_FRACS)
    tr_x, tr_y = images[tr_m], y[tr_m]
    va_x, va_y = images[va_m], y[va_m]
    te_x, te_y = images[te_m], y[te_m]

    rng = np.random.default_rng(seed)
    sample = tr_x.astype(np.float32) / 255.0
    mean = sample.mean(axis=(0, 1, 2)); std = sample.std(axis=(0, 1, 2)) + 1e-6

    public_idx = np.array([], dtype=np.int64)
    part_labels = tr_y
    if public_size > 0:
        per_class = public_size // num_classes
        picks = []
        for c in range(num_classes):
            cidx = np.flatnonzero(tr_y == c)
            picks.append(rng.choice(cidx, size=min(per_class, len(cidx)), replace=False))
        public_idx = np.sort(np.concatenate(picks))
        part_labels = tr_y.copy(); part_labels[public_idx] = -1

    P = dirichlet_proportions(num_classes, n_clients, alpha, fracs, rng)
    tr_parts = partition_by_proportions(part_labels, P, rng)
    va_parts = partition_by_proportions(va_y, P, rng)
    te_parts = partition_by_proportions(te_y, P, rng)
    clients = [ClientShards(train_idx=tr_parts[k], val_idx=va_parts[k], test_idx=te_parts[k])
               for k in range(n_clients)]
    return FederatedData(
        train_images=tr_x, train_labels=tr_y, val_images=va_x, val_labels=va_y,
        test_images=te_x, test_labels=te_y, mean=mean, std=std,
        num_classes=num_classes, clients=clients, proportions=P, public_idx=public_idx,
    )


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--target", default=DEFAULT_TARGET)
    args = ap.parse_args()
    path = _cache_path(args.target)
    if args.build:
        build_cache(args.target, path)
    d = load_federated_mimiccxr(path, 5, 1.0, (0.05, 0.10, 0.20, 0.30, 0.35),
                                seed=42, target=args.target)
    print("num_classes:", d.num_classes,
          "train/val/test:", len(d.train_labels), len(d.val_labels), len(d.test_labels))
    print("global-test positive rate:", round(float(d.test_labels.mean()), 3))
    for k, c in enumerate(d.clients):
        yk = d.train_labels[c.train_idx]
        print(f"  client{k}: n={len(c.train_idx):5d} pos={int((yk==1).sum()):4d} neg={int((yk==0).sum()):5d}")
