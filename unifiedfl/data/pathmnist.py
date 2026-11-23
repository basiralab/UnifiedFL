"""PathMNIST loading + Dirichlet non-IID client partitioning.

Partition design: one proportion matrix P of shape (n_classes, n_clients) is
drawn once per (alpha, fracs, seed) and applied to the official train, val,
AND test splits, so every client's three shards share one label distribution:

    P[c] ~ Dirichlet(alpha * fracs * n_clients)

so E[P[c, k]] = fracs[k]: `fracs` sets expected client sizes (the resource
axis), `alpha` sets label skew (the data-heterogeneity axis; with uniform
fracs the concentration reduces to the standard Dir(alpha) convention —
alpha -> inf is IID, alpha -> 0 concentrates each class on few clients).

Each client evaluates on (a) its matched test shard ("local test") and
(b) the full official test split ("global test").
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


class ImageClsDataset(Dataset):
    """uint8 HWC images + int labels -> normalized CHW float tensors."""

    def __init__(
        self,
        images: np.ndarray,          # (N, H, W, C) uint8
        labels: np.ndarray,          # (N,) int
        mean: np.ndarray,            # (C,) float, in [0,1] units
        std: np.ndarray,             # (C,) float
        augment: bool = False,
    ) -> None:
        assert len(images) == len(labels)
        self.images = images
        self.labels = labels.astype(np.int64)
        self.mean = mean.astype(np.float32).reshape(-1, 1, 1)
        self.std = std.astype(np.float32).reshape(-1, 1, 1)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img = self.images[idx]
        if self.augment:
            if np.random.rand() < 0.5:
                img = img[:, ::-1]      # horizontal flip
            if np.random.rand() < 0.5:
                img = img[::-1, :]      # vertical flip (histopathology-safe)
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        x = (x - self.mean) / self.std
        return x, int(self.labels[idx])


@dataclass
class ClientShards:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray               # local (distribution-matched) test shard


@dataclass
class FederatedData:
    train_images: np.ndarray
    train_labels: np.ndarray
    val_images: np.ndarray
    val_labels: np.ndarray
    test_images: np.ndarray
    test_labels: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    num_classes: int
    clients: List[ClientShards]
    proportions: np.ndarray            # (n_classes, n_clients)
    public_idx: np.ndarray = None      # train indices held out BEFORE partitioning
                                       # (FedMD distillation substrate; disjoint
                                       # from every client shard)

    def client_dataset(self, k: int, split: str, augment: bool = False) -> ImageClsDataset:
        shard = self.clients[k]
        if split == "train":
            imgs, labs, idx = self.train_images, self.train_labels, shard.train_idx
        elif split == "val":
            imgs, labs, idx = self.val_images, self.val_labels, shard.val_idx
        elif split == "test":
            imgs, labs, idx = self.test_images, self.test_labels, shard.test_idx
        else:
            raise ValueError(split)
        return ImageClsDataset(imgs[idx], labs[idx], self.mean, self.std, augment=augment)

    def global_test_dataset(self) -> ImageClsDataset:
        return ImageClsDataset(
            self.test_images, self.test_labels, self.mean, self.std, augment=False
        )

    def public_dataset(self) -> ImageClsDataset:
        assert self.public_idx is not None and len(self.public_idx), \
            "no public split — pass public_size to load_federated_pathmnist"
        return ImageClsDataset(
            self.train_images[self.public_idx], self.train_labels[self.public_idx],
            self.mean, self.std, augment=False,
        )

    def pooled_dataset(self, split: str, augment: bool = False) -> ImageClsDataset:
        """Union of all client shards (privacy-violating centralized baseline;
        excludes the public split by construction)."""
        if split == "train":
            imgs, labs = self.train_images, self.train_labels
            idx = np.concatenate([c.train_idx for c in self.clients])
        elif split == "val":
            imgs, labs = self.val_images, self.val_labels
            idx = np.concatenate([c.val_idx for c in self.clients])
        else:
            raise ValueError(split)
        return ImageClsDataset(imgs[idx], labs[idx], self.mean, self.std, augment=augment)


def dirichlet_proportions(
    n_classes: int,
    n_clients: int,
    alpha: float,
    fracs: Sequence[float],
    rng: np.random.Generator,
) -> np.ndarray:
    fr = np.asarray(fracs, dtype=np.float64)
    assert len(fr) == n_clients and abs(fr.sum() - 1.0) < 1e-6, "fracs must sum to 1"
    conc = np.maximum(alpha * fr * n_clients, 1e-8)
    return rng.dirichlet(conc, size=n_classes)          # (n_classes, n_clients)


def partition_by_proportions(
    labels: np.ndarray,
    P: np.ndarray,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """Split indices of each class across clients by P[c]; returns per-client
    index arrays (shuffled)."""
    n_classes, n_clients = P.shape
    per_client: List[List[np.ndarray]] = [[] for _ in range(n_clients)]
    for c in range(n_classes):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        # cumulative cut points; last client absorbs rounding remainder
        cuts = (np.cumsum(P[c])[:-1] * len(idx)).astype(int)
        for k, part in enumerate(np.split(idx, cuts)):
            per_client[k].append(part)
    out = []
    for k in range(n_clients):
        merged = np.concatenate(per_client[k]) if per_client[k] else np.array([], dtype=int)
        rng.shuffle(merged)
        out.append(merged)
    return out


def load_federated_pathmnist(
    npz_path: str,
    n_clients: int,
    alpha: float,
    fracs: Sequence[float],
    seed: int = 42,
    public_size: int = 0,
) -> FederatedData:
    z = np.load(npz_path)
    tr_x, tr_y = z["train_images"], z["train_labels"].ravel().astype(np.int64)
    va_x, va_y = z["val_images"], z["val_labels"].ravel().astype(np.int64)
    te_x, te_y = z["test_images"], z["test_labels"].ravel().astype(np.int64)
    num_classes = int(tr_y.max()) + 1

    # Normalization stats from the training split (subsample for speed).
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(tr_x), size=min(20000, len(tr_x)), replace=False)
    sample = tr_x[sub].astype(np.float32) / 255.0
    mean = sample.mean(axis=(0, 1, 2))
    std = sample.std(axis=(0, 1, 2)) + 1e-6

    # Optional public split, held out BEFORE partitioning so it is disjoint
    # from every client shard. Class-balanced draw; the same for all methods
    # at a given seed (drawn even when unused, to keep partitions comparable).
    public_idx = np.array([], dtype=np.int64)
    part_labels = tr_y
    if public_size > 0:
        per_class = public_size // num_classes
        picks = []
        for c in range(num_classes):
            cidx = np.flatnonzero(tr_y == c)
            picks.append(rng.choice(cidx, size=min(per_class, len(cidx)), replace=False))
        public_idx = np.sort(np.concatenate(picks))
        part_labels = tr_y.copy()
        part_labels[public_idx] = -1        # excluded from every class's pool

    P = dirichlet_proportions(num_classes, n_clients, alpha, fracs, rng)
    tr_parts = partition_by_proportions(part_labels, P, rng)
    va_parts = partition_by_proportions(va_y, P, rng)
    te_parts = partition_by_proportions(te_y, P, rng)

    clients = [
        ClientShards(train_idx=tr_parts[k], val_idx=va_parts[k], test_idx=te_parts[k])
        for k in range(n_clients)
    ]
    return FederatedData(
        train_images=tr_x, train_labels=tr_y,
        val_images=va_x, val_labels=va_y,
        test_images=te_x, test_labels=te_y,
        mean=mean, std=std, num_classes=num_classes,
        clients=clients, proportions=P, public_idx=public_idx,
    )
