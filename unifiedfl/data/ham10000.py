"""HAM10000 (ISIC-2019 subset) loading + Dirichlet non-IID client partitioning.

Second dataset for UnifiedMedFL. Task: **binary** malignant {mel, bcc, akiec}
vs benign {nv, bkl, vasc, df}. A protected attribute `sex` (0=female, 1=male)
travels alongside the label so the equity table (PES/KTI-style subgroup gaps)
can be computed without any external skin-tone dataset — PathMNIST has no such
attribute, so this is the equity angle HAM uniquely contributes.

Why binary and not 7-class dx: under the canonical partition (5 clients, fracs
0.05/0.10/0.20/0.30/0.35, Dirichlet alpha=0.3) the rare dx classes (df=115,
vasc=142, akiec=327 images) collapse — the FedMD public hold-out alone erases
them, and per-client train support hits zero for 27-100% of clients, so 7-class
per-class recall and 7-class x sex equity cells are unreportable. Malignant vs
benign keeps ~387 test malignancies (reliable recall + populated 2x2 equity)
while STILL exhibiting missing-support: malignant is absent from ~27% of client
training pools at alpha=0.3 — exactly the regime prototype-distance inference
targets ("a client that never trained on a malignant lesion still flags cancer
via the shared prototype"). See scratchpad/ham_support_check.py for the counts.

Leakage guard: HAM has up to 6 images per lesion (26% of lesions have >1). The
train/val/test split is grouped by lesion AND held FIXED across method seeds, so
every method reports on one identical global test; only the Dirichlet client
partition (and the FedMD public draw) varies with `seed`. This mirrors
pathmnist.py, where train/val/test are official fixed splits.

Images are cached once at 28x28 (matching the PathMNIST model zoo — zero model
changes) next to the source res64 cache.
"""
from __future__ import annotations

import csv
import os
from typing import List, Sequence

import numpy as np

from unifiedfl.data.pathmnist import (
    ClientShards,
    FederatedData,
    dirichlet_proportions,
    partition_by_proportions,
)

# --------------------------------------------------------------------------- #
# sources (already on disk)
# --------------------------------------------------------------------------- #
RES64_CACHE = "data/ham_cache_res64.npz"
METADATA = "data/metadata.tab"
DEFAULT_DATA = "data/ham10000_28.npz"

MALIGNANT = {"mel", "bcc", "akiec"}  # benign = nv, bkl, vasc, df
SPLIT_SEED = 0                        # FIXED — the global test must not move
SPLIT_FRACS = (0.6, 0.2, 0.2)         # train / val / test at the lesion level


# --------------------------------------------------------------------------- #
# 28x28 cache builder (CPU, one-time; derived from the res64 cache)
# --------------------------------------------------------------------------- #
def _read_meta():
    """image_id -> (binary y malignant, sex a: 0=female 1=male)."""
    y, a = {}, {}
    with open(METADATA) as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            iid = row["image_id"].strip().strip('"')
            dx = row["dx"].strip().strip('"')
            sex = row["sex"].strip().strip('"')
            y[iid] = 1 if dx in MALIGNANT else 0
            a[iid] = 1 if sex == "male" else 0
    return y, a


def build_cache(out_path: str = DEFAULT_DATA) -> str:
    """Downsample res64 -> 28x28 and attach binary y + sex a + lesion ids."""
    import torch
    import torch.nn.functional as F

    z = np.load(RES64_CACHE, allow_pickle=True)
    imgs64 = z["images"]                       # (N,64,64,3) uint8
    lesion = z["lesion"].astype(np.int64)
    image_id = [str(s) for s in z["image_id"]]

    ymap, amap = _read_meta()
    y = np.array([ymap[i] for i in image_id], dtype=np.int64)
    a = np.array([amap[i] for i in image_id], dtype=np.int64)

    t = torch.from_numpy(imgs64).permute(0, 3, 1, 2).float()
    t28 = F.interpolate(t, size=(28, 28), mode="bilinear", align_corners=False)
    imgs28 = t28.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, images=imgs28, y=y, a=a, lesion=lesion)
    print(f"[ham10000] wrote {out_path}  images={imgs28.shape}  "
          f"malignant={y.mean():.3f}  male={a.mean():.3f}")
    return out_path


# --------------------------------------------------------------------------- #
# grouped (by lesion) + stratified (by label) split — deterministic, FIXED seed
# --------------------------------------------------------------------------- #
def _grouped_split(labels: np.ndarray, lesion: np.ndarray,
                   seed: int, fracs: Sequence[float]):
    """Return boolean (train, val, test) masks over image index; no lesion is
    shared across splits."""
    # per-lesion majority label (deterministic order)
    order = np.argsort(lesion, kind="stable")
    les_sorted = lesion[order]
    lab_sorted = labels[order]
    bounds = np.flatnonzero(np.diff(les_sorted)) + 1
    groups = np.split(np.arange(len(les_sorted)), bounds)
    les_ids = np.array([les_sorted[g[0]] for g in groups])
    les_lab = np.array([int(round(lab_sorted[g].mean())) for g in groups])

    rng = np.random.RandomState(seed)
    train, val, test = set(), set(), set()
    for c in np.unique(les_lab):
        sel = les_ids[les_lab == c]
        sel = sel[rng.permutation(len(sel))]
        n = len(sel)
        n_tr = int(round(fracs[0] * n))
        n_va = int(round(fracs[1] * n))
        train.update(sel[:n_tr].tolist())
        val.update(sel[n_tr:n_tr + n_va].tolist())
        test.update(sel[n_tr + n_va:].tolist())
    tr = np.array([l in train for l in lesion])
    va = np.array([l in val for l in lesion])
    te = np.array([l in test for l in lesion])
    assert not (tr & va).any() and not (tr & te).any() and not (va & te).any()
    assert (tr | va | te).all()
    return tr, va, te


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def load_federated_ham10000(
    npz_path: str,
    n_clients: int,
    alpha: float,
    fracs: Sequence[float],
    seed: int = 42,
    public_size: int = 0,
) -> FederatedData:
    """Drop-in analogue of load_federated_pathmnist. Returns FederatedData with
    two extra attributes threaded on for equity analysis:
        .sex_train / .sex_val / .sex_test   (0=female 1=male, per split)
    """
    if not os.path.exists(npz_path):
        build_cache(npz_path)
    z = np.load(npz_path, allow_pickle=True)
    images = z["images"]                       # (N,28,28,3) uint8
    y = z["y"].astype(np.int64)
    a = z["a"].astype(np.int64)                # sex
    lesion = z["lesion"].astype(np.int64)
    num_classes = int(y.max()) + 1             # == 2

    # FIXED lesion-grouped split -> one global test for every seed/method.
    tr_m, va_m, te_m = _grouped_split(y, lesion, SPLIT_SEED, SPLIT_FRACS)
    tr_x, tr_y, tr_a = images[tr_m], y[tr_m], a[tr_m]
    va_x, va_y, va_a = images[va_m], y[va_m], a[va_m]
    te_x, te_y, te_a = images[te_m], y[te_m], a[te_m]

    rng = np.random.default_rng(seed)
    sample = tr_x.astype(np.float32) / 255.0
    mean = sample.mean(axis=(0, 1, 2))
    std = sample.std(axis=(0, 1, 2)) + 1e-6

    # FedMD public split: class-balanced, held out from TRAIN before partition.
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
        part_labels[public_idx] = -1

    # One proportion matrix applied to all three splits (mirrors pathmnist).
    P = dirichlet_proportions(num_classes, n_clients, alpha, fracs, rng)
    tr_parts = partition_by_proportions(part_labels, P, rng)
    va_parts = partition_by_proportions(va_y, P, rng)
    te_parts = partition_by_proportions(te_y, P, rng)

    clients = [
        ClientShards(train_idx=tr_parts[k], val_idx=va_parts[k], test_idx=te_parts[k])
        for k in range(n_clients)
    ]
    fd = FederatedData(
        train_images=tr_x, train_labels=tr_y,
        val_images=va_x, val_labels=va_y,
        test_images=te_x, test_labels=te_y,
        mean=mean, std=std, num_classes=num_classes,
        clients=clients, proportions=P, public_idx=public_idx,
    )
    # extra: protected attribute per split (dataclass is not frozen)
    fd.sex_train, fd.sex_val, fd.sex_test = tr_a, va_a, te_a
    return fd


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--out", default=DEFAULT_DATA)
    args = ap.parse_args()
    if args.build:
        build_cache(args.out)
    d = load_federated_ham10000(args.out, n_clients=5, alpha=0.3,
                                fracs=(0.05, 0.10, 0.20, 0.30, 0.35),
                                seed=42, public_size=1200)
    print("num_classes:", d.num_classes)
    print("train/val/test:", len(d.train_labels), len(d.val_labels), len(d.test_labels))
    print("global-test malignant:", round(float(d.test_labels.mean()), 3),
          " test male:", round(float(d.sex_test.mean()), 3))
    print("public size:", len(d.public_idx))
    for k, c in enumerate(d.clients):
        yk = d.train_labels[c.train_idx]
        print(f"  client{k}: n_train={len(c.train_idx):4d} "
              f"malignant={int((yk==1).sum()):3d} benign={int((yk==0).sum()):4d}")
