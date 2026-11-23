"""MedMNIST with 3-fold cross-validation and feature-clustered (non-IID) clients.

Protocol (the paper's Methods):
  * the official train and val splits are pooled and cut into 3 stratified folds;
    in fold f, fold f is the validation pool and the other two folds are the
    training pool; the official test split is kept for testing;
  * non-IID clients: ResNet-18 (ImageNet) embeddings of every image -> PCA to 128
    dims (fit on the fold's training pool) -> k-means with k = #clients on the
    training pool; cluster k is client k. Validation and test images go to the
    client whose centroid is nearest, so every client selects its model on, and
    is tested on, its own distribution ("local test"); every client is also
    tested on the full official test split ("global test");
  * minimum client size: k-means can leave a client with a handful of images on a
    small dataset (BreastMNIST: 2 training images). Every split therefore gives each
    client at least min_frac x the even share (n / #clients); the images moved to
    an undersized client are those whose distance to its centroid exceeds the
    distance to their own centroid the least (min_frac 0.3; the PathMNIST pilot
    splits already satisfy it, smallest shares 0.66 / 0.66 / 0.36 of even);
  * IID clients: uniform random shards with the same sizes as the non-IID ones.

Splits are computed once by ``make_splits`` (needs torchvision + scikit-learn) and
cached in an .npz; training only needs numpy (``load_federated_kfold``).
Images stay uint8 HWC, the layout ``FederatedData`` expects.
"""
from __future__ import annotations

import argparse
from typing import List

import numpy as np

from unifiedfl.data.pathmnist import ClientShards, FederatedData

MIN_VAL = 10   # clients with fewer validation images select on the whole validation pool


def _load(npz_path: str):
    z = np.load(npz_path)
    out = {}
    for s in ("train", "val", "test"):
        x = z[f"{s}_images"]
        if x.ndim == 3:
            x = x[..., None]                      # grayscale -> (N, H, W, 1)
        out[s] = (x, z[f"{s}_labels"].reshape(len(x), -1)[:, 0].astype(np.int64))
    return out


def _embed(x: np.ndarray, device: str) -> np.ndarray:
    import torch
    import torchvision
    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    feats = []
    with torch.no_grad():
        for i in range(0, len(x), 512):
            b = torch.tensor(x[i:i + 512], device=device).permute(0, 3, 1, 2).float() / 255.0
            if b.shape[1] == 1:
                b = b.repeat(1, 3, 1, 1)
            b = torch.nn.functional.interpolate(b, size=64, mode="bilinear", align_corners=False)
            feats.append(net((b - mean) / std).cpu())
    return torch.cat(feats).numpy()


def floor_assign(dist: np.ndarray, min_size: int) -> np.ndarray:
    """Nearest-centroid labels (n, k distances), then the cheapest moves until every
    cluster holds at least min_size points."""
    n, k = dist.shape
    min_size = min(int(min_size), n // k)
    lab = dist.argmin(1)
    counts = np.bincount(lab, minlength=k)
    rows = np.arange(n)
    while counts.min() < min_size:
        c = int(counts.argmin())
        movable = (counts[lab] > min_size) & (lab != c)
        cost = np.where(movable, dist[:, c] - dist[rows, lab], np.inf)
        i = int(cost.argmin())
        counts[lab[i]] -= 1
        lab[i] = c
        counts[c] += 1
    return lab


def make_splits(npz_path: str, out_path: str, n_clients: int, n_folds: int = 3,
                seed: int = 0, device: str = "cuda", min_frac: float = 0.3) -> None:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.model_selection import StratifiedKFold
    d = _load(npz_path)
    pool_x = np.concatenate([d["train"][0], d["val"][0]])
    pool_y = np.concatenate([d["train"][1], d["val"][1]])
    te_x = d["test"][0]
    e_pool, e_te = _embed(pool_x, device), _embed(te_x, device)
    rng = np.random.default_rng(seed)
    save = {"n_clients": n_clients, "n_folds": n_folds, "min_frac": min_frac}
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for f, (tr, va) in enumerate(skf.split(pool_x, pool_y)):
        pca = PCA(n_components=min(128, len(tr) - 1), random_state=seed).fit(e_pool[tr])
        km = KMeans(n_clusters=n_clients, n_init=10, random_state=seed + f).fit(pca.transform(e_pool[tr]))
        base = {"train": tr, "val": va, "test": np.arange(len(te_x))}
        emb = {"train": e_pool[tr], "val": e_pool[va], "test": e_te}
        lab = {sp: floor_assign(km.transform(pca.transform(emb[sp])), int(np.ceil(min_frac * len(base[sp]) / n_clients)))
               for sp in base}
        for split in ("train", "val", "test"):
            for k in range(n_clients):
                save[f"f{f}_noniid_{split}_c{k}"] = base[split][lab[split] == k]
            sizes = [int((lab[split] == k).sum()) for k in range(n_clients)]
            perm = rng.permutation(base[split])
            for k, part in enumerate(np.split(perm, np.cumsum(sizes)[:-1])):
                save[f"f{f}_iid_{split}_c{k}"] = part
    np.savez(out_path, **save)


def load_federated_kfold(npz_path: str, split_path: str, fold: int, kind: str = "noniid",
                         max_train_per_client: int = 0) -> FederatedData:
    d = _load(npz_path)
    pool_x = np.concatenate([d["train"][0], d["val"][0]])
    pool_y = np.concatenate([d["train"][1], d["val"][1]])
    te_x, te_y = d["test"]
    s = np.load(split_path)
    m = int(s["n_clients"])
    clients: List[ClientShards] = []
    val_pool = np.concatenate([s[f"f{fold}_{kind}_val_c{k}"] for k in range(m)])
    for k in range(m):
        tr = s[f"f{fold}_{kind}_train_c{k}"]
        if max_train_per_client:      # random subset (the split's indices are sorted, often by class)
            tr = np.sort(np.random.default_rng(1000 * fold + k).permutation(tr)[:max_train_per_client])
        va = s[f"f{fold}_{kind}_val_c{k}"]
        if len(va) < MIN_VAL:
            va = val_pool
        clients.append(ClientShards(train_idx=tr, val_idx=va, test_idx=s[f"f{fold}_{kind}_test_c{k}"]))
    tr_all = np.concatenate([c.train_idx for c in clients])
    sample = pool_x[tr_all[:20000]].astype(np.float32) / 255.0
    mean = sample.mean(axis=(0, 1, 2))
    std = sample.std(axis=(0, 1, 2)) + 1e-6
    n_cls = int(max(pool_y.max(), te_y.max())) + 1
    props = np.zeros((n_cls, m))
    for k, c in enumerate(clients):
        props[:, k] = np.bincount(pool_y[c.train_idx], minlength=n_cls)
    props /= np.maximum(props.sum(axis=1, keepdims=True), 1)
    return FederatedData(
        train_images=pool_x, train_labels=pool_y,
        val_images=pool_x, val_labels=pool_y,
        test_images=te_x, test_labels=te_y,
        mean=mean, std=std, num_classes=n_cls,
        clients=clients, proportions=props, public_idx=np.array([], dtype=np.int64),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clients", type=int, required=True)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-frac", type=float, default=0.3, help="minimum client size, as a share of n / #clients")
    a = ap.parse_args()
    make_splits(a.npz, a.out, a.clients, a.folds, a.seed, a.device, a.min_frac)
    print("wrote", a.out)
