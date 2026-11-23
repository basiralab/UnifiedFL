"""One federation over several datasets (multi-domain, user request of 31 Oct 2026): a merged npz with a union label
space and a split file that training reads unchanged. Every domain gets the same number of clients (client k is in
domain k // per_domain, so with zoo1x3 each domain holds every architecture once) and label skew inside the domain.

Merged npz keys: as every other set, plus class_domain (the domain of every class) and domain_names.
Split npz keys: as data/label_skew.py, plus client_domain and class_domain. A json next to the merged npz repeats the
label offsets, for own-domain macro-F1 and the test whether the groups recover the domains.
Each domain's pool (train + val) is capped by --cap, keeping every class; test splits are kept whole.
Usage: python -m unifiedfl.data.multidomain --out-npz M.npz --out-splits S.npz --per-domain 10 --cap 45000
           --domain plantvillage=PATH.npz:10 --domain pathmnist=PATH.npz:3 --domain tiny=PATH.npz:50
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from unifiedfl.data.label_skew import capped, divide, holders_pathological


def _labels(z, split):
    return z[f"{split}_labels"].ravel().astype(np.int64)


def to_rgb(x: np.ndarray, size: int) -> np.ndarray:
    """Images of any set -> (N, size, size, 3): grayscale channels repeated, other sizes resized bilinearly."""
    if x.ndim == 3:
        x = x[..., None]
    if x.shape[-1] == 1:
        x = np.repeat(x, 3, axis=-1)
    if size and x.shape[1] != size:
        from PIL import Image
        x = np.stack([np.asarray(Image.fromarray(i).resize((size, size), Image.BILINEAR), dtype=np.uint8) for i in x])
    return x


def build(domains, out_npz: str, out_splits: str, per_domain: int, cap: int, n_folds: int = 3, seed: int = 0,
          size: int = 0) -> dict:
    """domains = [(name, npz path, classes per client)]; size > 0 brings every image to that size, RGB."""
    from sklearn.model_selection import StratifiedKFold
    rng = np.random.default_rng(seed)
    pool_x, pool_y, te_x, te_y, class_domain, offsets, pools = [], [], [], [], [], {}, []
    offset = n_pool = 0
    for d, (name, path, _) in enumerate(domains):
        z = np.load(path)
        x = np.concatenate([z["train_images"], z["val_images"]])
        y = np.concatenate([_labels(z, "train"), _labels(z, "val")])
        keep = capped(y, cap, rng)
        K = int(max(y.max(), _labels(z, "test").max())) + 1
        pools.append((n_pool, y[keep], K, offset))
        pool_x.append(to_rgb(x[keep], size))
        pool_y.append(y[keep] + offset)
        te_x.append(to_rgb(z["test_images"], size))
        te_y.append(_labels(z, "test") + offset)
        class_domain += [d] * K
        offsets[name] = [offset, K]
        offset += K
        n_pool += len(keep)
    x, y, tx, ty = (np.concatenate(pool_x), np.concatenate(pool_y), np.concatenate(te_x), np.concatenate(te_y))
    # the folds divide the whole pool, which the loader rebuilds as train + val, so only the order matters here
    np.savez(out_npz, train_images=x[:-1], train_labels=y[:-1].reshape(-1, 1), val_images=x[-1:],
             val_labels=y[-1:].reshape(-1, 1), test_images=tx, test_labels=ty.reshape(-1, 1), class_domain=np.array(class_domain),
             domain_names=np.array([d[0] for d in domains]))
    m = per_domain * len(domains)
    client_domain = np.repeat(np.arange(len(domains)), per_domain)
    save = {"n_clients": m, "n_folds": n_folds, "client_domain": client_domain, "class_domain": np.array(class_domain)}
    for f in range(n_folds):
        for d, (name, _, classes) in enumerate(domains):
            start, yd, K, off = pools[d]
            tr, va = list(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(np.zeros(len(yd)), yd))[f]
            shares = holders_pathological(K, per_domain, classes, rng)
            yt = ty[(ty >= off) & (ty < off + K)] - off
            test_start = int(np.flatnonzero((ty >= off) & (ty < off + K))[0])
            parts = {"train": divide(tr, yd, shares, rng), "val": divide(va, yd, shares, rng),
                     "test": divide(np.arange(len(yt)), yt, shares, rng)}
            for i in range(per_domain):
                k = d * per_domain + i
                save[f"f{f}_noniid_train_c{k}"] = parts["train"][i] + start
                save[f"f{f}_noniid_val_c{k}"] = parts["val"][i] + start
                save[f"f{f}_noniid_test_c{k}"] = parts["test"][i] + test_start
                save[f"f{f}_held_c{k}"] = np.flatnonzero(np.bincount(yd[parts["train"][i]], minlength=K) > 0) + off
    np.savez(out_splits, **save)
    meta = {"domains": [d[0] for d in domains], "offsets": offsets, "classes_per_client": {d[0]: d[2] for d in domains},
            "per_domain": per_domain, "cap": cap, "pool_images": n_pool, "n_classes": offset}
    with open(out_npz.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", action="append", required=True, help="name=path:classes per client")
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--out-splits", required=True)
    ap.add_argument("--per-domain", type=int, default=10)
    ap.add_argument("--cap", type=int, default=45000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=0, help="bring every image to this size, RGB")
    a = ap.parse_args()
    specs = []
    for s in a.domain:
        name, rest = s.split("=", 1)
        path, c = rest.rsplit(":", 1)
        specs.append((name, path, int(c)))
    print(json.dumps(build(specs, a.out_npz, a.out_splits, a.per_domain, a.cap, seed=a.seed, size=a.size)))
