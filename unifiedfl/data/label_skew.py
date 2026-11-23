"""Label-skewed client splits (31 Oct 2026): clients lack classes that other clients have, the setting where a
federation can transfer knowledge. Same stratified folds as medmnist_kfold.make_splits (same seed), same npz keys
(kind "noniid"), so training reads them unchanged.

  --classes C   pathological: every client holds C classes; each class goes to about m * C / K clients
  --alpha A     Dirichlet: each class is divided among all clients with proportions ~ Dir(A)
  --iid         no skew: each class is divided evenly among all clients
  --cap N       at most N pool images (train + val), the same share of every class

Train, validation and local test follow the client's own class mix. The global test stays the full official test
split. Keys "f<fold>_held_c<k>" list the classes a client trains on, for macro-F1 on seen and unseen classes.
Needs numpy and scikit-learn only.
"""
from __future__ import annotations

import argparse

import numpy as np


def holders_pathological(n_classes: int, m: int, c: int, rng: np.random.Generator) -> np.ndarray:
    """(K, m) share matrix: walk through repeated class permutations and give each client its next C distinct classes,
    so class coverage stays even."""
    assert m * c >= n_classes, f"{m} clients with {c} classes each cannot cover {n_classes} classes"
    order, held = [], np.zeros((n_classes, m), dtype=bool)
    for k in range(m):
        while True:
            if not order:
                order = list(rng.permutation(n_classes))
            picked = np.flatnonzero(held[:, k]).size
            if picked == c:
                break
            cls = next((x for x in order if not held[x, k]), None)
            if cls is None:                                  # all left in this pass are held already: start a new pass
                order = []
                continue
            order.remove(cls)
            held[cls, k] = True
    for cls in np.flatnonzero(held.sum(1) == 0):             # a class nobody got replaces a class many clients hold
        donor_cls = int(held.sum(1).argmax())
        k = int(np.flatnonzero(held[donor_cls])[0])
        held[donor_cls, k], held[cls, k] = False, True
    return held / held.sum(1, keepdims=True)


def shares_dirichlet(n_classes: int, m: int, alpha: float, rng: np.random.Generator) -> np.ndarray:
    return rng.dirichlet(np.full(m, alpha), size=n_classes)


def apply_floor(shares: np.ndarray, counts: np.ndarray, min_frac: float) -> np.ndarray:
    """Every client gets at least min_frac x the even share of images (as in medmnist_kfold): class shares move from
    the largest client's biggest class to the smallest client, so train, validation and test stay consistent."""
    shares = shares.copy()
    floor = min_frac * counts.sum() / shares.shape[1]
    while True:
        sizes = counts @ shares
        small, large = int(sizes.argmin()), int(sizes.argmax())
        if sizes[small] >= floor:
            return shares
        cls = int((counts * shares[:, large]).argmax())
        move = min(floor - sizes[small], counts[cls] * shares[cls, large] / 2 + 1) / counts[cls]
        move = min(move, shares[cls, large])
        shares[cls, large] -= move
        shares[cls, small] += move


def divide(idx: np.ndarray, y: np.ndarray, shares: np.ndarray, rng: np.random.Generator) -> list:
    """Split the images in idx among the clients, class by class, following shares (K, m)."""
    m = shares.shape[1]
    parts = [[] for _ in range(m)]
    for cls in range(shares.shape[0]):
        members = rng.permutation(idx[y[idx] == cls])
        cuts = np.round(np.cumsum(shares[cls])[:-1] * len(members)).astype(int)
        for k, part in enumerate(np.split(members, cuts)):
            parts[k].append(part)
    return [np.sort(np.concatenate(p)) for p in parts]


def capped(y: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    """Sorted indices of at most cap images, the same share of every class (at least one image each)."""
    if not cap or len(y) <= cap:
        return np.arange(len(y))
    keep = []
    for c in np.unique(y):
        members = rng.permutation(np.flatnonzero(y == c))
        keep.append(members[:max(1, int(round(len(members) * cap / len(y))))])
    return np.sort(np.concatenate(keep))


def make_label_skew(npz_path: str, out_path: str, m: int, classes: int = 0, alpha: float = 0.0,
                    n_folds: int = 3, seed: int = 0, min_frac: float = 0.3, iid: bool = False, cap: int = 0) -> None:
    from sklearn.model_selection import StratifiedKFold
    z = np.load(npz_path)
    y = np.concatenate([z["train_labels"], z["val_labels"]]).ravel().astype(np.int64)
    y_te = z["test_labels"].ravel().astype(np.int64)
    K = int(max(y.max(), y_te.max())) + 1
    rng = np.random.default_rng(seed)
    save = {"n_clients": m, "n_folds": n_folds, "classes": classes, "alpha": alpha, "iid": iid, "cap": cap}
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    keep = capped(y, cap, np.random.default_rng(seed))
    for f, (tr, va) in enumerate(skf.split(np.zeros(len(keep)), y[keep])):
        tr, va = keep[tr], keep[va]
        if iid:
            shares = np.full((K, m), 1.0 / m)
        elif classes:
            shares = holders_pathological(K, m, classes, rng)
        else:
            shares = apply_floor(shares_dirichlet(K, m, alpha, rng), np.bincount(y[tr], minlength=K).astype(float), min_frac)
        for split, idx, labels in (("train", tr, y), ("val", va, y), ("test", np.arange(len(y_te)), y_te)):
            for k, part in enumerate(divide(idx, labels, shares, rng)):
                save[f"f{f}_noniid_{split}_c{k}"] = part
        for k in range(m):
            save[f"f{f}_held_c{k}"] = np.flatnonzero(np.bincount(y[save[f"f{f}_noniid_train_c{k}"]], minlength=K) > 0)
    np.savez(out_path, **save)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--classes", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iid", action="store_true")
    ap.add_argument("--cap", type=int, default=0)
    a = ap.parse_args()
    assert bool(a.classes) + bool(a.alpha) + a.iid == 1, "give one of --classes, --alpha, --iid"
    make_label_skew(a.npz, a.out, a.clients, a.classes, a.alpha, seed=a.seed, iid=a.iid, cap=a.cap)
    print("wrote", a.out)
