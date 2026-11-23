"""Pooled splits for the oracle-GNN bound (Test B, 31 Oct 2026).

Reads a client split file (the label-skew files of unifiedfl.data.label_skew, or any file with the same keys) and
writes a copy in which every client's training and validation indices are the union over all clients of that fold.
The local test indices and every other key are kept unchanged, and "f<fold>_held_c<k>" lists all classes, so the
training code reads the pooled file without any change. A federation trained on the pooled file is the oracle:
every client saw every class, and the GNN it averages is the most a shared GNN of this form can know.

Usage: python -m unifiedfl.data.pooled_splits --npz <images.npz> --splits <in.npz> --out <out_pooled.npz>
  --npz is needed only for the class count behind "held" (keys train_labels, val_labels, test_labels).
Needs numpy only.
"""
from __future__ import annotations

import argparse
import re

import numpy as np


def pool(splits: dict, n_classes: int) -> dict:
    out = dict(splits)
    pat = re.compile(r"^f(\d+)_(\w+?)_(train|val)_c(\d+)$")
    groups: dict = {}
    for key in splits:
        m = pat.match(key)
        if m:
            fold, kind, split, k = m.groups()
            groups.setdefault((fold, kind, split), []).append(key)
    assert groups, "no f<fold>_<kind>_train_c<k> keys found"
    for (fold, kind, split), keys in groups.items():
        union = np.unique(np.concatenate([np.asarray(splits[key]).ravel() for key in keys]))
        for key in keys:
            out[key] = union.astype(splits[key].dtype)
        if split == "train":
            for key in keys:
                k = pat.match(key).group(4)
                out[f"f{fold}_held_c{k}"] = np.arange(n_classes)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with np.load(args.npz) as d:                           # same label keys as unifiedfl.data.label_skew
        n_classes = int(max(int(np.asarray(d[k]).max()) for k in ("train_labels", "val_labels", "test_labels")
                            if k in d.files)) + 1
    with np.load(args.splits) as d:
        splits = {k: d[k] for k in d.files}
    pooled = pool(splits, n_classes)
    np.savez(args.out, **pooled)
    folds = sorted({k.split("_")[0] for k in pooled if k.endswith("_train_c0")})
    for f in folds:
        n = len(pooled[f"{f}_noniid_train_c0"]) if f"{f}_noniid_train_c0" in pooled else -1
        print(f"{f}: pooled train per client {n}, held classes {len(pooled[f'{f}_held_c0'])}")
    print("wrote", args.out, "keys", len(pooled))


if __name__ == "__main__":
    main()
