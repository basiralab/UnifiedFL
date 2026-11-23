"""Convert Tiny-ImageNet (cs231n.stanford.edu/tiny-imagenet-200.zip) to the npz layout of the other sets.

200 classes, 64 x 64 RGB, 500 training images per class. The official validation set (labeled, 50 per class) is the
test split, because the official test set has no labels. 10% of the training images (stratified) become validation.
Usage: python experiments/build_tiny_npz.py <zip> <out npz> [--seed 0]
"""
import argparse
import io
import zipfile

import numpy as np
from PIL import Image


def read(z, name):
    return np.asarray(Image.open(io.BytesIO(z.read(name))).convert("RGB"), dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    z = zipfile.ZipFile(a.zip)
    root = "tiny-imagenet-200"
    wnids = sorted(z.read(f"{root}/wnids.txt").decode().split())
    cls = {w: i for i, w in enumerate(wnids)}
    names = [n for n in z.namelist() if n.startswith(f"{root}/train/") and n.endswith(".JPEG")]
    x = np.stack([read(z, n) for n in names])
    y = np.array([cls[n.split("/")[2]] for n in names], dtype=np.int64)
    val = np.zeros(len(y), dtype=bool)
    for c in range(len(wnids)):
        members = rng.permutation(np.flatnonzero(y == c))
        val[members[:len(members) // 10]] = True
    rows = [r.split("\t") for r in z.read(f"{root}/val/val_annotations.txt").decode().splitlines() if r.strip()]
    te_x = np.stack([read(z, f"{root}/val/images/{r[0]}") for r in rows])
    te_y = np.array([cls[r[1]] for r in rows], dtype=np.int64)
    np.savez(a.out, train_images=x[~val], train_labels=y[~val].reshape(-1, 1), val_images=x[val],
             val_labels=y[val].reshape(-1, 1), test_images=te_x, test_labels=te_y.reshape(-1, 1))
    print("wrote", a.out, "train", int((~val).sum()), "val", int(val.sum()), "test", len(te_y), "classes", len(wnids))


if __name__ == "__main__":
    main()
