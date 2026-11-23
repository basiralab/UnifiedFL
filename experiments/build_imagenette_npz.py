"""Convert Imagenette (s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz) to the npz layout of the other sets.

10 ImageNet classes, center crop to a square, resized to 64 px RGB. The official val folder is the test split; 10% of
train (stratified) becomes validation.
Usage: python experiments/build_imagenette_npz.py <tgz> <out npz> [--size 64] [--seed 0]
"""
import argparse
import io
import tarfile

import numpy as np
from PIL import Image


def read(b, size):
    im = Image.open(io.BytesIO(b)).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tgz")
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    parts = {"train": ([], []), "val": ([], [])}
    with tarfile.open(a.tgz) as t:
        for m in t:
            bits = m.name.split("/")
            if m.isfile() and len(bits) == 4 and bits[1] in parts and bits[3].lower().endswith(".jpeg"):
                parts[bits[1]][0].append(read(t.extractfile(m).read(), a.size))
                parts[bits[1]][1].append(bits[2])
    classes = sorted(set(parts["train"][1]))
    cls = {c: i for i, c in enumerate(classes)}
    x, y = np.stack(parts["train"][0]), np.array([cls[c] for c in parts["train"][1]], dtype=np.int64)
    te_x, te_y = np.stack(parts["val"][0]), np.array([cls[c] for c in parts["val"][1]], dtype=np.int64)
    val = np.zeros(len(y), dtype=bool)
    for c in range(len(classes)):
        members = rng.permutation(np.flatnonzero(y == c))
        val[members[:len(members) // 10]] = True
    np.savez(a.out, train_images=x[~val], train_labels=y[~val].reshape(-1, 1), val_images=x[val],
             val_labels=y[val].reshape(-1, 1), test_images=te_x, test_labels=te_y.reshape(-1, 1))
    print("wrote", a.out, "train", int((~val).sum()), "val", int(val.sum()), "test", len(te_y), "classes", len(classes))


if __name__ == "__main__":
    main()
