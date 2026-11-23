"""Convert the agriculture datasets to MedMNIST-style .npz files (uint8 HWC, square, RGB).

  plantvillage  color images, official color_train / color_test lists (38 classes);
                10% of the official train list (stratified) becomes validation
  deepweeds     17,509 images, 9 classes (8 weed species + negative); the public
                release carries no per-image location, so splits are stratified 70/10/20
  plantdoc      2,569 images (27 classes), stratified 70/10/20
  cassava       the labelled images that are present locally (5 classes), stratified 70/10/20

Usage: python experiments/build_agri_npz.py <agri_root> <out_dir> [--size 28 64] [--only NAME]
"""
import argparse
import csv
import glob
import io
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image


def load_img(b, size):
    im = Image.open(io.BytesIO(b) if isinstance(b, bytes) else b).convert("RGB")
    w, h = im.size
    s = min(w, h)                                   # centre crop to square, then resize
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return [np.asarray(im.resize((z, z), Image.BILINEAR, reducing_gap=3.0), dtype=np.uint8) for z in size]


def _decode(args):
    b, size = args
    try:
        return load_img(b, size)
    except Exception:
        return None


def split_strat(y, rng, fr=(0.7, 0.1, 0.2)):
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        n = len(idx)
        a, b = int(round(fr[0] * n)), int(round((fr[0] + fr[1]) * n))
        tr += list(idx[:a]); va += list(idx[a:b]); te += list(idx[b:])
    return np.array(tr), np.array(va), np.array(te)


def save(out_dir, name, imgs, y, parts, size):
    for k, z in enumerate(size):
        X = np.stack([im[k] for im in imgs])
        d = {}
        for split, idx in zip(("train", "val", "test"), parts):
            d[f"{split}_images"] = X[idx]
            d[f"{split}_labels"] = y[idx].reshape(-1, 1)
        path = os.path.join(out_dir, f"{name}{'' if z == 28 else f'_{z}'}.npz")
        np.savez_compressed(path, **d)
        print(name, z, {s: len(i) for s, i in zip(("train", "val", "test"), parts)},
              "classes", len(np.unique(y)), "->", path, flush=True)


def decode_all(blobs, size, workers):
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(_decode, [(b, size) for b in blobs], chunksize=64))
    keep = [i for i, o in enumerate(out) if o is not None]
    return [out[i] for i in keep], np.array(keep)


def parquet_dataset(paths, label_col="label"):
    import pyarrow.parquet as pq
    blobs, y = [], []
    for p in sorted(paths):
        t = pq.read_table(p, columns=["image", label_col]).to_pydict()
        blobs += [r["bytes"] for r in t["image"]]
        y += t[label_col]
    return blobs, np.array(y, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--size", type=int, nargs="+", default=[28, 64])
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    todo = a.only.split(",") if a.only else ["deepweeds", "plantdoc", "cassava", "plantvillage"]

    if "deepweeds" in todo:
        blobs, y = parquet_dataset(glob.glob(f"{a.root}/DeepWeeds_classification/data/*.parquet"))
        imgs, keep = decode_all(blobs, a.size, a.workers)
        y = y[keep]
        save(a.out, "deepweeds", imgs, y, split_strat(y, rng), a.size)
    if "plantdoc" in todo:
        blobs, y = parquet_dataset(glob.glob(f"{a.root}/plant_doc_classification/data/*.parquet"))
        imgs, keep = decode_all(blobs, a.size, a.workers)
        y = y[keep]
        save(a.out, "plantdoc", imgs, y, split_strat(y, rng), a.size)
    if "cassava" in todo:
        base = f"{a.root}/cassava-leaf-disease-classification"
        lab = {r["image_id"]: int(r["label"]) for r in csv.DictReader(open(f"{base}/train.csv"))}
        files = [f for f in glob.glob(f"{base}/train_images/**/*.jpg", recursive=True) if os.path.basename(f) in lab]
        imgs, keep = decode_all([open(f, "rb").read() for f in files], a.size, a.workers)
        y = np.array([lab[os.path.basename(files[i])] for i in keep], dtype=np.int64)
        print("cassava: labelled images present", len(files), "of", len(lab), flush=True)
        save(a.out, "cassava", imgs, y, split_strat(y, rng), a.size)
    if "plantvillage" in todo:
        base = f"{a.root}/PlantVillage"
        z = zipfile.ZipFile(f"{base}/data.zip")
        lists = {s: [l.strip() for l in open(f"{base}/splits/color_{s}.txt") if l.strip()] for s in ("train", "test")}
        classes = sorted({p.split("/")[2] for p in lists["train"] + lists["test"]})
        cid = {c: i for i, c in enumerate(classes)}
        names = lists["train"] + lists["test"]
        imgs, keep = decode_all([z.read(n) for n in names], a.size, a.workers)
        y = np.array([cid[names[i].split("/")[2]] for i in keep], dtype=np.int64)
        is_test = np.array([i >= len(lists["train"]) for i in keep])
        tr_all, te = np.flatnonzero(~is_test), np.flatnonzero(is_test)
        va = []
        for c in np.unique(y[tr_all]):
            idx = rng.permutation(tr_all[y[tr_all] == c])
            va += list(idx[:max(1, int(0.1 * len(idx)))])
        va = np.array(sorted(va))
        tr = np.setdiff1d(tr_all, va)
        save(a.out, "plantvillage", imgs, y, (tr, va, te), a.size)


if __name__ == "__main__":
    main()
