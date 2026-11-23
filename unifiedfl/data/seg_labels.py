"""Image labels for the segmentation splits (2 Nov 2026), in the npz keys label_skew.py reads, so those splits are made by make_label_skew unchanged. Only labels here, no images.
Every decision below reads the official Training split only.

PlantSeg: each image shows one disease, and its mask holds index + 1 on that disease's pixels. A class below MIN_TRAIN training images merges with the other rare classes of its plant;
a group still below MIN_TRAIN joins the plant's smallest class that reaches MIN_TRAIN, or, for a plant with none, a class of rare diseases over all plants. merged[index] maps masks too.
ISIC 2018 task 1: binary, so labels cannot skew. An image's label is the quartile of its foreground fraction, with edges from the Training split; clients then differ in lesion size.

Usage: python -m unifiedfl.data.seg_labels plantseg <data/seg> <out.npz>
       python -m unifiedfl.data.seg_labels isic <data/seg> <out.npz>
       python -m unifiedfl.data.seg_labels plant_groups <data/seg> <out.npz>
"""
from __future__ import annotations

import csv
import glob
import os
import sys

import numpy as np

MIN_TRAIN = 30
SPLITS = (("train", "Training"), ("val", "Validation"), ("test", "Test"))


def merge_rare(train_counts: np.ndarray, plants: list, min_train: int = MIN_TRAIN) -> tuple:
    """merged[index] for every class, and a name part per merged class ("" = kept as it is, "other" = rare within a plant, "rare" = over all plants)."""
    groups = {i: [i] for i in np.flatnonzero(train_counts >= min_train)}
    across = []
    for plant in sorted(set(plants)):
        members = [i for i in range(len(plants)) if plants[i] == plant]
        rare = [i for i in members if train_counts[i] < min_train]
        if not rare:
            continue
        kept = sorted((i for i in members if i not in rare), key=lambda i: (train_counts[i], i))
        if train_counts[rare].sum() >= min_train:
            groups[rare[0]] = rare
        elif kept:
            groups[kept[0]] = groups[kept[0]] + rare
        else:
            across += rare
    if across:
        groups[across[0]] = across
    merged = np.zeros(len(plants), dtype=np.int64)
    kinds = []
    for new, key in enumerate(sorted(groups)):
        merged[groups[key]] = new
        kinds.append("rare" if groups[key] is across else "other" if len(groups[key]) > 1 else "")
    return merged, kinds


def plantseg(root: str, out: str) -> None:
    rows = list(csv.DictReader(open(f"{root}/plantseg/plantseg/Metadata.csv", encoding="utf-8-sig")))
    index = np.array([int(r["Index"]) for r in rows])
    split = np.array([r["Split"] for r in rows])
    n = index.max() + 1
    train_counts = np.bincount(index[split == "Training"], minlength=n)
    plants = [next(r["Plant"] for r in rows if int(r["Index"]) == i) for i in range(n)]
    diseases = [next(r["Disease"] for r in rows if int(r["Index"]) == i) for i in range(n)]
    merged, kinds = merge_rare(train_counts, plants)
    save = {"merged": merged, "min_train": MIN_TRAIN, "plants": np.array(plants), "diseases": np.array(diseases), "train_counts": train_counts, "kinds": np.array(kinds)}
    for key, name in SPLITS:
        save[f"{key}_labels"] = merged[index[split == name]]
        save[f"{key}_names"] = np.array([r["Name"] for r in rows if r["Split"] == name])
    np.savez(out, **save)
    report(save, len(kinds))


def plant_groups(root: str, out: str) -> None:
    """As plantseg(), with the plant in place of the disease: same images in the same order, so the split files still index them. Chosen after the merged diseases gave near-zero mean IoU (3 Nov 2026)."""
    rows = list(csv.DictReader(open(f"{root}/plantseg/plantseg/Metadata.csv", encoding="utf-8-sig")))
    index = np.array([int(r["Index"]) for r in rows])
    split = np.array([r["Split"] for r in rows])
    plants = [next(r["Plant"] for r in rows if int(r["Index"]) == i) for i in range(index.max() + 1)]
    names = sorted(set(plants))
    merged = np.array([names.index(p) for p in plants])
    save = {"merged": merged, "plants": np.array(plants), "group_names": np.array(names)}
    for key, name in SPLITS:
        save[f"{key}_labels"] = merged[index[split == name]]
        save[f"{key}_names"] = np.array([r["Name"] for r in rows if r["Split"] == name])
    np.savez(out, **save)
    report(save, len(names))


def foreground(masks: list) -> np.ndarray:
    from PIL import Image
    return np.array([(np.array(Image.open(x)) > 0).mean() for x in masks])


def isic(root: str, out: str) -> None:
    fracs, names = {}, {}
    for key, name in SPLITS:
        masks = sorted(glob.glob(f"{root}/isic2018/ISIC2018_Task1_{name}_GroundTruth/*.png"))
        fracs[key], names[key] = foreground(masks), np.array([os.path.basename(x).replace("_segmentation.png", "") for x in masks])
    edges = np.quantile(fracs["train"], [0.25, 0.5, 0.75])
    save = {"edges": edges}
    for key, _ in SPLITS:
        save[f"{key}_labels"], save[f"{key}_names"], save[f"{key}_foreground"] = np.searchsorted(edges, fracs[key]), names[key], fracs[key]
    np.savez(out, **save)
    print("edges", np.round(edges, 4))
    report(save, 4)


def report(save: dict, k: int) -> None:
    for key, _ in SPLITS:
        counts = np.bincount(save[f"{key}_labels"], minlength=k)
        print(key, "images", counts.sum(), "classes", k, "per class min", counts.min(), "median", np.median(counts), "max", counts.max(), "empty", int((counts == 0).sum()))
    if "kinds" in save:
        print("kept", int((save["kinds"] == "").sum()), "merged within a plant", int((save["kinds"] == "other").sum()), "over all plants", int((save["kinds"] == "rare").sum()),
              "| original classes in merged groups", int((np.bincount(save["merged"]) > 1).dot(np.bincount(save["merged"]))))


if __name__ == "__main__":
    {"plantseg": plantseg, "isic": isic, "plant_groups": plant_groups}[sys.argv[1]](sys.argv[2], sys.argv[3])
