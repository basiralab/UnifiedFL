"""Segmentation data at a fixed input size (2 Nov 2026), on the split files of unifiedfl/data/seg_labels.py and label_skew.py.

build: images resized bilinearly and masks by nearest neighbour, without cropping, into one npz with the keys of the classification sets plus
train_masks, val_masks, test_masks: 0 = background, 1..K = classes (PlantSeg index + 1 through the merge table; ISIC lesion = 1).
load_dense: pool = train + val, in that order, as load_federated_kfold reads the same split files.

Usage: python -m unifiedfl.dense.data plantseg <data/seg> <labels.npz> <out.npz> [--size 128]
       python -m unifiedfl.dense.data isic <data/seg> <labels.npz> <out.npz> [--size 128]
"""
from __future__ import annotations

import argparse
import glob
import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset

SPLITS = (("train", "Training"), ("val", "Validation"), ("test", "Test"))


def _resize(path: str, size: int, nearest: bool) -> np.ndarray:
    from PIL import Image
    im = Image.open(path)
    im = im.convert("L") if nearest else im.convert("RGB")
    return np.asarray(im.resize((size, size), Image.NEAREST if nearest else Image.BILINEAR), dtype=np.uint8)


def build(which: str, root: str, labels: str, out: str, size: int) -> None:
    z = np.load(labels)
    save: Dict[str, np.ndarray] = {}
    if which == "plantseg":
        base = f"{root}/plantseg/plantseg"
        image_of = {os.path.basename(p): p for p in glob.glob(f"{base}/images/**/*.jpg", recursive=True)}
        mask_of = {os.path.basename(p): p for p in glob.glob(f"{base}/annotations/**/*.png", recursive=True)}
        table = np.concatenate([[0], z["merged"] + 1]).astype(np.uint8)    # mask value -> merged value
    for key, name in SPLITS:
        names, images, masks = [str(n) for n in z[f"{key}_names"]], [], []
        for n in names:
            if which == "plantseg":
                images.append(_resize(image_of[n], size, False))
                masks.append(table[_resize(mask_of[n.rsplit(".", 1)[0] + ".png"], size, True)])
            else:
                images.append(_resize(f"{root}/isic2018/ISIC2018_Task1-2_{name}_Input/{n}.jpg", size, False))
                masks.append((_resize(f"{root}/isic2018/ISIC2018_Task1_{name}_GroundTruth/{n}_segmentation.png", size, True) > 0).astype(np.uint8))
        save[f"{key}_images"], save[f"{key}_masks"], save[f"{key}_labels"] = np.stack(images), np.stack(masks), z[f"{key}_labels"]
        fg = (save[f"{key}_masks"] > 0).mean((1, 2))
        print(key, save[f"{key}_images"].shape, "mask max", save[f"{key}_masks"].max(), "foreground median", round(float(np.median(fg)), 4), "images left with no foreground", int((fg == 0).sum()), flush=True)
    save["num_classes"] = np.array(int(max(save[f"{k}_masks"].max() for k, _ in SPLITS)))
    np.savez(out, **save)
    print("wrote", out, "K =", int(save["num_classes"]))


class SegDataset(Dataset):
    """uint8 HWC images and uint8 masks -> normalized CHW float tensors and long (H, W) masks."""

    def __init__(self, images: np.ndarray, masks: np.ndarray, mean: np.ndarray, std: np.ndarray) -> None:
        self.images, self.masks = images, masks
        self.mean, self.std = mean.astype(np.float32).reshape(-1, 1, 1), std.astype(np.float32).reshape(-1, 1, 1)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        x = torch.from_numpy(np.ascontiguousarray(self.images[i])).permute(2, 0, 1).float() / 255.0
        return (x - torch.from_numpy(self.mean)) / torch.from_numpy(self.std), torch.from_numpy(self.masks[i].astype(np.int64))


@dataclass
class DenseShards:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    held: np.ndarray                  # (K + 1,) bool: pixels of this class in the client's training images; background always


@dataclass
class DenseData:
    pool_images: np.ndarray
    pool_masks: np.ndarray
    test_images: np.ndarray
    test_masks: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    num_classes: int                  # K, background not counted
    clients: List[DenseShards]

    @property
    def img(self) -> int:
        return self.pool_images.shape[1]

    def client_dataset(self, k: int, split: str) -> SegDataset:
        c = self.clients[k]
        if split == "test":
            return SegDataset(self.test_images[c.test_idx], self.test_masks[c.test_idx], self.mean, self.std)
        idx = c.train_idx if split == "train" else c.val_idx
        return SegDataset(self.pool_images[idx], self.pool_masks[idx], self.mean, self.std)

    def global_test_dataset(self) -> SegDataset:
        return SegDataset(self.test_images, self.test_masks, self.mean, self.std)

    def pooled_dataset(self, split: str) -> SegDataset:
        idx = np.concatenate([c.train_idx if split == "train" else c.val_idx for c in self.clients])
        return SegDataset(self.pool_images[idx], self.pool_masks[idx], self.mean, self.std)


def load_dense(npz: str, splits: str, fold: int, kind: str = "noniid", max_train_per_client: int = 0) -> DenseData:
    z = np.load(npz)
    images, masks = np.concatenate([z["train_images"], z["val_images"]]), np.concatenate([z["train_masks"], z["val_masks"]])
    s = np.load(splits)
    K = int(z["num_classes"])
    clients = []
    for k in range(int(s["n_clients"])):
        tr = s[f"f{fold}_{kind}_train_c{k}"]
        if max_train_per_client:
            tr = np.sort(np.random.default_rng(1000 * fold + k).permutation(tr)[:max_train_per_client])
        held = np.zeros(K + 1, dtype=bool)
        held[np.unique(masks[tr])] = True
        held[0] = True
        clients.append(DenseShards(tr, s[f"f{fold}_{kind}_val_c{k}"], s[f"f{fold}_{kind}_test_c{k}"], held))
    sample = images[np.concatenate([c.train_idx for c in clients])[:5000]].astype(np.float32) / 255.0
    return DenseData(images, masks, z["test_images"], z["test_masks"], sample.mean((0, 1, 2)), sample.std((0, 1, 2)) + 1e-6, K, clients)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["plantseg", "isic"])
    ap.add_argument("root")
    ap.add_argument("labels")
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=128)
    a = ap.parse_args()
    build(a.which, a.root, a.labels, a.out, a.size)
