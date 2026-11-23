"""Hippocampus segmentation data.

Medical Segmentation Decathlon Task04_Hippocampus (260 labelled T1 MRI volumes) -> 2-D axial slices at 128 px in the npz keys of
dense/data.py, and two client split files in the keys of data/label_skew.py, so dense/train_dense.py reads them unchanged.

1. Volumes: imagesTr / labelsTr (files starting with "._" ignored), cross-checked with dataset.json. The NIfTI files are parsed here
   with numpy only (no nibabel needed); nothing in the data folder is imported or executed.
2. Hippocampal volume of a patient = its voxels with label 1 or 2. Foreground = labels 1 and 2 merged (one class).
3. Test set: 20 percent of the volumes (52 of 260), the first 52 of default_rng(SEED).permutation, fixed for all folds.
4. Quartile of a volume: edges at the 25/50/75 percent quantiles of the hippocampal volumes of the other 208 (the pool), as
   seg_labels.isic takes ISIC's edges from its training images; test volumes are labelled with the same edges.
5. Folds: StratifiedKFold(8, shuffle, SEED) over the pool by quartile; fold f (0, 1, 2) validates on part f (26 volumes, 10 percent
   of 260) and trains on the other 182 (70 percent). The three validation sets are disjoint.
6. Slices: along the voxel axis closest to the superior-inferior axis of the affine (axial), every slice with a hippocampus voxel.
   Intensities standardised per volume (mean and sd over all its voxels). The float slice is resized bilinearly to 128 x 128,
   clipped to +-CLIP sd and mapped linearly to 0..255, because the pipeline reads uint8 images and divides by 255 (an affine map,
   so the clients' mean/sd normalisation sees the standardised values). Masks by nearest neighbour. The gray image is repeated to
   3 channels, so the ten networks keep the input layer they have on ISIC.
7. Images npz: train_* = all pool slices (volume order, then slice order), val_* empty, test_* = the test slices. load_dense's pool
   is train + val, so split indices into the pool are indices into train_*. *_labels = the volume's quartile; *_volume = case id.
8. Splits, as label_skew.make_label_skew with volumes in place of images (same rng order, same keys, kind "noniid"): per fold the
   shares over the four quartiles (holders_pathological with 2 per client: hippo_vqpat2; Dirichlet 0.1 with apply_floor 0.3 on the
   quartiles' training slice counts: hippo_vqdir01), label_skew.divide over volumes, then every slice goes with its volume.
   Train, validation and own test follow the client's shares; the global test is the whole test set and the own tests partition it.
   Whole volumes round the shares, so two rules act at volume grain:
   - floor (Dirichlet only, where apply_floor acts): apply_floor guarantees 0.3 of an even share in expectation; after the division,
     while a client holds fewer than 0.3 x the even share of training slices, one volume of the largest client's biggest quartile
     moves to it (apply_floor's own move rule, on realised slices);
   - min-one: a client with no validation or own-test volume receives one volume of its largest-share quartile from the client
     holding the most volumes of that set, since selection and own-test scores need at least one image.

Usage (from a code root, so unifiedfl.data.label_skew imports):
  python -m unifiedfl.data.hippocampus inspect <Task04_Hippocampus dir> [N]
  python -m unifiedfl.data.hippocampus build <Task04_Hippocampus dir> <out dir> [--size 128]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import struct
import sys

import numpy as np

SEED = 0
TEST_FRAC = 0.2
N_PARTS = 8                 # 208 pool volumes / 8 = 26 = 10 percent of 260 per validation part
N_FOLDS = 3
M = 10
CLIP = 4.0                  # sd units kept by the uint8 coding of the standardised intensities
MIN_FRAC = 0.3
MAX_BYTES = 64 << 20        # a decompressed volume larger than this is refused
DTYPES = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 256: "i1", 512: "u2", 768: "u4", 1024: "i8", 1280: "u8"}
SPLITS = {"hippo_vqpat2": dict(classes=2, alpha=0.0), "hippo_vqdir01": dict(classes=0, alpha=0.1)}


# ---------------------------------------------------------------- NIfTI-1 (numpy only)
def read_nifti(path: str):
    """(array in voxel order x, y, z; 4x4 affine; header facts). Plain NIfTI-1 single file (.nii or .nii.gz)."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as fh:
        raw = fh.read(MAX_BYTES + 1)
    assert len(raw) <= MAX_BYTES, f"{path}: more than {MAX_BYTES} bytes"
    assert len(raw) >= 352, f"{path}: too short"
    end = "<" if struct.unpack("<i", raw[:4])[0] == 348 else ">"
    assert struct.unpack(end + "i", raw[:4])[0] == 348, f"{path}: not NIfTI-1"
    assert raw[344:348] == b"n+1\x00", f"{path}: magic {raw[344:348]!r}"
    dim = struct.unpack(end + "8h", raw[40:56])
    datatype, bitpix = struct.unpack(end + "2h", raw[70:74])
    pixdim = struct.unpack(end + "8f", raw[76:108])
    vox_offset = int(struct.unpack(end + "f", raw[108:112])[0])
    slope, inter = struct.unpack(end + "2f", raw[112:120])
    qform_code, sform_code = struct.unpack(end + "2h", raw[252:256])
    b, c, d, qx, qy, qz = struct.unpack(end + "6f", raw[256:280])
    srow = np.array(struct.unpack(end + "12f", raw[280:328]), dtype=np.float64).reshape(3, 4)
    nd = dim[0]
    assert 3 <= nd <= 4 and (nd == 3 or dim[4] == 1), f"{path}: dims {dim}"
    shape = tuple(int(x) for x in dim[1:4])
    assert all(0 < s < 2048 for s in shape), f"{path}: shape {shape}"
    assert datatype in DTYPES, f"{path}: datatype {datatype}"
    dt = np.dtype(end + DTYPES[datatype])
    assert dt.itemsize * 8 == bitpix, f"{path}: bitpix {bitpix}"
    n = int(np.prod(shape))
    assert vox_offset >= 352 and vox_offset + n * dt.itemsize <= len(raw), f"{path}: data out of range"
    arr = np.frombuffer(raw, dtype=dt, count=n, offset=vox_offset).reshape(shape, order="F")
    if slope not in (0.0, 1.0) or inter != 0.0:
        arr = arr.astype(np.float64) * (slope if slope != 0.0 else 1.0) + inter
    if sform_code > 0:
        aff = np.vstack([srow, [0, 0, 0, 1]])
    elif qform_code > 0:
        a = np.sqrt(max(0.0, 1.0 - (b * b + c * c + d * d)))
        R = np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                      [2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b)],
                      [2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - b * b - c * c]])
        qfac = -1.0 if pixdim[0] < 0 else 1.0
        aff = np.eye(4)
        aff[:3, :3] = R * np.array([pixdim[1], pixdim[2], qfac * pixdim[3]])
        aff[:3, 3] = (qx, qy, qz)
    else:
        aff = np.diag([pixdim[1], pixdim[2], pixdim[3], 1.0])
    facts = dict(shape=shape, datatype=int(datatype), pixdim=[round(float(p), 4) for p in pixdim[1:4]], qform_code=int(qform_code),
                 sform_code=int(sform_code), slope=float(slope), inter=float(inter))
    return np.array(arr), aff, facts


def axial_axis(aff: np.ndarray) -> tuple:
    """The voxel axis whose direction is closest to world S-I, and the |cosine| of that direction with S-I."""
    cols = aff[:3, :3]
    cos = np.abs(cols[2]) / np.linalg.norm(cols, axis=0)
    return int(cos.argmax()), float(cos.max())


def cases(root: str) -> list:
    """Case names ("hippocampus_001") present in imagesTr and labelsTr and listed in dataset.json "training"."""
    names = {}
    for sub in ("imagesTr", "labelsTr"):
        names[sub] = sorted(f[:-len(".nii.gz")] for f in os.listdir(os.path.join(root, sub)) if f.endswith(".nii.gz") and not f.startswith("._"))
    assert names["imagesTr"] == names["labelsTr"], "imagesTr and labelsTr differ"
    meta = json.load(open(os.path.join(root, "dataset.json"), encoding="utf-8"))
    listed = sorted(os.path.basename(str(e["image"]))[:-len(".nii.gz")] for e in meta["training"])
    assert listed == names["imagesTr"], "dataset.json training list differs from imagesTr"
    assert int(meta["numTraining"]) == len(listed), "numTraining differs"
    return names["imagesTr"]


def load_case(root: str, name: str):
    img, aff, f_img = read_nifti(os.path.join(root, "imagesTr", name + ".nii.gz"))
    lab, aff_l, f_lab = read_nifti(os.path.join(root, "labelsTr", name + ".nii.gz"))
    assert img.shape == lab.shape, f"{name}: image {img.shape} label {lab.shape}"
    assert np.allclose(aff, aff_l, atol=1e-3), f"{name}: image and label affines differ"
    vals = np.unique(lab)
    assert set(vals.tolist()) <= {0, 1, 2}, f"{name}: label values {vals}"
    return img.astype(np.float64), lab.astype(np.uint8), aff, f_img


# ---------------------------------------------------------------- slices
def slices_of(img: np.ndarray, lab: np.ndarray, ax: int, size: int):
    from PIL import Image
    z = (img - img.mean()) / (img.std() + 1e-8)
    fg = lab > 0
    keep = [i for i in range(img.shape[ax]) if np.take(fg, i, axis=ax).any()]
    ims, mks, clipped = [], [], 0
    for i in keep:
        x = Image.fromarray(np.ascontiguousarray(np.take(z, i, axis=ax)).astype(np.float32)).resize((size, size), Image.BILINEAR)
        x = np.asarray(x, dtype=np.float32)
        clipped += int((np.abs(x) > CLIP).sum())
        u = np.round((np.clip(x, -CLIP, CLIP) + CLIP) / (2 * CLIP) * 255.0).astype(np.uint8)
        m = Image.fromarray(np.ascontiguousarray(np.take(fg, i, axis=ax)).astype(np.uint8)).resize((size, size), Image.NEAREST)
        ims.append(np.repeat(u[:, :, None], 3, axis=2))
        mks.append(np.asarray(m, dtype=np.uint8))
    return keep, ims, mks, clipped


# ---------------------------------------------------------------- splits
def min_one(parts: list, vy: np.ndarray, shares: np.ndarray) -> list:
    """Give every client with no volume in this set one volume of its largest-share quartile, from the client holding the most volumes."""
    parts = [list(p) for p in parts]
    moves = []
    for k in range(len(parts)):
        if parts[k]:
            continue
        for q in np.argsort(-shares[:, k], kind="stable"):
            donors = [j for j in range(len(parts)) if len(parts[j]) >= 2 and any(vy[v] == q for v in parts[j])]
            if donors:
                j = max(donors, key=lambda j: (len(parts[j]), -j))
                v = max(v for v in parts[j] if vy[v] == q)
                parts[j].remove(v)
                parts[k].append(v)
                moves.append(dict(to=k, frm=j, volume=int(v), quartile=int(q)))
                break
        assert parts[k], f"client {k}: no volume could be moved"
    return [np.sort(np.array(p, dtype=np.int64)) for p in parts], moves


def floor_volumes(parts: list, vy: np.ndarray, slice_count: np.ndarray, min_frac: float) -> tuple:
    """label_skew.apply_floor at volume grain, on the realised training slices: while the smallest client holds fewer than min_frac x the
    even share of slices, one volume of the largest client's biggest quartile (by slices) moves to the smallest client."""
    parts = [list(p) for p in parts]
    floor = min_frac * sum(int(slice_count[p].sum()) for p in parts) / len(parts)
    moves = []
    while True:
        sizes = np.array([int(slice_count[p].sum()) for p in parts])
        small, large = int(sizes.argmin()), int(sizes.argmax())
        if sizes[small] >= floor:
            return [np.sort(np.array(p, dtype=np.int64)) for p in parts], moves
        own = np.array(parts[large], dtype=np.int64)
        q = int(np.bincount(vy[own], weights=slice_count[own], minlength=4).argmax())
        v = max(v for v in parts[large] if vy[v] == q)
        parts[large].remove(v)
        parts[small].append(v)
        moves.append(dict(to=small, frm=large, volume=int(v), quartile=q))


def make_splits(vy: np.ndarray, pool: np.ndarray, test: np.ndarray, folds: list, slice_count: np.ndarray, classes: int, alpha: float):
    """Per fold and client: volume lists (train, val, test), as label_skew.make_label_skew with volumes in place of images."""
    from unifiedfl.data.label_skew import apply_floor, divide, holders_pathological, shares_dirichlet
    K = 4
    rng = np.random.default_rng(SEED)
    out, moves = [], []
    for f, (tr, va) in enumerate(folds):
        if classes:
            shares = holders_pathological(K, M, classes, rng)
        else:
            counts = np.array([slice_count[tr][vy[tr] == q].sum() for q in range(K)], dtype=float)
            shares = apply_floor(shares_dirichlet(K, M, alpha, rng), counts, MIN_FRAC)
        fold = {"shares": shares}
        for split, idx in (("train", tr), ("val", va), ("test", test)):
            parts = divide(idx, vy, shares, rng)
            if split == "train" and not classes:
                parts, mv = floor_volumes(parts, vy, slice_count, MIN_FRAC)
                moves += [dict(fold=f, split=split, kind="floor", **m) for m in mv]
            if split != "train":
                parts, mv = min_one(parts, vy, shares)
                moves += [dict(fold=f, split=split, kind="min_one", **m) for m in mv]
            fold[split] = parts
        out.append(fold)
    return out, moves


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return dict(n=0)
    q = np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9])
    return dict(n=int(x.size), mean=round(float(x.mean()), 4), sd=round(float(x.std()), 4), min=round(float(x.min()), 4), p10=round(float(q[0]), 4),
                p25=round(float(q[1]), 4), median=round(float(q[2]), 4), p75=round(float(q[3]), 4), p90=round(float(q[4]), 4), max=round(float(x.max()), 4))


# ---------------------------------------------------------------- build
def build(root: str, out: str, size: int) -> None:
    from sklearn.model_selection import StratifiedKFold
    os.makedirs(out, exist_ok=True)
    names = cases(root)
    n = len(names)
    print(f"volumes {n} (imagesTr = labelsTr = dataset.json training)", flush=True)
    case_id = np.array([int(s.rsplit("_", 1)[1]) for s in names], dtype=np.int64)

    # read all volumes once
    vols, axes, cosines, shapes, spacings, hippo, clipped_vox, total_vox = [], [], [], [], [], [], 0, 0
    for s in names:
        img, lab, aff, f = load_case(root, s)
        ax, cs = axial_axis(aff)
        vols.append((img, lab, ax))
        axes.append(ax)
        cosines.append(cs)
        shapes.append(f["shape"])
        spacings.append(f["pixdim"])
        hippo.append(int((lab > 0).sum()))
    hippo = np.array(hippo, dtype=np.int64)
    print("axial voxel axis per volume", dict(zip(*np.unique(axes, return_counts=True))), "min |cos| with S-I", round(min(cosines), 4), flush=True)
    print("hippocampal volume (voxels)", stats(hippo), flush=True)

    # test set, quartiles, folds
    n_test = int(round(TEST_FRAC * n))
    test = np.sort(np.random.default_rng(SEED).permutation(n)[:n_test])
    pool = np.setdiff1d(np.arange(n), test)
    edges = np.quantile(hippo[pool], [0.25, 0.5, 0.75])
    vy = np.searchsorted(edges, hippo).astype(np.int64)
    print("test volumes", len(test), "pool", len(pool), "quartile edges (voxels)", edges.tolist(),
          "pool per quartile", np.bincount(vy[pool], minlength=4).tolist(), "test per quartile", np.bincount(vy[test], minlength=4).tolist(), flush=True)
    skf = StratifiedKFold(n_splits=N_PARTS, shuffle=True, random_state=SEED)
    parts = [pool[p] for _, p in skf.split(np.zeros(len(pool)), vy[pool])]
    folds = [(np.sort(np.setdiff1d(pool, parts[f])), np.sort(parts[f])) for f in range(N_FOLDS)]
    for f, (tr, va) in enumerate(folds):
        assert len(np.intersect1d(tr, va)) == 0 and len(np.intersect1d(tr, test)) == 0 and len(np.intersect1d(va, test)) == 0
        assert len(tr) + len(va) + len(test) == n
        print(f"fold {f}: train volumes {len(tr)} val {len(va)} test {len(test)}; val per quartile {np.bincount(vy[va], minlength=4).tolist()}", flush=True)
    assert all(len(np.intersect1d(folds[a][1], folds[b][1])) == 0 for a in range(N_FOLDS) for b in range(a + 1, N_FOLDS)), "validation parts overlap"

    # slices: pool first (as train_*), then test
    data = {}
    slice_count = np.zeros(n, dtype=np.int64)
    first = np.zeros(n, dtype=np.int64)       # index of a volume's first slice inside its set
    for key, members in (("train", pool), ("test", test)):
        ims, mks, labs, vol, sl, fgs = [], [], [], [], [], []
        for v in members:
            img, lab, ax = vols[v]
            keep, a, b, cl = slices_of(img, lab, ax, size)
            clipped_vox += cl
            total_vox += len(keep) * size * size
            first[v] = len(ims)
            slice_count[v] = len(keep)
            ims += a
            mks += b
            labs += [vy[v]] * len(keep)
            vol += [case_id[v]] * len(keep)
            sl += keep
        data[key] = dict(images=np.stack(ims), masks=np.stack(mks), labels=np.array(labs, dtype=np.int64), volume=np.array(vol, dtype=np.int64),
                         slice=np.array(sl, dtype=np.int64))
        data[key]["foreground"] = data[key]["masks"].astype(bool).mean((1, 2))
        d = data[key]
        print(key, d["images"].shape, "mask max", int(d["masks"].max()), "foreground median", round(float(np.median(d["foreground"])), 4),
              "images left with no foreground", int((d["foreground"] == 0).sum()), flush=True)
        assert int((d["foreground"] == 0).sum()) == 0, "a kept slice lost its foreground in the resize"
    print(f"clipped pixels at +-{CLIP} sd: {clipped_vox} of {total_vox} ({100.0 * clipped_vox / total_vox:.4f} percent)", flush=True)
    data["val"] = dict(images=np.zeros((0, size, size, 3), np.uint8), masks=np.zeros((0, size, size), np.uint8), labels=np.zeros(0, np.int64),
                       volume=np.zeros(0, np.int64), slice=np.zeros(0, np.int64), foreground=np.zeros(0))
    print("slices per volume", stats(slice_count), flush=True)

    def slices_in(v):            # indices of volume v's slices inside its set (pool -> train_*, test -> test_*)
        return np.arange(first[v], first[v] + slice_count[v], dtype=np.int64)

    # images npz, labels npz
    f_img = os.path.join(out, f"hippocampus_{size}.npz")
    save = {}
    for key in ("train", "val", "test"):
        for part in ("images", "masks", "labels", "volume"):
            save[f"{key}_{part}"] = data[key][part]
    save["num_classes"] = np.array(1)
    np.savez(f_img, **save)
    f_lab = os.path.join(out, "hippocampus_labels.npz")
    lab_save = {"edges": edges, "case_names": np.array(names), "case_id": case_id, "case_hippo_voxels": hippo, "case_quartile": vy,
                "case_slices": slice_count, "case_axial_axis": np.array(axes), "test_cases": test, "pool_cases": pool,
                "fold_val_cases": np.stack([va for _, va in folds]), "seed": np.array(SEED), "clip_sd": np.array(CLIP)}
    for key in ("train", "val", "test"):
        d = data[key]
        lab_save[f"{key}_labels"], lab_save[f"{key}_foreground"], lab_save[f"{key}_slice"] = d["labels"], d["foreground"], d["slice"]
        lab_save[f"{key}_names"] = np.array([f"hippocampus_{v:03d}_s{s:03d}" for v, s in zip(d["volume"], d["slice"])])
    np.savez(f_lab, **lab_save)

    # splits
    pool_pos = {int(v): i for i, v in enumerate(pool)}
    facts = {"source": "MSD Task04_Hippocampus, imagesTr/labelsTr", "volumes": n, "test_volumes": int(len(test)), "pool_volumes": int(len(pool)),
             "seed": SEED, "clip_sd": CLIP, "size": size, "axial_axis_counts": {str(k): int(v) for k, v in zip(*np.unique(axes, return_counts=True))},
             "axial_min_abs_cos": round(min(cosines), 4), "shapes": stats(np.array([np.prod(s) for s in shapes])),
             "spacing_mm_unique": sorted({tuple(s) for s in spacings}), "quartile_edges_voxels": edges.tolist(),
             "pool_per_quartile": np.bincount(vy[pool], minlength=4).tolist(), "test_per_quartile": np.bincount(vy[test], minlength=4).tolist(),
             "slices": {"pool": int(len(data["train"]["labels"])), "test": int(len(data["test"]["labels"])),
                        "total": int(len(data["train"]["labels"]) + len(data["test"]["labels"]))},
             "slices_per_volume": stats(slice_count), "hippo_voxels": stats(hippo),
             "clipped_pixel_percent": round(100.0 * clipped_vox / total_vox, 5),
             "foreground_share": {"pool": stats(data["train"]["foreground"]), "test": stats(data["test"]["foreground"]),
                                  **{f"pool_q{q}": stats(data["train"]["foreground"][data["train"]["labels"] == q]) for q in range(4)}},
             "folds": [], "splits": {}}
    for f, (tr, va) in enumerate(folds):
        facts["folds"].append({"fold": f, "train_volumes": int(len(tr)), "val_volumes": int(len(va)), "train_slices": int(slice_count[tr].sum()),
                               "val_slices": int(slice_count[va].sum()), "test_slices": int(slice_count[test].sum()), "val_cases": case_id[va].tolist()})
    files = [f_img, f_lab]
    for split_name, kw in SPLITS.items():
        assign, moves = make_splits(vy, pool, test, folds, slice_count, **kw)
        s = {"n_clients": M, "n_folds": N_FOLDS, "classes": kw["classes"], "alpha": kw["alpha"], "iid": False, "cap": 0}
        sf = {"moves": moves, "folds": []}
        for f, fold in enumerate(assign):
            tr, va = folds[f]
            rows = []
            for split, members in (("train", tr), ("val", va), ("test", test)):
                got = np.sort(np.concatenate(fold[split]))
                assert np.array_equal(got, np.sort(members)), f"{split_name} f{f} {split}: clients do not partition the set"
            for k in range(M):
                tv, vv, ev = fold["train"][k], fold["val"][k], fold["test"][k]
                assert len(tv) and len(vv) and len(ev), f"{split_name} f{f} c{k}: an empty set"
                for a, b in ((tv, vv), (tv, ev), (vv, ev)):
                    assert len(np.intersect1d(a, b)) == 0, f"{split_name} f{f} c{k}: a patient in two sets"
                tr_idx = np.concatenate([slices_in(v) for v in tv])
                va_idx = np.concatenate([slices_in(v) for v in vv])
                te_idx = np.concatenate([slices_in(v) for v in ev])
                s[f"f{f}_noniid_train_c{k}"] = np.sort(tr_idx)
                s[f"f{f}_noniid_val_c{k}"] = np.sort(va_idx)
                s[f"f{f}_noniid_test_c{k}"] = np.sort(te_idx)
                s[f"f{f}_held_c{k}"] = np.flatnonzero(np.bincount(vy[tv], minlength=4) > 0)
                assert all(pool_pos.get(int(v)) is not None for v in np.concatenate([tv, vv]))
                rows.append({"client": k, "train_slices": int(len(tr_idx)), "val_slices": int(len(va_idx)), "test_slices": int(len(te_idx)),
                             "train_volumes": int(len(tv)), "val_volumes": int(len(vv)), "test_volumes": int(len(ev)),
                             "train_quartile_volumes": np.bincount(vy[tv], minlength=4).tolist(),
                             "val_quartile_volumes": np.bincount(vy[vv], minlength=4).tolist(),
                             "test_quartile_volumes": np.bincount(vy[ev], minlength=4).tolist(),
                             "train_fg_mean": round(float(data["train"]["foreground"][tr_idx].mean()), 4),
                             "train_cases": case_id[tv].tolist(), "val_cases": case_id[vv].tolist(), "test_cases": case_id[ev].tolist()})
            # whole patients: every slice of the set's volumes sits with exactly one client, with all slices of its volume
            for split in ("train", "val", "test"):
                idx = np.concatenate([s[f"f{f}_noniid_{split}_c{k}"] for k in range(M)])
                assert len(np.unique(idx)) == len(idx), f"{split_name} f{f} {split}: a slice with two clients"
                vols_of = data["test" if split == "test" else "train"]["volume"]
                for k in range(M):
                    mine = set(vols_of[s[f"f{f}_noniid_{split}_c{k}"]].tolist())
                    others = set(vols_of[np.concatenate([s[f"f{f}_noniid_{split}_c{j}"] for j in range(M) if j != k])].tolist())
                    assert not mine & others, f"{split_name} f{f} {split}: a patient split between clients"
            # across sets within the fold: no patient in two of train / val / test
            tv_all = set(data["train"]["volume"][np.concatenate([s[f"f{f}_noniid_train_c{k}"] for k in range(M)])].tolist())
            vv_all = set(data["train"]["volume"][np.concatenate([s[f"f{f}_noniid_val_c{k}"] for k in range(M)])].tolist())
            ev_all = set(data["test"]["volume"].tolist())
            assert not (tv_all & vv_all) and not (tv_all & ev_all) and not (vv_all & ev_all), f"{split_name} f{f}: a patient in two sets"
            tr_sizes = np.array([r["train_slices"] for r in rows])
            assert kw["classes"] or tr_sizes.min() >= MIN_FRAC * tr_sizes.sum() / M, f"{split_name} f{f}: a client below the floor"
            sf["folds"].append({"fold": f, "shares": np.round(fold["shares"], 4).tolist(), "clients": rows,
                                "train_slices_min_over_even": round(float(tr_sizes.min() / (tr_sizes.sum() / M)), 4)})
        path = os.path.join(out, f"{split_name}_m{M}.npz")
        np.savez(path, **s)
        files.append(path)
        facts["splits"][split_name] = sf
        print(f"\n== {split_name} ({'pathological, 2 of 4 quartiles' if kw['classes'] else 'Dirichlet 0.1 over the quartiles, floor 0.3'}); "
              f"volume moves (fold, set, rule, to client): {len(moves)} {[(m['fold'], m['split'], m['kind'], m['to']) for m in moves]}", flush=True)
        for fo in sf["folds"]:
            print(f"fold {fo['fold']}: smallest client train = {fo['train_slices_min_over_even']} x even share", flush=True)
            print("  client  train(vol)  val(vol)  test(vol)  quartiles held [train volumes per quartile]  train fg mean", flush=True)
            for r in fo["clients"]:
                print(f"  c{r['client']}  {r['train_slices']:5d} ({r['train_volumes']:2d})  {r['val_slices']:4d} ({r['val_volumes']:2d})  "
                      f"{r['test_slices']:4d} ({r['test_volumes']:2d})  {r['train_quartile_volumes']}  {r['train_fg_mean']:.4f}", flush=True)
    for split in ("pool", "test"):
        print(f"foreground share, {split} slices:", facts["foreground_share"][split], flush=True)
    for q in range(4):
        print(f"foreground share, pool quartile {q}:", facts["foreground_share"][f"pool_q{q}"], flush=True)
    facts["builder_md5"] = md5(os.path.abspath(__file__))
    f_facts = os.path.join(out, "hippocampus_facts.json")
    json.dump(facts, open(f_facts, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    files.append(f_facts)
    with open(os.path.join(out, "md5s.txt"), "w") as fh:
        for p in files:
            line = f"{md5(p)}  {os.path.basename(p)}  {os.path.getsize(p)} bytes"
            fh.write(line + "\n")
            print(line, flush=True)
    print("BUILD_DONE", flush=True)


def inspect(root: str, k: int) -> None:
    names = cases(root)
    print("cases", len(names), names[:3], names[-3:])
    for s in names[:k]:
        img, lab, aff, f = load_case(root, s)
        ax, cs = axial_axis(aff)
        z = (img - img.mean()) / (img.std() + 1e-8)
        n_fg = [int(np.take(lab > 0, i, axis=ax).any()) for i in range(img.shape[ax])]
        print(s, f, "axial axis", ax, round(cs, 3), "affine diag", np.round(np.diag(aff)[:3], 3).tolist(), "img min/max", round(float(img.min()), 1), round(float(img.max()), 1),
              "zero share", round(float((img == 0).mean()), 4), "clip>3/4/5 sd", [round(float((np.abs(z) > t).mean()), 5) for t in (3, 4, 5)],
              "labels", np.bincount(lab.ravel(), minlength=3).tolist(), "slices with fg", sum(n_fg), "of", img.shape[ax])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["inspect", "build"])
    ap.add_argument("root")
    ap.add_argument("out", nargs="?", default="5")
    ap.add_argument("--size", type=int, default=128)
    a = ap.parse_args()
    if a.mode == "inspect":
        inspect(a.root, int(a.out))
    else:
        build(a.root, a.out, a.size)
