"""Measured non-IID-ness of every split and architecture heterogeneity of every zoo, so a setting has a number, not a name.

heterogeneity_data.csv: split, clients, images per client (min, median, max), classes held (min, median, max), mean
Jensen-Shannon divergence (base 2) of each client's label distribution from the pooled one, mean pairwise total variation.
Means over folds. heterogeneity_arch.csv: zoo, clients, distinct architectures, kinds of block, log10 range of parameter
counts, range of block counts, mean pairwise difference of the block-count and log-width profile.
Usage: python experiments/measure_heterogeneity.py <root> <out dir> <split name>=<data npz relative to root/data> ...
"""
import csv
import os
import sys

import numpy as np


def js(p, q):
    m = (p + q) / 2
    kl = lambda a, b: float(np.sum(a[a > 0] * np.log2(a[a > 0] / b[a > 0])))
    return (kl(p, m) + kl(q, m)) / 2


def data_row(split_path, labels):
    s = np.load(split_path)
    m, K = int(s["n_clients"]), int(labels.max()) + 1
    out = []
    for f in range(int(s["n_folds"]) if "n_folds" in s.files else 3):
        hist = np.stack([np.bincount(labels[s[f"f{f}_noniid_train_c{k}"]], minlength=K) for k in range(m)]).astype(float)
        n, held = hist.sum(1), (hist > 0).sum(1)
        dist = hist / hist.sum(1, keepdims=True)
        pool = hist.sum(0) / hist.sum()
        tv = [0.5 * np.abs(dist[a] - dist[b]).sum() for a in range(m) for b in range(a + 1, m)]
        out.append([m, n.min(), np.median(n), n.max(), held.min(), np.median(held), held.max(),
                    np.mean([js(dist[k], pool) for k in range(m)]), np.mean(tv)])
    return np.mean(out, axis=0)


def arch_row(zoo):
    import torch
    from unifiedfl.models.model_graph import build_block_graph
    from unifiedfl.models.zoo import ZOOS, build_model, count_params
    fams = [f.strip() for f in ZOOS.get(zoo, zoo).split(",") if f.strip()]
    device, params, blocks, prof, kinds = torch.device("cpu"), [], [], [], set()
    for f in fams:
        model = build_model(f, 38, in_ch=3, img=64)
        g = build_block_graph(model, f, device, 3, 64, 38)
        params.append(count_params(model))
        blocks.append(len(g.blocks))
        prof.append(np.array([len(g.blocks), np.mean(np.log2(g.widths))]))
        kinds.add(f.split("_")[0])
    diff = [np.abs(prof[a] - prof[b]).sum() for a in range(len(fams)) for b in range(a + 1, len(fams))]
    return [zoo, len(fams), len(set(fams)), len(kinds), np.log10(max(params) / min(params)), max(blocks) - min(blocks), float(np.mean(diff))]


def main():
    root, out = sys.argv[1], sys.argv[2]
    labels = {}
    with open(os.path.join(out, "heterogeneity_data.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "clients", "images_min", "images_median", "images_max", "classes_min", "classes_median", "classes_max",
                    "js_from_pooled", "pairwise_tv"])
        for spec in sys.argv[3:]:
            name, rel = spec.split("=")
            npz = os.path.join(root, "data", rel)
            if npz not in labels:
                z = np.load(npz)
                labels[npz] = np.concatenate([z["train_labels"], z["val_labels"]]).ravel().astype(np.int64)
            sub = "multidomain" if name.endswith("_splits") else "splits"
            w.writerow([name] + [round(float(x), 4) for x in data_row(os.path.join(root, "data", sub, name + ".npz"), labels[npz])])
    with open(os.path.join(out, "heterogeneity_arch.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["zoo", "clients", "architectures", "kinds", "log10_param_range", "block_count_range", "mean_profile_distance"])
        for zoo in ("same_cnn", "same_mlp", "conv4", "zoo1", "zoo1x2", "zoo1x3"):
            w.writerow([round(x, 4) if isinstance(x, float) else x for x in arch_row(zoo)])
    print("wrote heterogeneity_data.csv and heterogeneity_arch.csv in", out)


if __name__ == "__main__":
    main()
