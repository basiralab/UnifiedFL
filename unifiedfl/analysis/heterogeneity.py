"""Training-free measures of the two heterogeneity axes.

The experiments so far *set* heterogeneity with knobs (the Dirichlet concentration
alpha, and the number of backbone families) but never measured it, so no relation
between heterogeneity and performance could be stated. This module turns both
axes into numbers that can go on an x-axis.

Both measures are mean pairwise Jensen-Shannon divergence (log base 2) between
per-client distributions, so both are bounded in [0, 1] and share a scale:

    DH  data heterogeneity      over clients' LABEL distributions
    AH  architecture het.       over clients' LAYER-TYPE distributions

JSD is used rather than KL because it is symmetric, finite when supports differ
(the common case here: a skewed client may hold zero of a class), and bounded by
1 with log base 2 -- so 0 means "identical" and 1 means "disjoint" on both axes.

Both are computable BEFORE any training: DH from the partition, AH from the model
definitions. That matters because it lets us plot performance against a measured
quantity rather than against the knob that produced it, and lets us verify a
roster's heterogeneity before spending GPU time on it.

The mechanism-level counterpart of AH is zeta_arch from
`experiments/measure_zeta.py`, which measures how much the clients' *gradients*
w.r.t. the shared module disagree. That one requires a trained run and mixes in
adapted private state; this one is structural and free. Reporting both, and
their correlation, is the point -- see `experiments/make_hetero_figs.py`.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


# --------------------------------------------------------------------------- #
# core divergence
# --------------------------------------------------------------------------- #
def _normalise(counts: np.ndarray) -> np.ndarray:
    """Counts -> probability vector. All-zero rows become uniform (a client with
    no data carries no information, so it should not read as 'maximally different
    from everyone')."""
    c = np.asarray(counts, dtype=np.float64)
    total = c.sum()
    if total <= 0:
        return np.full(len(c), 1.0 / max(len(c), 1))
    return c / total


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    """JSD(p||q) in bits: 0 = identical, 1 = disjoint support."""
    p, q = _normalise(p), _normalise(q)
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0                      # 0*log0 := 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return float(np.clip(0.5 * _kl(p, m) + 0.5 * _kl(q, m), 0.0, 1.0))


def mean_pairwise_jsd(dists: Sequence[np.ndarray]) -> float:
    """Mean JSD over all unordered client pairs. 0 for a single client."""
    n = len(dists)
    if n < 2:
        return 0.0
    vals = [jensen_shannon(dists[i], dists[j])
            for i in range(n) for j in range(i + 1, n)]
    return float(np.mean(vals))


# --------------------------------------------------------------------------- #
# data heterogeneity
# --------------------------------------------------------------------------- #
def client_label_distributions(data) -> List[np.ndarray]:
    """Per-client label histogram over the client's own TRAIN shard."""
    C = data.num_classes
    out = []
    for shard in data.clients:
        y = data.train_labels[shard.train_idx]
        out.append(np.bincount(np.asarray(y).astype(int), minlength=C).astype(np.float64))
    return out


def data_heterogeneity(data) -> float:
    """DH in [0,1]: mean pairwise JSD between clients' label distributions.

    0 when every client sees the same label mix (IID); rises as the Dirichlet
    partition concentrates classes onto individual clients."""
    return mean_pairwise_jsd(client_label_distributions(data))


# --------------------------------------------------------------------------- #
# architectural heterogeneity
# --------------------------------------------------------------------------- #
def layer_type_distribution(family: str, num_classes: int = 9) -> np.ndarray:
    """Histogram of a family's modules over the graph LAYER_TYPE_MAP ids.

    Uses the same type map the architecture graph is built from, so AH is
    measured in exactly the vocabulary the shared GNN reads."""
    from unifiedfl.models.graph_constructor import LAYER_TYPE_MAP, _layer_type_id
    from unifiedfl.models.zoo import build_model

    model = build_model(family, num_classes)
    n_bins = max(LAYER_TYPE_MAP.values()) + 1
    hist = np.zeros(n_bins, dtype=np.float64)
    for m in model.modules():
        tid = _layer_type_id(m)
        if tid > 0:                       # 0 = not a meaningful layer
            hist[tid] += 1.0
    return hist


def arch_heterogeneity(families: Sequence[str], num_classes: int = 9,
                       _cache: Dict[str, np.ndarray] = {}) -> float:
    """AH in [0,1]: mean pairwise JSD between clients' layer-type distributions.

    0 when every client runs the same architecture; rises as the roster mixes
    convolutional, attention, token-mixing and fully-connected families."""
    dists = []
    for f in families:
        if f not in _cache:
            _cache[f] = layer_type_distribution(f, num_classes)
        dists.append(_cache[f])
    return mean_pairwise_jsd(dists)


# --------------------------------------------------------------------------- #
# convenience
# --------------------------------------------------------------------------- #
def describe(families: Sequence[str], data=None, num_classes: int = 9) -> Dict[str, float]:
    """Both axes for one experimental configuration."""
    out = {"AH": arch_heterogeneity(families, num_classes),
           "n_clients": len(families),
           "n_distinct_families": len(set(families))}
    if data is not None:
        out["DH"] = data_heterogeneity(data)
    return out


if __name__ == "__main__":
    # quick self-check of the AH scale over the rosters used in experiment E-A
    rosters = {
        "A0 all-simplecnn": ["simplecnn"] * 5,
        "A1 +vgg9":         ["simplecnn"] * 4 + ["vgg9"],
        "A2 +resnet18":     ["simplecnn"] * 3 + ["vgg9", "resnet18"],
        "A3 +vit_tiny":     ["simplecnn"] * 2 + ["vgg9", "resnet18", "vit_tiny"],
        "A4 +mixer_s":      ["simplecnn", "vgg9", "resnet18", "vit_tiny", "mixer_s"],
        "A5 +mlp":          ["simplecnn", "vgg9", "resnet18", "vit_tiny", "mlp"],
    }
    print(f"{'roster':>20} {'AH':>7}  families")
    for name, fams in rosters.items():
        print(f"{name:>20} {arch_heterogeneity(fams):>7.4f}  {len(set(fams))}")
