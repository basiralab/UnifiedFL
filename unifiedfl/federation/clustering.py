"""Client grouping for UnifiedFL's two-stage aggregation.

update  : Ward linkage on the directions of the clients' recent GNN updates (the sum
          of their local changes to phi since the last re-clustering, see
          update_clusters); the tree is cut at the number of clusters (2..m-1)
          that maximizes the mean silhouette score.
params  : the same on the clients' current GNN parameters phi_k (pilot version,
          called "dynamic" there; in the pilot it reproduced the architecture
          families at every round, because phi encodes the architecture).
static  : the same clustering, once, on topology descriptors of the clients'
          architecture graphs (architecture clusters, the uFedGNN ablation).
random  : control for "update": the cluster sizes update clustering would choose,
          with a random assignment of clients to clusters.
single  : one cluster with every client (same schedule, no grouping).
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def ward_silhouette(vectors: np.ndarray, standardize: bool = False,
                    max_clusters: int = 0) -> List[List[int]]:
    from scipy.cluster.hierarchy import fcluster, linkage
    from sklearn.metrics import silhouette_score
    X = np.asarray(vectors, dtype=np.float64)
    m = len(X)
    if m < 3:
        return [list(range(m))]
    if standardize:
        X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    Z = linkage(X, method="ward")
    k_hi = m - 1 if not max_clusters else min(m - 1, max_clusters)
    best, best_lab = -2.0, None
    for k in range(2, k_hi + 1):
        lab = fcluster(Z, t=k, criterion="maxclust")
        n = len(set(lab))
        if n < 2 or n >= m:
            continue
        s = silhouette_score(X, lab)
        if s > best:
            best, best_lab = s, lab
    if best_lab is None:
        return [list(range(m))]
    return [[int(i) for i in np.flatnonzero(best_lab == c)] for c in sorted(set(best_lab))]


def update_clusters(updates: np.ndarray, max_clusters: int = 0) -> Tuple[List[List[int]], np.ndarray]:
    """Clusters of clients whose GNN updates point the same way.

    Each client's accumulated update is scaled to unit length, the mean direction
    (the descent direction every client shares) is removed, and the residuals are
    scaled to unit length again. Euclidean distance between unit vectors is a
    monotone function of their cosine similarity, so Ward + silhouette on the
    residuals groups clients by how their data pull the shared GNN. Returns the
    clusters and the cosine similarities of the raw update directions."""
    U = np.asarray(updates, dtype=np.float64)
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    if norms.max() < 1e-12:                       # nothing moved (frozen GNN)
        return [list(range(len(U)))], np.ones((len(U), len(U)))
    U = U / np.maximum(norms, 1e-12)
    R = U - U.mean(0)
    R = R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-12)
    return ward_silhouette(R, max_clusters=max_clusters), U @ U.T


def labels_of(clusters: Sequence[Sequence[int]]) -> List[int]:
    lab = [0] * sum(len(c) for c in clusters)
    for j, c in enumerate(clusters):
        for i in c:
            lab[i] = j
    return lab


def random_like(clusters: Sequence[Sequence[int]], rng: np.random.Generator) -> List[List[int]]:
    m = sum(len(c) for c in clusters)
    perm = [int(i) for i in rng.permutation(m)]
    out, i = [], 0
    for c in clusters:
        out.append(sorted(perm[i:i + len(c)]))
        i += len(c)
    return out


def topology_descriptor(graph, model) -> List[float]:
    """Static structure of a client's architecture graph: log #params, #nodes,
    mean degree, and the shares of node types (conv / linear / attention / norm / block); types 17-19 are
    the ViTs' stem (conv), attention and MLP blocks (graph_constructor.LAYER_TYPE_MAP)."""
    import math
    x = graph.raw_x.detach().cpu().numpy()
    n = graph.num_nodes
    deg = graph.data.edge_index.size(1) / max(n, 1)
    t = x[:, 0]
    share = lambda ids: float(np.isin(t, ids).mean())
    return [math.log(sum(p.numel() for p in model.parameters())), float(n), float(deg),
            share([5, 13, 15, 16, 17]), share([1, 14, 19]), share([4, 10, 18]), share([2, 6, 7]),
            share([8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19])]
