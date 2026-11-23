# UnifiedFL

**UnifiedFL: Unified Federated Learning with Heterogeneous Networks on Multi-Task and Multi-Domain Large-Scale Images**

Furkan Pala and Islem Rekik, [BASIRA Lab](https://basira-lab.com/), Imperial-X (I-X) and Department of Computing, Imperial College London.

This repository holds the code of the UnifiedFL manuscript (in preparation).

## What UnifiedFL does

Clients such as hospitals and farms hold too few labeled images to train alone, must not pool their images, and run different networks. Standard federated learning averages the weights of one network, so every client must run the same network.

In UnifiedFL every client keeps its images and its own network:

1. Each client's network is described as a graph with one node per layer.
2. One graph neural network (GNN), trained by all clients together, reads that graph and scales and shifts the output of every layer for each image. A private gate that starts at zero controls this update, so a client starts from its own network.
3. Each client also trains a copy of one shallow shared network, which the server averages every round. It carries the classes a client has no images of, and a private gate that starts at zero adds its class scores to the client's prediction.
4. The server groups the clients whose changes to the GNN agree and averages the GNN inside these groups first, then across all clients.

The clients exchange only the GNN and the shallow shared network. Their images and their own networks stay local.

## Layout

| Path | Content |
|---|---|
| `unifiedfl/train_nmi.py` | Classification federations: UnifiedFL and its ablations |
| `unifiedfl/train_baselines.py` | Baselines for classification |
| `unifiedfl/dense/train_dense.py` | Segmentation federations: UnifiedFL, local training and dense baselines |
| `unifiedfl/train_mixed.py` | Classification and segmentation clients in one federation |
| `unifiedfl/models/` | The clients' networks, their graphs, the GNN and the adapter |
| `unifiedfl/federation/clustering.py` | Grouping of the clients on the server |
| `unifiedfl/data/` | Dataset loaders, label skew and folds |
| `unifiedfl/training/`, `unifiedfl/evaluation/` | Training loops, losses and metrics |
| `experiments/` | Dataset conversion, export of finished runs, tables and figures |
| `tests/` | Smoke tests and checks on synthetic data |

## Setup

```bash
pip install -r requirements.txt
```

The code needs PyTorch 2.5 or later and PyTorch Geometric 2.7 or later.

## Data

All datasets are public. The scripts `experiments/build_agri_npz.py`, `experiments/build_cifar100_npz.py`, `experiments/build_imagenette_npz.py` and `experiments/build_tiny_npz.py` convert them to the `.npz` format that the loaders read. Default paths point to the folder `data/`.

## Quick check

```bash
python tests/smoke_nmi.py <tmpdir>
```

This trains a small federation on synthetic data on the CPU. Each training script lists its options with `--help`.

## Status

We update this repository together with the manuscript. Job scripts for specific clusters and the lists of runs are not included. The first version of this repository is in the git history.

## License

MIT, see `LICENSE`.
