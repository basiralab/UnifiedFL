# UnifiedFL

**UnifiedFL: Unified Federated Learning with Heterogeneous Networks on Multi-Task and Multi-Domain Large-Scale Images**

Furkan Pala and Islem Rekik, [BASIRA Lab](https://basira-lab.com/), Imperial-X (I-X) and Department of Computing, Imperial College London.

This repository holds the code of the UnifiedFL manuscript (in preparation).

## What UnifiedFL does

Clients such as hospitals and farms hold too few labeled images to train alone, must not pool their images, and run different networks. Standard federated learning averages the weights of one network, so every client must run the same network.

In UnifiedFL every client keeps its images and its own network:

1. Each client's network is described as a graph with one node per layer.
2. One graph neural network (GNN), trained by all clients together, reads that graph and scales and shifts the output of every layer for each image. A private gate that starts at zero controls this update, so a client starts from its own network.
3. Each client also trains a copy of one shallow shared network, which the server averages every round. It carries knowledge of the classes a client has no images of, and a private gate that starts at zero adds its class scores to the client's prediction.
4. The server groups the clients whose changes to the GNN agree. It averages the GNN inside each group every 5 rounds and, after the first 30 rounds, across all clients every 20 rounds.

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
| `unifiedfl/data/` | Dataset loaders, label skew, folds, and the hippocampus and segmentation data builders |
| `unifiedfl/training/`, `unifiedfl/evaluation/` | Training loops, losses and metrics |
| `experiments/` | Dataset conversion, export of finished runs, paired tests (`analyze_runs.py`), tables and figures |
| `tests/` | Smoke tests and checks on synthetic data |

## Setup

```bash
pip install -r requirements.txt
```

We tested the code with Python 3.12 and PyTorch 2.12 on a CPU. It needs PyTorch 2.5 or later, PyTorch Geometric 2.7 or later, NumPy, SciPy, scikit-learn, Pillow and torchvision. Two scripts in `experiments/` also use python-pptx and pyarrow.

Run every command from the repository root, and create the folder `data/` first:

```bash
mkdir -p data/splits data/seg
```

## Data

All datasets are public. Each is converted once to an `.npz` file of images and labels, and each setting reads a split file that assigns images to clients and folds. The paths below are the ones the commands in this README use; every script also takes its paths as arguments.

**Medical images.** PathMNIST, BloodMNIST and OrganAMNIST come from the MedMNIST release as `.npz` files. Put them in `data/medmnist/` under their release names, `pathmnist.npz` at 28 pixels and `pathmnist_64.npz` at 64 pixels.

**Agricultural images.** PlantVillage, DeepWeeds, Cassava and PlantDoc are converted by one script. It expects the folders `PlantVillage/` (with the official color image lists in `PlantVillage/splits/`), `DeepWeeds_classification/data/`, `plant_doc_classification/data/` and `cassava-leaf-disease-classification/` under one root:

```bash
python experiments/build_agri_npz.py <agri_root> data/agri_npz --size 28 64
```

**Everyday images.** CIFAR-100, Imagenette and Tiny ImageNet are converted from their official archives:

```bash
python experiments/build_cifar100_npz.py cifar-100-python.tar.gz data/classical/cifar100.npz
python experiments/build_imagenette_npz.py imagenette2-160.tgz data/classical/imagenette_64.npz --size 64
python experiments/build_tiny_npz.py tiny-imagenet-200.zip data/classical/tiny_imagenet_64.npz
```

**Split files for classification.** The label-skew builder writes the client splits and the three folds of one dataset. Use `--classes C` for pathological skew (every client holds C classes), `--alpha A` for Dirichlet skew, or `--iid` for none. For example, ten clients on PlantVillage with ten classes each:

```bash
python -m unifiedfl.data.label_skew --npz data/agri_npz/plantvillage_64.npz --out data/splits/plantvillage_pat10_m10.npz --clients 10 --classes 10
```

The multi-domain cohorts join several datasets into one federation, with the same number of clients per domain:

```bash
python -m unifiedfl.data.multidomain --out-npz data/multidomain/agri3.npz --out-splits data/splits/agri3.npz --per-domain 10 --domain <name>=<npz path>:<classes per client> ...
```

**Segmentation.**

- *Skin lesions:* ISIC 2018, task 1. Put the official input and ground-truth folders in `data/seg/isic2018/`, under their release names (`ISIC2018_Task1-2_<split>_Input`, `ISIC2018_Task1_<split>_GroundTruth`). Then build the labels, the images at 128 pixels and the splits (two lesion-size quartiles per client):

  ```bash
  python -m unifiedfl.data.seg_labels isic data/seg data/seg/isic_labels.npz
  python -m unifiedfl.dense.data isic data/seg data/seg/isic_labels.npz data/seg/isic_128.npz --size 128
  python -m unifiedfl.data.label_skew --npz data/seg/isic_labels.npz --out data/splits/isic_fgpat2_m10.npz --clients 10 --classes 2
  ```

- *Leaf lesions:* the public release of PlantSeg in `data/seg/plantseg/plantseg/` (`Metadata.csv`, `images/`, `annotations/`). It is built with the same three commands as ISIC, with `plantseg` in place of `isic` and `--classes 20` for the splits.

- *Hippocampus:* the hippocampus task of the Medical Segmentation Decathlon (`Task04_Hippocampus`). One command writes the slices at 128 pixels and both split files (`hippo_vqpat2_m10.npz` and `hippo_vqdir01_m10.npz`):

  ```bash
  python -m unifiedfl.data.hippocampus build <Task04_Hippocampus> data/seg/hippocampus --size 128
  ```

For every dataset, a Dirichlet split with `--alpha 0.1` gives the high-heterogeneity setting of the paper.

## Reproduce one setting

**UnifiedFL on PlantVillage at extreme data heterogeneity**, fold 0:

```bash
python -m unifiedfl.train_nmi --npz data/agri_npz/plantvillage_64.npz --splits data/splits/plantvillage_pat10_m10.npz \
  --zoo conv4 --split-kind noniid --fold 0 \
  --graph v2 --evidence --readout --film-port evidence \
  --proxy --proxy-fusion \
  --method twostage --cluster-by update --select-after-sync \
  --out-dir runs/pvil_unifiedfl_f0
```

- `--npz`, `--splits`, `--split-kind` and `--fold` choose the data, the clients and the fold.
- `--zoo` chooses the clients' networks.
- `--graph v2 --evidence --readout --film-port evidence` build the graph of each network and the GNN that reads it.
- `--proxy --proxy-fusion` add the shallow shared network and its gate.
- `--method twostage --cluster-by update` average the GNN in groups of clients whose updates agree. With `--select-after-sync`, each client chooses its best round after the averaging.
- Run folds 1 and 2 the same way.

**A baseline, FedMRL**, on the same setting:

```bash
python -m unifiedfl.train_baselines --npz data/agri_npz/plantvillage_64.npz --splits data/splits/plantvillage_pat10_m10.npz \
  --zoo conv4 --split-kind noniid --fold 0 \
  --method fedmrl --mrl-global cnn_a --mrl-d1 128 --mrl-d2 512 \
  --batch-size 32 --select-by loss --no-augment --lr-backbone 1e-3 --weight-decay 1e-2 --rounds 100 \
  --out-dir runs/pvil_fedmrl_f0
```

**UnifiedFL for segmentation** on skin lesions at extreme data heterogeneity:

```bash
python -m unifiedfl.dense.train_dense --npz data/seg/isic_128.npz --splits data/splits/isic_fgpat2_m10.npz \
  --zoo seg1 --fold 0 --method twostage --cluster-by update --proxy --proxy-fusion --rounds 100 \
  --out-dir runs/isic_unifiedfl_f0
```

Here `--proxy-fusion` adds the shared network's class scores through a private gate that starts at zero. The paper also reports a second form of this gate, a mixing weight fitted after training; its evaluation script will follow in this repository.

Each run writes its scores to `results/summary.json` in its output folder. `experiments/export_runs_csv.py` collects finished runs into one table, and `experiments/analyze_runs.py` computes the paired tests. The paper calls a difference significant when the Holm-corrected paired t-test and the Wilcoxon test both give p below 0.05.

## Tests

These checks run on a CPU with synthetic data:

```bash
python -m pytest tests/test_port.py -q                  # about 40 s
PYTHONPATH=. python tests/smoke_nmi.py <tmpdir>         # about 4 minutes: trains a small federation
PYTHONPATH=. python tests/check_label_skew.py
PYTHONPATH=. python tests/check_multidomain.py
PYTHONPATH=. python tests/check_proxy_fusion.py
PYTHONPATH=. python tests/check_proxy_joint.py
PYTHONPATH=. python tests/check_v2f_grad.py
```

The other scripts in `tests/` train longer federations on synthetic data. The check of the mixed classification and segmentation federation needs our run-export scripts and is not included. Each training script lists its options with `--help`.

## Status

We update this repository together with the manuscript. Job scripts for specific clusters and the lists of runs are not included. The first version of this repository is in the git history.

## License

MIT, see `LICENSE`.
