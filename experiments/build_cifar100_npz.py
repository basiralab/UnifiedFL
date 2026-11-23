"""Convert CIFAR-100 (cs.toronto.edu/~kriz/cifar-100-python.tar.gz) to the npz layout of the other sets.

100 fine classes, 32 x 32 RGB; official train / test lists; 10% of train (stratified) becomes validation. The pickles
are read with an unpickler that allows only plain data, since they come from a download.
Usage: python experiments/build_cifar100_npz.py <tar.gz> <out npz> [--seed 0]
"""
import argparse
import io
import pickle
import tarfile

import numpy as np


class DataOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module.split(".")[0], name) in {("numpy", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing {module}.{name}: only plain data expected")


def part(tar, name):
    d = DataOnly(io.BytesIO(tar.extractfile(f"cifar-100-python/{name}").read()), encoding="bytes").load()
    x = np.frombuffer(d[b"data"], dtype=np.uint8) if isinstance(d[b"data"], bytes) else np.asarray(d[b"data"], dtype=np.uint8)
    return x.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), np.asarray(d[b"fine_labels"], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tar")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    with tarfile.open(a.tar) as t:
        x, y = part(t, "train")
        te_x, te_y = part(t, "test")
    val = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        members = rng.permutation(np.flatnonzero(y == c))
        val[members[:len(members) // 10]] = True
    np.savez(a.out, train_images=x[~val], train_labels=y[~val].reshape(-1, 1), val_images=x[val],
             val_labels=y[val].reshape(-1, 1), test_images=te_x, test_labels=te_y.reshape(-1, 1))
    print("wrote", a.out, "train", int((~val).sum()), "val", int(val.sum()), "test", len(te_y), "classes", len(np.unique(y)))


if __name__ == "__main__":
    main()
