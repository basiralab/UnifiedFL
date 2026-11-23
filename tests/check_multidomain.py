"""Checks of data/multidomain.py on synthetic sets, through the real loader: images keep their domain's class, clients
stay in their domain, no image goes to two clients, test indices match labels. Run: PYTHONPATH=. python tests/check_multidomain.py"""
import json
import tempfile
from pathlib import Path

import numpy as np

from unifiedfl.data.medmnist_kfold import load_federated_kfold
from unifiedfl.data.multidomain import build

rng = np.random.default_rng(0)


def fake(path, K, n, value):
    """Every image is filled with value + its class, so a label can be read back from the pixels."""
    def part(m):
        y = rng.integers(0, K, m)
        return np.broadcast_to((value + y).reshape(-1, 1, 1, 1), (m, 8, 8, 3)).astype(np.uint8).copy(), y.reshape(-1, 1)
    tr, va, te = part(n), part(n // 10), part(n // 5)
    np.savez(path, train_images=tr[0], train_labels=tr[1], val_images=va[0], val_labels=va[1], test_images=te[0], test_labels=te[1])


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:     # Windows cannot delete an open npz
    t = Path(t)
    fake(t / "a.npz", 10, 3000, 0)
    fake(t / "b.npz", 4, 2000, 50)
    fake(t / "c.npz", 20, 6000, 100)
    meta = build([("a", str(t / "a.npz"), 4), ("b", str(t / "b.npz"), 2), ("c", str(t / "c.npz"), 8)],
                 str(t / "m.npz"), str(t / "s.npz"), per_domain=5, cap=2000)
    assert meta["offsets"] == {"a": [0, 10], "b": [10, 4], "c": [14, 20]} and meta["n_classes"] == 34, meta
    assert json.loads((t / "m.json").read_text())["n_classes"] == 34
    s = np.load(t / "s.npz")
    base = [0, 50, 100]
    off = [0, 10, 14]
    for f in range(3):
        data = load_federated_kfold(str(t / "m.npz"), str(t / "s.npz"), f)
        assert data.num_classes == 34 and len(data.clients) == 15
        seen = []
        for k, c in enumerate(data.clients):
            d = int(s["client_domain"][k])
            lab, px = data.train_labels[c.train_idx], data.train_images[c.train_idx][:, 0, 0, 0]
            assert (s["class_domain"][lab] == d).all(), "client got another domain's images"
            assert (px.astype(int) == lab - off[d] + base[d]).all(), "image and label disagree"
            assert set(lab.tolist()) <= set(s[f"f{f}_held_c{k}"].tolist())
            assert len(np.unique(lab)) == {0: 4, 1: 2, 2: 8}[d], "wrong number of classes on a client"
            te = data.test_labels[c.test_idx]
            assert (s["class_domain"][te] == d).all() and set(te.tolist()) <= set(lab.tolist()), "local test mix"
            seen.append(c.train_idx)
        seen = np.concatenate(seen)
        assert len(np.unique(seen)) == len(seen), "image in two clients"
        assert len(data.test_labels) == 600 + 400 + 1200, "test splits must stay whole"
    print("ok", meta["pool_images"], "pool images;", len(seen), "train images in the last fold")
    s.close()
print("all checks passed")
