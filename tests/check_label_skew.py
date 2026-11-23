"""Checks of data/label_skew.py on synthetic labels: every image goes to exactly one client, every class is held by
somebody, clients hold exactly C classes, Dirichlet clients respect the size floor. Run: PYTHONPATH=. python tests/check_label_skew.py"""
import tempfile
from pathlib import Path

import numpy as np

from unifiedfl.data.label_skew import make_label_skew

rng = np.random.default_rng(0)
K = 38
with tempfile.TemporaryDirectory() as t:
    src = Path(t) / "d.npz"
    np.savez(src, train_labels=rng.integers(0, K, 6000), val_labels=rng.integers(0, K, 1000),
             test_labels=rng.integers(0, K, 1500))
    for m, c, a in ((10, 10, 0.0), (30, 10, 0.0), (10, 4, 0.0), (10, 0, 0.1)):
        out = Path(t) / f"s{m}_{c}_{a}.npz"
        make_label_skew(str(src), str(out), m, classes=c, alpha=a)
        s = np.load(out)
        for f in range(3):
            tr = np.concatenate([s[f"f{f}_noniid_train_c{k}"] for k in range(m)])
            va = np.concatenate([s[f"f{f}_noniid_val_c{k}"] for k in range(m)])
            te = np.concatenate([s[f"f{f}_noniid_test_c{k}"] for k in range(m)])
            assert len(np.unique(tr)) == len(tr) and len(np.unique(va)) == len(va), "image in two clients"
            assert not set(tr) & set(va), "train and validation overlap"
            assert len(tr) + len(va) == 7000 and len(te) == 1500, "images lost"
            held = [s[f"f{f}_held_c{k}"] for k in range(m)]
            assert len(set(np.concatenate(held))) == K, "class held by nobody"
            if a:
                sizes = [len(s[f"f{f}_noniid_train_c{k}"]) for k in range(m)]
                assert min(sizes) >= 0.29 * len(tr) / m, f"client below the size floor: {min(sizes)}"
            if c:
                assert {len(h) for h in held} == {c}, f"clients must hold {c} classes: {sorted(len(h) for h in held)}"
        print(f"ok m={m} C={c} alpha={a}: classes held {sorted(len(h) for h in held)[:3]}.."
              f" images per client {min(len(s[f'f2_noniid_train_c{k}']) for k in range(m))}-"
              f"{max(len(s[f'f2_noniid_train_c{k}']) for k in range(m))}")
        s.close()                                            # Windows cannot delete an open npz
    out = Path(t) / "iid.npz"                                # exact even shares, and the cap keeps class shares
    make_label_skew(str(src), str(out), 10, iid=True, cap=3500)
    s = np.load(out)
    sizes = [len(s[f"f0_noniid_train_c{k}"]) for k in range(10)]
    assert max(sizes) - min(sizes) <= K, sizes
    assert 3300 <= sum(sizes) + sum(len(s[f"f0_noniid_val_c{k}"]) for k in range(10)) <= 3600, sum(sizes)
    assert all(len(s[f"f0_held_c{k}"]) == K for k in range(10)), "IID client lacks a class"
    print("ok iid + cap, train images per client", min(sizes), "-", max(sizes))
    s.close()
print("all checks passed")
