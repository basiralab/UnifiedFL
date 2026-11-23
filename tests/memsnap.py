"""Run a training module with its snapshots held in memory instead of on disk: torch.save of a .../snapshot.pt path
(common.save_snapshot) keeps the bytes torch.save would write, torch.load of that path (common.load_snapshot) reads
them back; an empty file stands in for it, since load_snapshot checks that the path exists. Everything else is written as
usual. For the smoke runs of tests/check_vit_zoo.py on a nearly full disk (8 Nov 2026: C: had 0.2-0.4 GB free, and one
64 px zoo3 run writes about 0.5 GB of snapshots).

Run: python tests/memsnap.py unifiedfl.train_nmi <its arguments>
     or, for a test that starts its own runs, a sitecustomize.py on PYTHONPATH that imports this file and calls install()
"""
import io
import runpy
import sys

import torch

_save, _load, _mem = torch.save, torch.load, {}


def save(obj, f, *args, **kw):
    if str(f).endswith("snapshot.pt"):
        buf = io.BytesIO()
        _save(obj, buf, *args, **kw)
        _mem[str(f)] = buf.getvalue()
        open(f, "wb").close()
        return None
    return _save(obj, f, *args, **kw)


def load(f, *args, **kw):
    if str(f) in _mem:
        return _load(io.BytesIO(_mem[str(f)]), *args, **kw)
    return _load(f, *args, **kw)


def install() -> None:
    torch.save, torch.load = save, load


if __name__ == "__main__":
    install()
    module, sys.argv = sys.argv[1], sys.argv[1:]
    runpy.run_module(module, run_name="__main__", alter_sys=True)
