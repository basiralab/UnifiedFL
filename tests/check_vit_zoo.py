"""Small ViTs in the NMI zoo (8 Nov 2026): zoo3 = cnn_a, cnn_b, cnn_c, unet, mlp_a, mlp_d, mlp_f, vit_a, vit_b, vit_c.

Unit part:
  1. every member of the old registry builds exactly what it built at 0445cc6 (same seed -> identical state_dict) at 28, 32 and
     64 px with 1 and 3 channels; the old zoo strings and hook targets are unchanged; the v1 module graphs of zoo1 hold no ViT
     node type, so their topology descriptors (the twostage reference clusters) are unchanged;
  2. the ViTs: patch 4, 4, 8 and 49, 64, 64 tokens at 28, 32, 64 px; the block graph is input, stem, one node per attention
     half and per MLP half, output; every block node is a token node of the ViT's width;
  3. the six statistics of a token tensor (B, N, D) equal those of the same tensor laid out as a conv map (B, D, N, 1): tokens
     play the part of spatial positions, features the part of channels;
  4. PortFiLM on every ViT block is the identity at alpha 0, and h + alpha (g h + b) with one (g, b) per feature, the same for
     every token, otherwise.
CPU part (given a resolution): zoo3 on synthetic data, 10 clients: the UnifiedFL line, with --no-cond, --static-code and
--graph-topo none, local training, FedProto, FedTGP, FedGH and FedMRL (the flags of the cohort plans); every run must write
results/summary.json for all its clients. Arm "late": the UnifiedFL line with cnn_b, unet, mlp_d and vit_b held out (--late
1,3,5,8), which must also write results/late.json.

Run: python tests/check_vit_zoo.py <tmpdir>                                   (unit part only)
     python tests/check_vit_zoo.py <tmpdir> <img> <channels> <rounds> [arm,...]  (unit part skipped, CPU runs)
     with MEMSNAP=1 set, the runs keep their snapshots in memory (tests/memsnap.py), for a nearly full disk
"""
import json
import os
import shutil
import subprocess
import sys
import time
import types

import numpy as np
import torch

from unifiedfl.federation.clustering import topology_descriptor
from unifiedfl.models import zoo
from unifiedfl.models.dynamic_graph import sample_stats
from unifiedfl.models.graph_constructor import build_graph
from unifiedfl.models.model_graph import PortFiLM, build_block_graph, channel_means

BASE = "0445cc6"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CPU = torch.device("cpu")


def old_zoo():
    src = subprocess.run(["git", "show", f"{BASE}:unifiedfl/models/zoo.py"], cwd=REPO, capture_output=True, text=True,
                         check=True).stdout
    mod = types.ModuleType("zoo_base")
    exec(compile(src, "zoo_base.py", "exec"), mod.__dict__)
    return mod


def unit() -> None:
    old = old_zoo()
    assert all(zoo.ZOOS[k] == v for k, v in old.ZOOS.items()), "an old zoo string changed"
    assert all(zoo.FAMILY_TARGETS[k] == tuple(getattr(zoo, c.__name__) for c in v) for k, v in old.FAMILY_TARGETS.items())
    n = 0
    for fam in old.FAMILY_TARGETS:
        for img in (28, 32, 64):
            for ch in (1, 3):
                torch.manual_seed(0)
                a = old.build_model(fam, 10, in_ch=ch, img=img).state_dict()
                torch.manual_seed(0)
                b = zoo.build_model(fam, 10, in_ch=ch, img=img).state_dict()
                assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a), (fam, img, ch)
                n += 1
    print(f"OK  old members: {len(old.FAMILY_TARGETS)} families x 3 sizes x 2 channel counts = {n} builds, identical "
          f"state_dicts to {BASE}; old zoo strings and hook targets unchanged")

    def descriptor_base(graph, model):                  # the formula at 0445cc6 (clustering.topology_descriptor)
        import math
        t = graph.raw_x[:, 0].numpy()
        share = lambda ids: float(np.isin(t, ids).mean())
        return [math.log(sum(p.numel() for p in model.parameters())), float(graph.num_nodes),
                float(graph.data.edge_index.size(1) / max(graph.num_nodes, 1)), share([5, 13, 15, 16]), share([1, 14]),
                share([4, 10]), share([2, 6, 7]), share([8, 9, 10, 11, 12, 14, 15, 16])]

    for fam in dict.fromkeys(zoo.ZOOS["zoo1"].split(",")):
        m = zoo.build_model(fam, 10, in_ch=3, img=32)
        g = build_graph(m, fam, CPU)
        assert g.raw_x[:, 0].max() <= 16, fam
        assert topology_descriptor(g, m) == descriptor_base(g, m), fam
    print("OK  zoo1's v1 module graphs hold node types 1-16 only; topology descriptors unchanged")

    for fam, (depth, dim, heads) in zoo.VIT_SPEC.items():
        for img, patch, tokens in ((28, 4, 49), (32, 4, 64), (64, 8, 64)):
            for ch in (1, 3):
                m = zoo.build_model(fam, 7, in_ch=ch, img=img)
                assert m.patch == patch and m.stem.pos.shape[1] == tokens, (fam, img)
                assert m(torch.randn(2, ch, img, img)).shape == (2, 7)
            g = build_block_graph(m, fam, CPU, ch, img, 7)
            kinds = [type(b).__name__ for _, b in g.blocks]
            assert kinds == ["PatchEmbed"] + ["ViTAttnBlock", "ViTMLPBlock"] * depth, kinds
            assert g.num_nodes == 2 * depth + 3 and set(g.widths) == {dim}
            assert (g.static_x[1:-1, 5] == 1).all() and g.static_x[-1, 4] == 1    # block nodes: tokens; output: vector
            assert len(build_graph(m, fam, CPU).node_modules) > g.num_nodes      # v1 graph (twostage descriptor) builds
        print(f"OK  {fam}: depth {depth}, width {dim}, {heads} heads; patch 4/4/8, tokens 49/64/64; "
              f"block graph of {g.num_nodes} nodes (input, stem, {depth} x attention + MLP, output)")

    h = torch.randn(4, 49, 128)
    conv = h.transpose(1, 2).unsqueeze(-1)              # (B, D, N, 1): features as channels, tokens as positions
    assert torch.allclose(sample_stats(h), sample_stats(conv), atol=1e-5)
    assert torch.allclose(channel_means(h), channel_means(conv), atol=1e-6)
    print("OK  statistics and feature means of (B, N, D) tokens = those of the (B, D, N, 1) conv layout")

    torch.manual_seed(0)
    m = zoo.build_model("vit_b", 5, in_ch=3, img=32)
    g = build_block_graph(m, "vit_b", CPU, 3, 32, 5)
    film = PortFiLM(g, port="evidence", evidence=True, readout=True)
    z = torch.randn(3, g.num_nodes, film.code_dim)
    film.update_embeddings(z, None)
    for alpha in (0.0, 0.7):
        film.alpha.data.fill_(alpha)
        for j, (nm, blk) in enumerate(g.blocks):
            h = torch.randn(3, 64, g.widths[j])
            out = film._make_hook(j)(blk, None, h)
            gam, bet = film._gamma_beta(j, z[:, film.node_idx[j]])
            assert gam.shape == bet.shape == (3, g.widths[j])
            assert torch.allclose(out, h + alpha * (gam[:, None] * h + bet[:, None]), atol=1e-5), (nm, alpha)
    print("OK  PortFiLM on all 9 vit_b blocks: identity at alpha 0, h + alpha (g h + b) with (g, b) per feature, shared by "
          "the tokens")


LINE = ["--graph", "v2", "--evidence", "--readout", "--film-port", "evidence", "--proxy", "--method", "twostage",
        "--cluster-by", "update", "--select-after-sync", "--proxy-fusion", "--t-ic", "1", "--t-init", "1", "--t-update", "2",
        "--t-bc", "2"]
BL = ["--select-by", "loss", "--no-augment", "--num-workers", "0", "--lr-backbone", "1e-3", "--weight-decay", "1e-2"]
ARMS = {
    "unifiedfl": ("train_nmi", LINE),
    "nocond": ("train_nmi", LINE + ["--no-cond"]),
    "staticcode": ("train_nmi", LINE + ["--static-code"]),
    "notopo": ("train_nmi", LINE + ["--graph-topo", "none"]),
    "local": ("train_nmi", ["--method", "local"]),
    "fedproto": ("train_baselines", ["--method", "fedproto"] + BL),
    "fedtgp": ("train_baselines", ["--method", "fedtgp"] + BL),
    "fedgh": ("train_baselines", ["--method", "fedgh"] + BL),
    "fedmrl": ("train_baselines", ["--method", "fedmrl", "--mrl-global", "cnn_a", "--mrl-d1", "128", "--mrl-d2", "512"] + BL),
    "late": ("train_nmi", LINE + ["--late", "1,3,5,8", "--late-rounds", "2", "--late-eval", "1,2"]),
}


def cpu_runs(tmp: str, img: int, ch: int, rounds: int, arms) -> None:
    rng = np.random.default_rng(0)
    os.makedirs(tmp, exist_ok=True)
    y = rng.integers(0, 3, 360)
    shape = (360, img, img) if ch == 1 else (360, img, img, 3)
    x = (rng.random(shape) * 80 + y.reshape((-1,) + (1,) * (len(shape) - 1)) * 60).astype(np.uint8)
    np.savez(f"{tmp}/data.npz", train_images=x[:240], train_labels=y[:240, None], val_images=x[240:300],
             val_labels=y[240:300, None], test_images=x[280:], test_labels=y[280:, None])
    save = {"n_clients": 10, "n_folds": 1}
    for split, base in (("train", np.arange(240)), ("val", np.arange(60)), ("test", np.arange(80))):
        for k, part in enumerate(np.array_split(base, 10)):
            save[f"f0_noniid_{split}_c{k}"] = part
    np.savez(f"{tmp}/split_m10.npz", **save)
    fams = zoo.ZOOS["zoo3"].split(",")
    vit = [k for k, f in enumerate(fams) if f in zoo.VIT_SPEC]
    failed = []
    for arm in arms:
        module, extra = ARMS[arm]
        out = f"{tmp}/run_{arm}"
        run = [f"{REPO}/tests/memsnap.py"] if os.environ.get("MEMSNAP") else ["-m"]   # MEMSNAP=1: snapshots in memory
        cmd = [sys.executable] + run + [f"unifiedfl.{module}", "--npz", f"{tmp}/data.npz", "--splits", f"{tmp}/split_m10.npz",
               "--zoo", "zoo3", "--out-dir", out, "--rounds", str(rounds), "--batch-size", "8", "--device", "cpu"] + extra
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        sec = time.time() - t0
        for sub in ("fed_best", "fed_final"):           # the snapshots (up to ~0.4 GB a run at 64 px); results/ stays
            shutil.rmtree(f"{out}/{sub}", ignore_errors=True)
        if r.returncode:
            print(f"FAIL {img}px/{ch}ch {arm} ({sec:.0f}s)\n" + (r.stdout + r.stderr)[-3000:], flush=True)
            failed.append(arm)
            continue
        s = json.load(open(f"{out}/results/summary.json"))
        ids = sorted(int(k) for k in s["clients"])
        expect = [k for k in range(10) if not (arm == "late" and k in (1, 3, 5, 8))]
        assert ids == expect, (arm, ids)
        f1 = [s["clients"][str(k)]["global_test"]["macro_f1"] for k in ids]
        assert all(np.isfinite(f1)), (arm, f1)
        note = ""
        if module == "train_nmi" and arm != "local":
            iv = json.load(open(f"{out}/results/interventions.json"))
            a = {int(k): v["alpha_abs_mean"] for k, v in iv.items()}
            if arm == "nocond":
                assert max(a.values()) == 0.0, a
            else:
                assert min(a[k] for k in vit if k in a) > 0, a
            note = " |alpha| ViT clients " + " ".join(f"{a[k]:.1e}" for k in vit if k in a)
        if arm == "late":
            late = json.load(open(f"{out}/results/late.json"))
            assert sorted(late) == ["fresh", "shared", "shared_gnn"], sorted(late)
            assert all(sorted(int(k) for k in v) == [1, 3, 5, 8] for v in late.values())
            note += f"; late.json: vit_b (client 8) shared F1 {late['shared']['8']['global_test']['macro_f1']:.3f}"
        print(f"OK  {img}px/{ch}ch {arm:10s} {rounds} rounds, {sec:5.0f}s, {len(ids)} clients, mean global-test macro-F1 "
              f"{np.mean(f1):.3f}{note}", flush=True)
    if failed:
        sys.exit(f"FAILED: {failed}")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        unit()
    else:
        img, ch, rounds = (int(a) for a in sys.argv[2:5])
        cpu_runs(sys.argv[1], img, ch, rounds, sys.argv[5].split(",") if len(sys.argv) > 5 else list(ARMS))
