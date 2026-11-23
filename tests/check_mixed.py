"""CPU check of unifiedfl/train_mixed.py (arm v2pgmix) on tiny synthetic data (9 Nov 2026). Run on a cluster node (CPU):
    python tests/check_mixed.py <scratch root> <directory holding seg_rows_folds.py>
Builds under <root>/data a 3-domain classification set (one client per domain, 100 training images each, 32 px) and two segmentation
sets of 2 clients (100 training images each, 64 px, one lesion class), runs the single-task references (train_nmi v2pg and train_dense
v2p, 2 rounds; the first two again after importing train_mixed, which must log the same numbers), then train_mixed for 4 rounds
with a short schedule (t_ic 1, t_update 2, t_bc 2, t_init 0: in-group syncs every round, all-client syncs at rounds 2 and 4).
Asserts:
  1 after the all-client syncs every client of both tasks holds the same GNN, after an in-group sync every client of a group;
    fed_final: one GNN on all 7 clients
  2 the update grouping of rounds 2 and 4 covers every position once
  3 after every round one proxy on the classification clients and one DenseBridge per segmentation dataset (and the two differ)
  4 every client's model, port, read-outs, gates, probe and proxy have the shapes of the single-task driver's client; UnionGNN pads
    and cuts as meant (unit test on random input)
  5 the run directory and both seg_<tag> directories hold the files and JSON keys of the single-task drivers
  6 export_runs_csv.py (as it is, and with v2pgmix in ARMS) and seg_rows_folds.py (with the v2pgmix edits) emit rows of the arm
Prints wall time and peak memory (max RSS) of every run."""
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT, TOOLS = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))                             # interpreter wrappers may set PYTHONPATH to their site-packages only
DATA, RUNS = ROOT / "data", ROOT / "runs"
for sub in ("multidomain", "seg", "splits"):
    (DATA / sub).mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
ENV = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]),
       "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4"), "CUDA_VISIBLE_DEVICES": ""}   # CPU only, also where a GPU is attached
COST = {}


# ---------- data
def fake_cls(path, K, n, value):
    def part(m):
        y = rng.integers(0, K, m)
        x = rng.random((m, 32, 32, 3)) * 60 + value + y.reshape(-1, 1, 1, 1) * (100 / K)
        return x.clip(0, 255).astype(np.uint8), y.reshape(-1, 1)
    tr, va, te = part(n), part(n // 4), part(n // 3)
    np.savez(path, train_images=tr[0], train_labels=tr[1], val_images=va[0], val_labels=va[1], test_images=te[0], test_labels=te[1])


def fake_seg(name, tint, n_clients=2, n_tr=100, n_va=20, n_te=30, size=64):
    yy, xx = np.mgrid[:size, :size]

    def make(m):
        imgs, masks = rng.random((m, size, size, 3)) * 70, np.zeros((m, size, size), np.uint8)
        for i in range(m):
            cy, cx = rng.integers(size // 4, 3 * size // 4, 2)
            r = rng.integers(size // 8, size // 4)
            disk = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
            masks[i][disk] = 1
            imgs[i][disk] += np.asarray(tint)
        return imgs.clip(0, 255).astype(np.uint8), masks
    tr, va, te = make(n_clients * n_tr), make(n_clients * n_va), make(n_clients * n_te)
    z = lambda m: np.zeros(m, np.int64)
    np.savez(DATA / "seg" / f"{name}.npz", train_images=tr[0], train_masks=tr[1], train_labels=z(len(tr[0])), val_images=va[0], val_masks=va[1],
             val_labels=z(len(va[0])), test_images=te[0], test_masks=te[1], test_labels=z(len(te[0])), num_classes=np.array(1))
    save = {"n_clients": n_clients, "n_folds": 1}
    for k in range(n_clients):
        save[f"f0_noniid_train_c{k}"] = np.arange(k * n_tr, (k + 1) * n_tr)
        save[f"f0_noniid_val_c{k}"] = n_clients * n_tr + np.arange(k * n_va, (k + 1) * n_va)
        save[f"f0_noniid_test_c{k}"] = np.arange(k * n_te, (k + 1) * n_te)
        save[f"f0_held_c{k}"] = np.array([0, 1])
    np.savez(DATA / "splits" / f"{name}_m{n_clients}.npz", **save)
    return str(DATA / "seg" / f"{name}.npz"), str(DATA / "splits" / f"{name}_m{n_clients}.npz")


from unifiedfl.data.multidomain import build  # noqa: E402

tmp = ROOT / "raw"
tmp.mkdir(exist_ok=True)
for nm, K, v in (("a", 4, 0), ("b", 3, 60), ("c", 5, 120)):
    fake_cls(tmp / f"{nm}.npz", K, 120, v)
CLS_NPZ, CLS_SPLITS = str(DATA / "multidomain" / "mdom_tiny.npz"), str(DATA / "multidomain" / "mdom_tiny_splits.npz")
meta = build([("a", str(tmp / "a.npz"), 4), ("b", str(tmp / "b.npz"), 3), ("c", str(tmp / "c.npz"), 5)], CLS_NPZ, CLS_SPLITS, per_domain=1, cap=0)
assert meta["n_classes"] == 12, meta
ISIC = fake_seg("isic_tiny", (120, 40, 20))
PLANT = fake_seg("plantseg_tiny", (20, 120, 30))

# ---------- runs
V2PG = ["--graph", "v2", "--evidence", "--readout", "--film-port", "evidence", "--proxy", "--method", "twostage", "--cluster-by", "update",
        "--select-after-sync", "--proxy-fusion"]
sched = lambda r: ["--rounds", str(r), "--t-ic", "1", "--t-update", "2", "--t-bc", "2", "--t-init", "0", "--device", "cpu"]
CLS_ZOO, ISIC_ZOO, PLANT_ZOO = "cnn_a,mlp_a,vit_a", "fcn_a,unet3_16", "dil_a,unet4_16"
CLS = ["--npz", CLS_NPZ, "--splits", CLS_SPLITS, "--zoo", CLS_ZOO, "--split-kind", "noniid", "--fold", "0"] + V2PG
seg = lambda d, zoo: ["--npz", d[0], "--splits", d[1], "--zoo", zoo, "--fold", "0", "--method", "twostage", "--cluster-by", "update", "--proxy"]
IMPORT_FIRST = ("import runpy, sys; import unifiedfl.train_mixed; sys.argv = ['{m}'] + sys.argv[1:]; "
                "runpy.run_module('{m}', run_name='__main__', alter_sys=True)")


def run(name, module, args, out, import_first=False):
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    head = [sys.executable, "-c", IMPORT_FIRST.format(m=module)] if import_first else [sys.executable, "-m", module]
    t0 = time.time()
    with open(out / "run.log", "w") as log:                # as the workers: stdout and stderr into run.log
        p = subprocess.Popen(head + args + ["--out-dir", str(out)], stdout=log, stderr=subprocess.STDOUT, cwd=REPO, env=ENV)
        _, status, ru = os.wait4(p.pid, 0)
    p.returncode = rc = os.waitstatus_to_exitcode(status)
    COST[name] = (round(time.time() - t0, 1), round(ru.ru_maxrss / 1024, 1))
    lines = (out / "run.log").read_text().rstrip().splitlines()
    print(f"{name}: exit {rc}, {COST[name][0]} s, max RSS {COST[name][1]} MB, last line: {lines[-1][:120] if lines else ''}", flush=True)
    assert rc == 0, "\n".join(lines[-30:])
    assert lines[-1].startswith("DONE "), lines[-1]


REF_CLS, REF_ISIC, REF_PLANT = RUNS / "vit" / "mdom_v2pg_f0", RUNS / "seg" / "isic_fgpat2_v2p_f0", RUNS / "segbin" / "plantseg_pat20_v2p_f0"
MIX = RUNS / "mixed" / "mdom_v2pgmix_f0"
run("train_nmi v2pg (reference)", "unifiedfl.train_nmi", CLS + sched(2), REF_CLS)
run("train_dense v2p isic (reference)", "unifiedfl.dense.train_dense", seg(ISIC, ISIC_ZOO) + sched(2), REF_ISIC)
run("train_dense v2p plantseg (reference)", "unifiedfl.dense.train_dense", seg(PLANT, PLANT_ZOO) + sched(2), REF_PLANT)
run("train_nmi v2pg after importing train_mixed", "unifiedfl.train_nmi", CLS + sched(2), RUNS / "importcheck" / "mdom_v2pg_f0", import_first=True)
run("train_dense v2p isic after importing train_mixed", "unifiedfl.dense.train_dense", seg(ISIC, ISIC_ZOO) + sched(2), RUNS / "importcheck" / "isic_v2p_f0",
    import_first=True)
MIXED_ARGS = CLS + ["--seg-tag", "isic", "--seg-npz", ISIC[0], "--seg-splits", ISIC[1], "--seg-zoo", ISIC_ZOO,
                    "--seg-tag", "plantseg", "--seg-npz", PLANT[0], "--seg-splits", PLANT[1], "--seg-zoo", PLANT_ZOO] + sched(4)
run("train_mixed v2pgmix", "unifiedfl.train_mixed", MIXED_ARGS, MIX)
SEG_DIRS = {"isic": MIX / "seg_isic", "plantseg": MIX / "seg_plantseg"}
jl = lambda p: json.loads(Path(p).read_text())
ok = []


# ---------- 0 importing train_mixed changes nothing in the single-task drivers
def strip(x, drop=("seconds", "peak_gb", "train_seconds")):
    if isinstance(x, dict):
        return {k: strip(v, drop) for k, v in x.items() if k not in drop}
    if isinstance(x, list):
        return [strip(v, drop) for v in x]
    return x


for ref, imp in ((REF_CLS, RUNS / "importcheck" / "mdom_v2pg_f0"), (REF_ISIC, RUNS / "importcheck" / "isic_v2p_f0")):
    for f in ("training_log.json", "results/summary.json"):
        assert strip(jl(ref / f)) == strip(jl(imp / f)), f"{imp / f} differs from {ref / f}"
ok.append("0 train_nmi and train_dense log identical numbers with train_mixed imported first")

# ---------- 1-3 from mixed.json and fed_final
mx = jl(MIX / "mixed.json")
pos = mx["positions"]
M = len(pos)
assert M == 7 and [p["part"] for p in pos] == ["cls"] * 3 + ["isic"] * 2 + ["plantseg"] * 2, pos
assert mx["k_union"] == 14 and mx["offsets"] == {"cls": [0, 12], "isic": [12, 1], "plantseg": [13, 1]}, (mx["k_union"], mx["offsets"])
rounds = mx["rounds"]
assert [r.get("sync") for r in rounds] == ["intra", "intra+inter", "intra", "intra+inter"], [r.get("sync") for r in rounds]
groups_of = {"cls": [0, 1, 2], "isic": [3, 4], "plantseg": [5, 6]}
for r in rounds:
    sha = r["phi_sha1"]
    if r["sync"] == "intra+inter":
        assert len(set(sha)) == 1, (r["round"], sha)
    else:
        for g in r["clusters"]:
            assert len({sha[i] for i in g}) == 1, (r["round"], g, sha)
        if len(r["clusters"]) > 1:                         # not vacuous: different groups hold different GNNs
            assert len({sha[g[0]] for g in r["clusters"]}) == len(r["clusters"]), (r["round"], sha)
    psha = r["proxy_sha1"]
    for name, g in groups_of.items():
        assert len({psha[i] for i in g}) == 1, (r["round"], name, psha)
    assert len({psha[g[0]] for g in groups_of.values()}) == 3, ("the three proxies must be separate", r["round"], psha)
snaps = {}
for p in pos:
    d = MIX if p["part"] == "cls" else MIX / p["dir"]
    snaps[p["pos"]] = torch.load(d / "fed_final" / f"client_{p['local_id']}" / "snapshot.pt", map_location="cpu", weights_only=True)
from unifiedfl.train_nmi import flat  # noqa: E402

vecs = [flat(snaps[i]["gnn"]) for i in range(M)]
assert all(torch.equal(vecs[0], v) for v in vecs[1:]), "fed_final: the GNN differs across clients"
keys = [list(snaps[i]["gnn"].keys()) for i in range(M)]
assert all(k == keys[0] for k in keys) and not any(k.startswith("gnn.") for k in keys[0]), "GNN state_dict keys: the shared ModelGraphGNN's"
r3 = rounds[2]
ok.append(f"1 GNN identical across all 7 clients after rounds 2 and 4 (all-client syncs) and in fed_final; identical within each group "
          f"after rounds 1 and 3 (groups at round 3: {r3['clusters']}, {len({r3['phi_sha1'][g[0]] for g in r3['clusters']})} distinct GNNs)")
ups = [r for r in rounds if "update_clusters" in r]
assert [r["round"] for r in ups] == [2, 4]
for r in ups:
    assert sorted(i for g in r["update_clusters"] for i in g) == list(range(M)), r["update_clusters"]
    assert np.array(r["update_cos"]).shape == (M, M)
ok.append("2 update_clusters of rounds 2 and 4 cover positions 0..6 once: " + "; ".join(f"r{r['round']} {r['update_clusters']} "
                                                                                       f"ari_vs_task={r['ari_vs_task']:.2f} ari_vs_dataset={r['ari_vs_dataset']:.2f}" for r in ups))
for name, g in groups_of.items():
    b = [snaps[i]["bridge"] for i in g]
    assert all(all(torch.equal(b[0][k].float(), x[k].float()) for k in b[0]) for x in b[1:]), f"fed_final: {name} proxies differ"
ok.append("3 one proxy on the 3 classification clients, one DenseBridge within isic and one within plantseg, after every round and in fed_final; the three differ")


# ---------- 4 shapes against the single-task drivers, and UnionGNN's pad and cut
def shapes(sd):
    return {k: tuple(v.shape) for k, v in sd.items()}


def probe_shapes(st):
    return {k: tuple(v.shape) for k, v in st.items() if v is not None}


refs = {"cls": REF_CLS, "isic": REF_ISIC, "plantseg": REF_PLANT}
for p in pos:
    ref = torch.load(refs[p["part"]] / "fed_final" / f"client_{p['local_id']}" / "snapshot.pt", map_location="cpu", weights_only=True)
    mine = snaps[p["pos"]]
    for key in ("model", "film", "bridge"):
        assert shapes(ref[key]) == shapes(mine[key]), (p, key)
    for key in ("probe", "bridge_probe"):
        assert probe_shapes(ref[key]) == probe_shapes(mine[key]), (p, key)
    K_c = 12 if p["part"] == "cls" else 1
    assert mine["film"]["evidence.0.weight"].shape[0] == K_c
    ports = [kk for kk in ref["film"] if kk.startswith("port")]          # fixed buffers from seed * 1000 + local id: equal values
    assert ports and all(torch.equal(ref["film"][kk], mine["film"][kk]) for kk in ports), (p, "port values")
g0 = snaps[0]["gnn"]
assert g0["inp.0.weight"].shape[1] == 11 + 1 + 1 + 6 + 14 + 1 and g0["code.weight"].shape[0] == 2 * (16 + 14) and g0["readout.weight"].shape[0] == 14
from unifiedfl.models.dynamic_graph import _Batch  # noqa: E402
from unifiedfl.models.model_graph import ModelGraphGNN  # noqa: E402
from unifiedfl.train_mixed import N_FRONT, UnionGNN  # noqa: E402

torch.manual_seed(0)
Ku, rank = 9, 3
for off, k in ((0, 6), (6, 1), (8, 1)):
    inner = ModelGraphGNN(in_channels=N_FRONT + Ku + 1, hidden=16, layers=2, code_dim=2 * (rank + Ku), n_classes=Ku)
    u = UnionGNN(inner, off, k, Ku, rank)
    B, N = 2, 5
    pairs = [(i, j) for i in range(N) for j in range(N) if abs(i - j) <= 1]          # a chain with self-loops, B copies
    ei = torch.tensor([[b * N + i for b in range(B) for i, _ in pairs], [b * N + j for b in range(B) for _, j in pairs]])
    ea = torch.nn.functional.one_hot(torch.zeros(ei.shape[1], dtype=torch.long), 5).float()

    def batch(x):
        b = _Batch(x, ei, None)
        b.edge_attr, b.num_graphs, b.nodes_per_graph = ea, B, N
        return b
    data = batch(torch.randn(B * N, N_FRONT + k + 1))
    seen = {}
    h = inner.register_forward_pre_hook(lambda mod, inp: seen.update(x=inp[0].x.clone()))
    node, graph = u(data)
    h.remove()
    xu, x = seen["x"], data.x
    assert torch.equal(xu[:, :N_FRONT], x[:, :N_FRONT]) and torch.equal(xu[:, N_FRONT + off:N_FRONT + off + k], x[:, N_FRONT:N_FRONT + k])
    assert torch.equal(xu[:, N_FRONT + Ku], x[:, -1])
    rest = [c for c in range(N_FRONT, N_FRONT + Ku) if not off <= c - N_FRONT < off + k]
    assert xu.shape[1] == N_FRONT + Ku + 1 and not xu[:, rest].any(), "other classes' slots must be zero"
    full_node, full_graph = inner(batch(xu))
    d = rank + Ku
    idx = list(range(off, off + k)) + list(range(Ku, d)) + list(range(d + off, d + off + k)) + list(range(d + Ku, 2 * d))
    assert node.shape == (B * N, 2 * (rank + k)) and torch.equal(node, full_node[:, idx]), "code cut"
    assert graph.shape == (B, k) and torch.equal(graph, full_graph[:, off:off + k]), "read-out cut"
    assert list(u.state_dict().keys()) == list(inner.state_dict().keys()) and u.last_out is inner.last_out and u.protos is None
    u.load_state_dict({kk: v * 0 for kk, v in inner.state_dict().items()})
    assert all(not v.any() for v in inner.state_dict().values()), "load_state_dict reaches the shared GNN"
ok.append("4 model, port (PortFiLM / DensePortFiLM buffers and evidence read-outs), gates, probe and proxy shapes of all 7 clients equal "
          "the single-task drivers' clients; UnionGNN pads the K_c slots at the offset, zeros elsewhere, entropy last, and cuts code "
          "(gamma, beta: K_c class + rank entries) and read-out exactly; its state_dict is ModelGraphGNN's")


# ---------- 5 files and JSON keys
def files(d):
    return {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file() and not str(p.relative_to(d)).startswith("seg_")}


miss = files(REF_CLS) - {"results/interventions.json"} - files(MIX)
assert not miss, miss
assert (MIX / "mixed.json").exists() and not (MIX / "results" / "interventions.json").exists()
cfg_ref, cfg_mix = jl(REF_CLS / "config.json"), jl(MIX / "config.json")
assert set(cfg_mix) == set(cfg_ref) | {"mixed"} and cfg_mix["npz"] == CLS_NPZ and cfg_mix["splits"] == CLS_SPLITS
diff = {k: (cfg_ref[k], cfg_mix[k]) for k in cfg_ref if k not in ("out_dir", "rounds", "no_interventions") and cfg_ref[k] != cfg_mix[k]}
assert not diff and cfg_mix["no_interventions"] is True, diff
assert jl(REF_CLS / "info.json").keys() == jl(MIX / "info.json").keys()
lr, lm = jl(REF_CLS / "training_log.json"), jl(MIX / "training_log.json")
for t in (0, 1):
    assert lr[t].keys() == lm[t].keys(), (t, sorted(lr[t].keys() ^ lm[t].keys()))
    assert lr[t]["clients"]["0"].keys() == lm[t]["clients"]["0"].keys()
sr, sm = jl(REF_CLS / "results/summary.json"), jl(MIX / "results/summary.json")
assert sr.keys() == sm.keys() and sr["clients"]["0"].keys() == sm["clients"]["0"].keys() and len(sm["clients"]) == 3
assert jl(MIX / "results/proxy_eval.json").keys() == jl(REF_CLS / "results/proxy_eval.json").keys()
for tag, ref in (("isic", REF_ISIC), ("plantseg", REF_PLANT)):
    d = SEG_DIRS[tag]
    assert files(ref) == files(d), (tag, files(ref) ^ files(d))
    cr, cm = jl(ref / "config.json"), jl(d / "config.json")
    assert set(cm) == set(cr) | {"mixed"}, (tag, set(cm) ^ set(cr))
    same = {k: (cr[k], cm[k]) for k in cr if k not in ("out_dir", "rounds") and cr[k] != cm[k]}
    assert not same, (tag, same)
    assert jl(ref / "info.json").keys() == jl(d / "info.json").keys()
    lr, lm = jl(ref / "training_log.json"), jl(d / "training_log.json")
    for t in (0, 1):
        assert lr[t].keys() == lm[t].keys(), (tag, t, sorted(lr[t].keys() ^ lm[t].keys()))
        assert lr[t]["clients"]["0"].keys() == lm[t]["clients"]["0"].keys()
    sr, sm = jl(ref / "results/summary.json"), jl(d / "results/summary.json")
    assert sr.keys() == sm.keys() and sr["clients"]["0"].keys() == sm["clients"]["0"].keys()
    last = (d / "run.log").read_text().rstrip().splitlines()[-1]
    assert last.startswith(f"DONE {d} mean own miou"), last
ok.append("5 classification dir: every file train_nmi writes for v2pg except interventions.json (not run), plus mixed.json; seg_isic and "
          "seg_plantseg: the same files as train_dense's run dirs (run.log included); config/info/training_log/summary keys equal "
          "(config + 'mixed'); the seg configs hold train_dense's values")

# ---------- 6 readers, copied with the edits for v2pgmix
tools = ROOT / "tools"
tools.mkdir(exist_ok=True)
EDITS = {
    "export_runs_csv.py": [('ARMS = ("v2pg_nocond",', 'ARMS = ("v2pgmix", "v2pg_nocond",')],
    "seg_rows_folds.py": [
        ('ARMS = ("v2p", "v2p_nofed", "fedmrl", "fedproto", "local")',
         'ARMS = ("v2p", "v2p_nofed", "fedmrl", "fedproto", "local", "v2pgmix")\n'
         'MIXED = {"isic_fgpat2": "isic", "plantseg_pat20": "plantseg"}   # v2pgmix: the part seg_<tag> of mixed/mdom_v2pgmix_f<k> (unifiedfl/train_mixed.py)'),
        ('    v = {a: {k: x for k in range(3) if (x := fold_values(study, f"{split}_{a}_f{k}")) is not None} for a in ARMS + ("pooled",)}',
         '    run = lambda a, k: ("mixed", f"mdom_v2pgmix_f{k}/seg_{MIXED[split]}") if a == "v2pgmix" and split in MIXED else (study, f"{split}_{a}_f{k}")\n'
         '    v = {a: {k: x for k in range(3) if (x := fold_values(*run(a, k))) is not None} for a in ARMS + ("pooled",)}'),
        ('        tested = [i for i, r in enumerate(rows) if not np.isnan(r[5])]',
         '        tested = [i for i, r in enumerate(rows) if not np.isnan(r[5]) and r[0] != "v2pgmix"]   # Holm stays over the four single-task arms'),
    ]}
for fn, src in (("export_runs_csv.py", REPO / "experiments" / "export_runs_csv.py"), ("seg_rows_folds.py", TOOLS / "seg_rows_folds.py")):
    text = src.read_text()
    (tools / fn).write_text(text)
    for old, new in EDITS[fn]:
        assert text.count(old) == 1, (fn, old)
        text = text.replace(old, new)
    (tools / fn.replace(".py", "_v2pgmix.py")).write_text(text)


def py(*args):
    r = subprocess.run([sys.executable] + [str(a) for a in args], capture_output=True, text=True, cwd=ROOT, env=ENV)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


out = {}
for variant in ("export_runs_csv.py", "export_runs_csv_v2pgmix.py"):
    py(tools / variant, ROOT, ROOT / f"{variant}.csv", "mixed", "vit")
    out[variant] = list(csv.DictReader(open(ROOT / f"{variant}.csv")))
rows = [r for r in out["export_runs_csv_v2pgmix.py"] if r["arm"] == "v2pgmix"]
assert out["export_runs_csv.py"] == out["export_runs_csv_v2pgmix.py"], "the ARMS entry must not change any row"
assert len(rows) == 3 * 2 * 2 and {r["setting"] for r in rows} == {"mdom"} and {r["study"] for r in rows} == {"mixed"}, rows[:2]
assert all(r["proxy_f1"] != "" for r in rows if r["snapshot"] == "final" and r["test_set"] == "global_test")
assert all(r["seen_f1"] != "" and r["own_domain_f1"] != "" for r in rows)
assert len([r for r in out["export_runs_csv.py"] if r["arm"] == "v2pg"]) == 12
orig = py(tools / "seg_rows_folds.py", RUNS).splitlines()
edit = py(tools / "seg_rows_folds_v2pgmix.py", RUNS).splitlines()
mixrows = [line for line in edit if line.split(",")[2] == "v2pgmix"]
assert [line for line in edit if line.split(",")[2] != "v2pgmix"] == orig, "the edits must leave every existing row as it is"
assert len(mixrows) == 2 * 8 and {line.split(",")[1] for line in mixrows} == {"isic_fgpat2", "plantseg_pat20"}, mixrows
(ROOT / "seg_rows_folds_v2pgmix.csv").write_text("\n".join(edit) + "\n")
ok.append(f"6 export_runs_csv: {len(rows)} v2pgmix rows (setting mdom; seen/own-domain/proxy F1 filled), identical with and without the ARMS "
          f"entry; seg_rows_folds (edited): {len(mixrows)} v2pgmix rows (isic_fgpat2, plantseg_pat20 x 8 cells), every other row unchanged")

print("\n".join(ok))
print("cost (wall s, max RSS MB):", json.dumps(COST))
print("all checks passed")
