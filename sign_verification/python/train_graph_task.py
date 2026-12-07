"""Graph-classification runner for new datasets (MalNet-Tiny, PowerGraph).

Trains MLP, GCN, MLP-Fair (K=1..4), MLP-KD and the full SIGN(p,s,t) sweep with
the same head and exports as ENZYMES. All 13 pooled operator branches are
computed once per graph, so each SIGN config is a slice of a cached bank.

Usage:
    python train_graph_task.py --dataset malnet --root /path/to/data --out_dir /path/to/out
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from copy import deepcopy
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import h5py
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch_geometric.data import Data
from torch_geometric.datasets import MalNetTiny
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import LocalDegreeProfile
from torch_geometric.utils import coalesce, remove_self_loops, to_undirected

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from export import export_model  # noqa: E402
from models import GCNNoOutAct, MLP  # noqa: E402
from precompute_sign import (  # noqa: E402
    _gcn_norm,
    _make_undirected_adj,
    _row_norm,
    _triangle_operator,
)
import train_fair_sign as tfs  # noqa: E402

SEED = 8
MAX_HOPS = 4
PPR_ALPHA = 0.05
LAM, TEMP = 0.5, 4.0  # baseline KD settings; tuned per dataset in Track 2
NUM_EXPORT_SAMPLES = 200
TOP_SIGN = 5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CONFIGS = {
    "malnet": {
        "mlp": {"hidden": 256, "layers": 4},
        "gcn": {"hidden": 128, "conv": 4, "lin": 1},
        "train": {"lr": 0.003, "weight_decay": 0.0, "max_epochs": 20000,
                  "patience": 10, "eval_freq": 100},
        "gcn_train": {"lr": 0.003, "weight_decay": 0.0, "batch_size": 64,
                      "max_epochs": 500, "patience": 10, "eval_freq": 10},
        "rank_by": "val_acc",
    },
}
_POWERGRAPH = {
    "mlp": {"hidden": 256, "layers": 4},
    "gcn": {"hidden": 128, "conv": 4, "lin": 1},
    "train": {"lr": 0.003, "weight_decay": 0.0, "max_epochs": 20000,
              "patience": 10, "eval_freq": 100},
    "gcn_train": {"lr": 0.003, "weight_decay": 0.0, "batch_size": 256,
                  "max_epochs": 300, "patience": 10, "eval_freq": 5},
    "rank_by": "val_macro_f1",  # binary label is heavily imbalanced
}
CONFIGS.update({"ieee24": _POWERGRAPH, "ieee118": _POWERGRAPH})


# ── data ────────────────────────────────────────────────────────────────────

def _clean_graph(data):
    edge_index, _ = remove_self_loops(data.edge_index)
    edge_index = to_undirected(coalesce(edge_index, num_nodes=data.num_nodes),
                               num_nodes=data.num_nodes)
    data.edge_index = edge_index
    return data


def load_malnet(root: str):
    """Official MalNet-Tiny split; node features are log1p local degree profiles."""
    ldp = LocalDegreeProfile()
    splits = {}
    for name in ("train", "val", "test"):
        graphs = []
        for data in MalNetTiny(root, split=name):
            data = ldp(_clean_graph(data))
            data.x = torch.log1p(torch.nan_to_num(data.x.float()))
            graphs.append(data)
        splits[name] = graphs
    return splits


def load_powergraph(root: str, grid: str, val_frac=0.1, test_frac=0.1):
    """PowerGraph cascades, binary label. Tripped lines (all-zero edge features) are
    removed per graph, so the outage is carried by topology, not edge features."""
    raw = Path(root) / "dataset_cascades" / grid / grid / "raw"
    files = {n: h5py.File(raw / f"{n}.mat", "r") for n in ("blist", "Bf", "Ef", "of_bi")}
    key = {n: next(k for k in f if not k.startswith("#")) for n, f in files.items()}
    blist = files["blist"][key["blist"]][()].astype(np.int64) - 1
    entry = lambda n, i: files[n][files[n][key[n]][0, i]][()]

    graphs = []
    for i in range(files["Bf"][key["Bf"]].shape[1]):
        keep = np.abs(entry("Ef", i)).sum(axis=0) > 0
        edge_index = torch.from_numpy(blist[:, keep])
        data = Data(x=torch.from_numpy(entry("Bf", i).T).float(),
                    edge_index=to_undirected(edge_index, num_nodes=blist.max() + 1),
                    y=torch.tensor([int(np.ravel(entry("of_bi", i))[0])]))
        graphs.append(data)

    labels = np.array([int(d.y.item()) for d in graphs])
    rng = np.random.default_rng(SEED)
    splits = {"train": [], "val": [], "test": []}
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        n_val, n_test = int(val_frac * len(idx)), int(test_frac * len(idx))
        splits["val"].extend(idx[:n_val])
        splits["test"].extend(idx[n_val:n_val + n_test])
        splits["train"].extend(idx[n_val + n_test:])
    return {k: [graphs[i] for i in sorted(v)] for k, v in splits.items()}


LOADERS = {
    "malnet": load_malnet,
    "ieee24": lambda root: load_powergraph(root, "ieee24"),
    "ieee118": lambda root: load_powergraph(root, "ieee118"),
}


def standardize(splits):
    all_x = torch.cat([d.x for d in splits["train"]], dim=0)
    mean, std = all_x.mean(dim=0), all_x.std(dim=0).clamp(min=1e-6)
    for graphs in splits.values():
        for d in graphs:
            d.x = (d.x - mean) / std
    return mean, std


# ── SIGN branch bank ────────────────────────────────────────────────────────

def pooled_branches(x: np.ndarray, edge_index: np.ndarray, alpha: float = PPR_ALPHA,
                    max_hops: int = MAX_HOPS) -> np.ndarray:
    """Mean-pooled [x0, p1..pH, s1..sH, t1..tH], shape [3H+1, d].

    Matches compute_pooled_sign_vector branch by branch; PPR is applied through
    a sparse LU solve rather than a dense inverse.
    """
    n = x.shape[0]
    A = _make_undirected_adj(edge_index, n)
    I = sp.eye(n, dtype=np.float64, format="csc")
    out = [x.mean(axis=0)]

    simple = _gcn_norm(A + I).tocsr()
    h = x
    for _ in range(max_hops):
        h = simple @ h
        out.append(h.mean(axis=0))

    lu = spla.splu((I - (1.0 - alpha) * _row_norm(A + I)).tocsc())
    h = x
    for _ in range(max_hops):
        h = alpha * lu.solve(h)
        out.append(h.mean(axis=0))

    tri = _triangle_operator(A).tocsr()
    h = x
    for _ in range(max_hops):
        h = tri @ h
        out.append(h.mean(axis=0))

    return np.stack(out, axis=0)


def _bank_job(args):
    x, edge_index = args
    return pooled_branches(x, edge_index).astype(np.float32)


def build_bank(graphs, cache: Path, workers: int) -> np.ndarray:
    if cache.exists():
        return np.load(cache)
    jobs = ((d.x.numpy().astype(np.float64), d.edge_index.numpy().astype(np.int64))
            for d in graphs)
    with Pool(workers) as pool:
        bank = np.stack(list(pool.imap(_bank_job, jobs, chunksize=4)), axis=0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, bank)
    return bank


def branch_indices(p: int, s: int, t: int, max_hops: int = MAX_HOPS) -> list[int]:
    return ([0] + list(range(1, p + 1))
            + list(range(max_hops + 1, max_hops + s + 1))
            + list(range(2 * max_hops + 1, 2 * max_hops + t + 1)))


def sign_tensor(bank: np.ndarray, p: int, s: int, t: int) -> torch.Tensor:
    picked = bank[:, branch_indices(p, s, t)]
    return torch.from_numpy(picked.reshape(picked.shape[0], -1)).to(DEVICE)


# ── helpers ─────────────────────────────────────────────────────────────────

def set_seed(seed: int = SEED) -> None:
    tfs.set_seed(seed)


def metrics(logits: torch.Tensor, y: torch.Tensor) -> dict:
    pred = logits.argmax(dim=-1)
    return {"acc": (pred == y).float().mean().item(),
            "macro_f1": f1_score(y.cpu().numpy(), pred.cpu().numpy(), average="macro")}


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def fair_hidden(target: int, in_ch: int, layers: int, out_ch: int) -> int:
    """Hidden width h such that an MLP(in_ch, h, out_ch, layers) has about target params."""
    a, b, c = layers - 1, in_ch + layers + out_ch, out_ch - target
    return max(int((-b + math.sqrt(max(b ** 2 - 4 * a * c, 0))) / (2 * a)), 1)


def stratified_sample(graphs, n: int, seed: int = SEED) -> list[int]:
    labels = np.array([int(d.y.item()) for d in graphs])
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    picked = []
    for c in classes:
        idx = rng.permutation(np.flatnonzero(labels == c))
        picked.extend(idx[: n // len(classes)].tolist())
    return sorted(picked)


def write_data_export(path: Path, graphs, logits: torch.Tensor) -> None:
    rows = [["input", "output", "output_label", "target_label", "loss",
             "edge_index", "edge_weight"]]
    for d, out in zip(graphs, logits.cpu()):
        target = d.y.view(-1)
        rows.append([d.x.tolist(), [out.tolist()], int(out.argmax()), int(target.item()),
                     float(F.cross_entropy(out.unsqueeze(0), target).item()),
                     d.edge_index.tolist(), []])
    with path.open("w") as f:
        json.dump(rows, f)


def save_results(out_dir: Path, name: str, val: dict, test: dict, extra: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"model": name, "seed": SEED, "val_acc": val["acc"],
               "val_macro_f1": val["macro_f1"], "test_acc": test["acc"],
               "test_macro_f1": test["macro_f1"], **extra}
    with (out_dir / "results.json").open("w") as f:
        json.dump(payload, f, indent=2)
    print(f"  {name}: val_acc={val['acc']:.4f} val_f1={val['macro_f1']:.4f} "
          f"test_acc={test['acc']:.4f} params={extra.get('params')}", flush=True)


# ── training ────────────────────────────────────────────────────────────────

def train_vector_model(model, X, y, hp: dict, teacher_soft=None):
    """Full-batch training on pooled vectors, early-stopped on validation loss.

    With teacher_soft, the loss is lam*CE + (1-lam)*T^2*KL on the training graphs.
    """
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    best_loss, best_state, bad = float("inf"), deepcopy(model.state_dict()), 0
    for epoch in range(1, hp["max_epochs"] + 1):
        model.train()
        opt.zero_grad()
        out = model(X["train"])
        loss = F.cross_entropy(out, y["train"])
        if teacher_soft is not None:
            kd = F.kl_div(F.log_softmax(out / TEMP, dim=-1), teacher_soft,
                          reduction="batchmean") * TEMP ** 2
            loss = LAM * loss + (1 - LAM) * kd
        loss.backward()
        opt.step()
        if epoch % hp["eval_freq"] != 0:
            continue
        model.eval()
        with torch.no_grad():
            val_loss = F.cross_entropy(model(X["val"]), y["val"]).item()
        if val_loss < best_loss:
            best_loss, best_state, bad = val_loss, deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def gcn_logits(model, graphs, batch_size: int) -> torch.Tensor:
    model.eval()
    return torch.cat([
        model(b.x, b.edge_index, b.batch)
        for b in (b.to(DEVICE) for b in DataLoader(graphs, batch_size=batch_size))
    ], dim=0)


def train_gcn(splits, y, in_ch: int, out_ch: int, cfg: dict):
    hp = cfg["gcn_train"]
    set_seed()
    model = GCNNoOutAct(in_ch, cfg["gcn"]["hidden"], out_ch, cfg["gcn"]["conv"],
                        cfg["gcn"]["lin"], act="tanh").to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    loader = DataLoader(splits["train"], batch_size=hp["batch_size"], shuffle=True)
    best_loss, best_state, bad = float("inf"), deepcopy(model.state_dict()), 0
    for epoch in range(1, hp["max_epochs"] + 1):
        model.train()
        for batch in loader:
            batch = batch.to(DEVICE)
            opt.zero_grad()
            F.cross_entropy(model(batch.x, batch.edge_index, batch.batch), batch.y).backward()
            opt.step()
        if epoch % hp["eval_freq"] != 0:
            continue
        val_loss = F.cross_entropy(gcn_logits(model, splits["val"], hp["batch_size"]),
                                   y["val"]).item()
        print(f"  gcn epoch {epoch} val_loss={val_loss:.4f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_state, bad = val_loss, deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    model.load_state_dict(best_state)
    return model.eval()


def flatten_graph(x: torch.Tensor) -> torch.Tensor:
    """vec(X) in the column-major order MATLAB uses, for grids with a fixed bus order."""
    return x.T.reshape(-1)


def run_flat_mlp(splits, y, out_root, eval_idx_list, out_ch, cfg) -> dict:
    """Per-bus MLP baseline: no pooling and no graph, so it can tell buses apart."""
    mlp_cfg, hp = cfg["mlp"], cfg["train"]
    X = {k: torch.stack([flatten_graph(d.x) for d in v]).float().to(DEVICE)
         for k, v in splits.items()}
    in_ch = X["train"].shape[1]
    set_seed()
    head = tfs.FairSIGNMLP(in_ch, mlp_cfg["hidden"], out_ch, mlp_cfg["layers"]).to(DEVICE)
    head = train_vector_model(head, X, y, hp)
    with torch.no_grad():
        val, test = metrics(head(X["val"]), y["val"]), metrics(head(X["test"]), y["test"])
        sample_logits = head(X["val"][torch.tensor(eval_idx_list, device=DEVICE)])
    out_dir = out_root / "mlp_flat"
    save_results(out_dir, "mlp_flat", val, test, {"hidden": mlp_cfg["hidden"],
                 "layers": mlp_cfg["layers"], "params": count_params(head)})
    torch.save(head.state_dict(), out_dir / "model.pt")
    model_json = out_dir / "model_export.json"
    tfs.export_model_json(head, model_json, {}, in_ch, "fair")
    with model_json.open() as f:
        obj = json.load(f)
    obj["metadata"].update(model_family="mlp_flat", input_mode="flat_nodes")
    del obj["metadata"]["sign_config"]
    with model_json.open("w") as f:
        json.dump(obj, f)
    write_data_export(out_dir / "data_export.json", [splits["val"][i] for i in eval_idx_list],
                      sample_logits)
    return val


def as_pool_first_mlp(head: tfs.FairSIGNMLP, in_ch, hidden, out_ch, layers) -> MLP:
    """Wrap a trained vector head as the pool-first MLP that export.py understands."""
    mlp = MLP(in_ch, hidden, out_ch, layers)
    mlp.net.load_state_dict(head.net.state_dict())
    return mlp.cpu().eval()


def finish_mlp(name, head, out_root, X, y, eval_graphs, eval_idx, in_ch, hidden, out_ch, layers, extra):
    out_dir = out_root / name
    with torch.no_grad():
        val = metrics(head(X["val"]), y["val"])
        test = metrics(head(X["test"]), y["test"])
        sample_logits = head(X["val"][eval_idx])
    save_results(out_dir, name, val, test,
                 {"hidden": hidden, "layers": layers, "params": count_params(head), **extra})
    torch.save(head.state_dict(), out_dir / "model.pt")
    export_model(name, as_pool_first_mlp(head, in_ch, hidden, out_ch, layers), str(out_dir))
    write_data_export(out_dir / "data_export.json", eval_graphs, sample_logits)
    return val


def run_sign_sweep(banks, y, out_root, eval_graphs, eval_idx, in_ch, out_ch, cfg):
    mlp_cfg, hp = cfg["mlp"], cfg["train"]
    summary = {}
    states = {}
    for p, s, t in itertools.product(range(MAX_HOPS + 1), repeat=3):
        if p + s + t == 0:
            continue
        tag = f"p{p}_s{s}_t{t}"
        X = {k: sign_tensor(v, p, s, t) for k, v in banks.items()}
        set_seed()
        head = tfs.FairSIGNMLP(X["train"].shape[1], mlp_cfg["hidden"], out_ch,
                               mlp_cfg["layers"]).to(DEVICE)
        head = train_vector_model(head, X, y, hp)
        with torch.no_grad():
            val, test = metrics(head(X["val"]), y["val"]), metrics(head(X["test"]), y["test"])
        summary[tag] = {"val_acc": val["acc"], "val_macro_f1": val["macro_f1"],
                        "test_acc": test["acc"], "test_macro_f1": test["macro_f1"]}
        states[tag] = (deepcopy(head.state_dict()), (p, s, t))
        print(f"  sign {tag}: val_acc={val['acc']:.4f} test_acc={test['acc']:.4f}", flush=True)

    with (out_root / "sign_sweep.json").open("w") as f:
        json.dump(summary, f, indent=2)

    ranked = sorted(summary, key=lambda k: summary[k][cfg["rank_by"]], reverse=True)
    for tag in ranked[:TOP_SIGN]:
        state, (p, s, t) = states[tag]
        X_val = sign_tensor(banks["val"], p, s, t)
        head = tfs.FairSIGNMLP(X_val.shape[1], mlp_cfg["hidden"], out_ch, mlp_cfg["layers"])
        head.load_state_dict(state)
        head = head.to(DEVICE).eval()
        out_dir = out_root / f"sign_{tag}"
        out_dir.mkdir(parents=True, exist_ok=True)
        sign_config = {
            "p": p, "s": s, "t": t, "ppr_alpha": PPR_ALPHA, "triangle_keep_self_loops": False,
            "operator_names": (["x0"] + [f"p{k}" for k in range(1, p + 1)]
                               + [f"s{k}" for k in range(1, s + 1)]
                               + [f"t{k}" for k in range(1, t + 1)]),
        }
        torch.save(state, out_dir / "model.pt")
        tfs.export_model_json(head, out_dir / "model_export.json", sign_config, in_ch, "fair")
        with torch.no_grad():
            write_data_export(out_dir / "data_export.json", eval_graphs, head(X_val[eval_idx]))
        with (out_dir / "results.json").open("w") as f:
            json.dump({"model": f"sign_{tag}", "seed": SEED, "params": count_params(head),
                       **summary[tag]}, f, indent=2)
    return summary, ranked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(LOADERS), required=True)
    parser.add_argument("--root", required=True, help="Dataset download directory.")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--stage", choices=["gate", "all", "flat_mlp"], default="all",
                        help="gate: MLP, GCN and SIGN sweep only. flat_mlp: only the per-bus MLP.")
    args = parser.parse_args()

    cfg = CONFIGS[args.dataset]
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    splits = LOADERS[args.dataset](args.root)
    mean, std = standardize(splits)
    with (out_root / "norm_stats.json").open("w") as f:
        json.dump({"feat_mean": mean.tolist(), "feat_std": std.tolist()}, f, indent=2)
    in_ch = splits["train"][0].x.shape[1]
    y = {k: torch.tensor([int(d.y.item()) for d in v], device=DEVICE) for k, v in splits.items()}
    out_ch = int(max(v.max().item() for v in y.values())) + 1
    sizes = [d.num_nodes for d in splits["val"]]
    print(f"{args.dataset}: " + " ".join(f"{k}={len(v)}" for k, v in splits.items())
          + f" in={in_ch} out={out_ch} val_nodes(med/max)={int(np.median(sizes))}/{max(sizes)}",
          flush=True)

    if args.stage == "flat_mlp":
        run_flat_mlp(splits, y, out_root, stratified_sample(splits["val"], NUM_EXPORT_SAMPLES),
                     out_ch, cfg)
        return

    banks = {k: build_bank(v, out_root / "bank" / f"{k}.npy", args.workers)
             for k, v in splits.items()}
    print(f"bank ready ({time.time() - t0:.0f}s)", flush=True)

    eval_idx_list = stratified_sample(splits["val"], NUM_EXPORT_SAMPLES)
    eval_idx = torch.tensor(eval_idx_list, device=DEVICE)
    eval_graphs = [splits["val"][i] for i in eval_idx_list]
    with (out_root / "eval_indices.json").open("w") as f:
        json.dump(eval_idx_list, f)

    mlp_cfg, hp = cfg["mlp"], cfg["train"]
    X0 = {k: sign_tensor(v, 0, 0, 0) for k, v in banks.items()}

    print("=== MLP", flush=True)
    set_seed()
    head = tfs.FairSIGNMLP(in_ch, mlp_cfg["hidden"], out_ch, mlp_cfg["layers"]).to(DEVICE)
    head = train_vector_model(head, X0, y, hp)
    finish_mlp("mlp", head, out_root, X0, y, eval_graphs, eval_idx, in_ch,
               mlp_cfg["hidden"], out_ch, mlp_cfg["layers"], {})

    print("=== GCN", flush=True)
    gcn = train_gcn(splits, y, in_ch, out_ch, cfg)
    bs = cfg["gcn_train"]["batch_size"]
    val, test = (metrics(gcn_logits(gcn, splits[k], bs), y[k]) for k in ("val", "test"))
    gcn_dir = out_root / "gcn"
    save_results(gcn_dir, "gcn", val, test, {"params": count_params(gcn), **cfg["gcn"]})
    torch.save(gcn.state_dict(), gcn_dir / "model.pt")
    export_model("gcn", gcn, str(gcn_dir))
    write_data_export(gcn_dir / "data_export.json", eval_graphs, gcn_logits(gcn, eval_graphs, bs))

    print("=== SIGN sweep", flush=True)
    summary, ranked = run_sign_sweep(banks, y, out_root, eval_graphs, eval_idx, in_ch, out_ch, cfg)
    print(f"best SIGN: {ranked[0]} {summary[ranked[0]]}", flush=True)
    if args.stage == "gate":
        return

    print("=== MLP-Fair", flush=True)
    for k in range(1, 5):
        sign_params = count_params(tfs.FairSIGNMLP((k + 1) * in_ch, mlp_cfg["hidden"], out_ch,
                                                   mlp_cfg["layers"]))
        hidden = fair_hidden(sign_params, in_ch, mlp_cfg["layers"], out_ch)
        set_seed()
        head = tfs.FairSIGNMLP(in_ch, hidden, out_ch, mlp_cfg["layers"]).to(DEVICE)
        head = train_vector_model(head, X0, y, hp)
        finish_mlp(f"mlp_fair_k{k}", head, out_root, X0, y, eval_graphs, eval_idx, in_ch, hidden,
                   out_ch, mlp_cfg["layers"], {"sign_k": k, "sign_params": sign_params})

    print("=== MLP-KD", flush=True)
    teacher_soft = F.softmax(gcn_logits(gcn, splits["train"], bs) / TEMP, dim=-1)
    set_seed()
    head = tfs.FairSIGNMLP(in_ch, mlp_cfg["hidden"], out_ch, mlp_cfg["layers"]).to(DEVICE)
    head = train_vector_model(head, X0, y, hp, teacher_soft=teacher_soft)
    finish_mlp("mlp_kd", head, out_root, X0, y, eval_graphs, eval_idx, in_ch, mlp_cfg["hidden"],
               out_ch, mlp_cfg["layers"], {"lambda": LAM, "temperature": TEMP})
    print(f"done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
