"""SIGN / MLP / MLP-KD on ogbn-products, and per-node verification bundles.

Operators are never formed: branches and operator rows come from repeated sparse
products, and PPR is truncated to alpha*sum_{m<=PPR_TERMS}(1-alpha)^m T^m, which is
the operator both training and CORA use. The triangle operator is left out because
B*B does not fit in memory at this size.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.io import savemat

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import NodeMLP
from train_citeseer_pca import export_model

from precompute_sign import _gcn_norm, _make_undirected_adj, _row_norm
from train_node_task import count_params, metrics, set_seed, stratified_nodes

SEED = 8
PPR_ALPHA = 0.05
PPR_TERMS = 10
MAX_P, MAX_S = 3, 2
CONFIGS = [(p, s) for p in range(MAX_P + 1) for s in range(MAX_S + 1) if p + s > 0]
HIDDEN, LAYERS, DROPOUT = 512, 3, 0.5
HP = {"lr": 1e-3, "batch_size": 50000, "max_epochs": 200, "patience": 20}
LAM, TEMP = 0.5, 4.0
TOP_SIGN = 3
NUM_EVAL_NODES = 235  # 5 per class; the all-node radius is a dense product per node
NUM_WITNESSES = 16
CHUNK = 40

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_operators(edge_index: np.ndarray, n: int):
    A = _make_undirected_adj(edge_index, n)
    A_sl = (A + sp.eye(n, format="csr", dtype=np.float64)).tocsr()
    return _gcn_norm(A_sl).tocsr(), _row_norm(A_sl).tocsr()


def apply_ppr(T: sp.csr_matrix, v: np.ndarray) -> np.ndarray:
    term, total = v, PPR_ALPHA * v
    for m in range(1, PPR_TERMS + 1):
        term = T.dot(term)
        total = total + PPR_ALPHA * (1 - PPR_ALPHA) ** m * term
    return total


def branch_names(p: int, s: int) -> list[str]:
    return ["x0"] + [f"p{k}" for k in range(1, p + 1)] + [f"s{k}" for k in range(1, s + 1)]


def iter_branches(x, A_hat, T):
    """x0, p1.., s1.. with the same recursion on features or on transposed rows."""
    yield "x0", x
    cur = x
    for k in range(1, MAX_P + 1):
        cur = A_hat.dot(cur)
        yield f"p{k}", cur
    cur = x
    for k in range(1, MAX_S + 1):
        cur = apply_ppr(T, cur)
        yield f"s{k}", cur


def load_bank(x, A_hat, T, cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    names = branch_names(MAX_P, MAX_S)
    if not all((cache / f"{n}.npy").exists() for n in names):
        for name, value in iter_branches(x.astype(np.float64), A_hat, T):
            np.save(cache / f"{name}.npy", value.astype(np.float32))
    return {n: np.load(cache / f"{n}.npy", mmap_mode="r") for n in names}


def stacked(bank, names, idx) -> torch.Tensor:
    return torch.from_numpy(np.concatenate([np.asarray(bank[n][idx]) for n in names], axis=1))


def batch_loss(model, xb, yb, teacher=None):
    out = model(xb)
    loss = F.cross_entropy(out, yb)
    if teacher is not None:
        kd = F.kl_div(F.log_softmax(out / TEMP, -1), teacher, reduction="batchmean") * TEMP ** 2
        loss = LAM * loss + (1 - LAM) * kd
    return loss


@torch.no_grad()
def predict(model, x: torch.Tensor, batch: int = 200000) -> torch.Tensor:
    model.eval()
    return torch.cat([model(x[i:i + batch].to(DEVICE)).cpu() for i in range(0, len(x), batch)])


def fit(model, X, y, teacher_soft=None):
    """X and y hold train/val tensors; early-stopped on validation loss."""
    opt = torch.optim.Adam(model.parameters(), lr=HP["lr"])
    best, best_state, bad = float("inf"), deepcopy(model.state_dict()), 0
    xt, yt = X["train"].to(DEVICE), y["train"].to(DEVICE)
    soft = teacher_soft.to(DEVICE) if teacher_soft is not None else None
    for epoch in range(HP["max_epochs"]):
        model.train()
        perm = torch.randperm(len(xt), device=DEVICE)
        for i in range(0, len(xt), HP["batch_size"]):
            b = perm[i:i + HP["batch_size"]]
            opt.zero_grad()
            batch_loss(model, xt[b], yt[b], None if soft is None else soft[b]).backward()
            opt.step()
        val = F.cross_entropy(predict(model, X["val"]), y["val"]).item()
        if val < best:
            best, best_state, bad = val, deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= HP["patience"]:
                break
    model.load_state_dict(best_state)
    return model.eval()


def evaluate(model, X, y) -> dict:
    v, t = metrics(predict(model, X["val"]), y["val"]), metrics(predict(model, X["test"]), y["test"])
    return {"val_acc": v["acc"], "val_macro_f1": v["macro_f1"],
            "test_acc": t["acc"], "test_macro_f1": t["macro_f1"]}


def finish(name, model, out_root, res, d, family, sign=None):
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "results.json").open("w") as f:
        json.dump({"model": name, "seed": SEED, "params": count_params(model), **res}, f, indent=2)
    torch.save(model.state_dict(), out_dir / "model.pt")
    export_model(name, model.cpu(), str(out_dir))
    path = out_dir / "model_export.json"
    with path.open() as f:
        obj = json.load(f)
    obj["metadata"] = {"backend_format": "cora-json-v1", "model_family": family, "task_level": "node",
                       "uses_edge_features": False, "feature_dim": d}
    if sign is not None:
        obj["metadata"].update(input_mode="sign_node_vector", sign_config=sign)
    with path.open("w") as f:
        json.dump(obj, f)
    model.to(DEVICE)
    print(f"  {name}: {res} params={count_params(model)}", flush=True)


def first_layer(model) -> torch.Tensor:
    linear = next(m for m in model.net if isinstance(m, torch.nn.Linear))
    return linear.weight.detach().double().to(DEVICE)


def node_problem(W1, Phi, node, d, rng):
    """Radius of the first-layer box per unit eps, and z displacements of unit witnesses.

    Phi is K*N (numpy). Only columns where some row is nonzero can contribute.
    """
    support = np.flatnonzero(np.any(Phi != 0, axis=0))
    P = torch.from_numpy(Phi[:, support]).to(DEVICE)
    K = P.shape[0]
    radius = torch.zeros(W1.shape[0], dtype=torch.float64, device=DEVICE)
    for j in range(d):
        radius += torch.abs(W1[:, torch.arange(K, device=DEVICE) * d + j] @ P).sum(1)
    dz = np.zeros((NUM_WITNESSES, K * d))
    for w in range(NUM_WITNESSES):
        delta = torch.from_numpy(rng.uniform(-1, 1, (len(support), d))).to(DEVICE)
        dz[w] = (P @ delta).reshape(-1).cpu().numpy()
    return radius.cpu().numpy(), dz, len(support)


def export_bundles(models, x, y, A_hat, T, eval_nodes, out_root):
    """models: {name: (net, branch names)}. Writes <name>/node_bundle.mat."""
    n, d = x.shape
    rng = np.random.default_rng(SEED)
    store = {name: {"phi_diag": [], "z0": [], "radius": [], "dz": [], "support": []} for name in models}
    A_t, T_t = A_hat.T.tocsr(), T.T.tocsr()
    for start in range(0, len(eval_nodes), CHUNK):
        t0 = time.time()
        nodes = eval_nodes[start:start + CHUNK]
        rows_t = np.zeros((n, len(nodes)))
        rows_t[nodes, np.arange(len(nodes))] = 1.0
        rows = dict(iter_branches(rows_t, A_t, T_t))
        for name, (net, names) in models.items():
            W1 = first_layer(net)
            s = store[name]
            for c, node in enumerate(nodes):
                Phi = np.stack([rows[b][:, c] for b in names])
                z0 = (Phi @ x).reshape(-1)
                radius, dz, support = node_problem(W1, Phi, node, d, rng)
                s["phi_diag"].append(Phi[:, node])
                s["z0"].append(z0)
                s["radius"].append(radius)
                s["dz"].append(dz)
                s["support"].append(support)
        print(f"  bundles {start + len(nodes)}/{len(eval_nodes)} ({time.time() - t0:.0f}s, "
              f"support med {int(np.median(s['support']))})", flush=True)
    for name, s in store.items():
        savemat(out_root / name / "node_bundle.mat", {
            "eval_nodes": np.array(eval_nodes) + 1, "y": y[eval_nodes], "x_nodes": x[eval_nodes],
            "phi_diag": np.stack(s["phi_diag"]), "z0": np.stack(s["z0"]),
            "radius": np.stack(s["radius"]), "dz": np.stack(s["dz"]),
            "support": np.array(s["support"]),
        }, do_compression=True)


def load_products(root: str):
    from ogb.nodeproppred import PygNodePropPredDataset
    ds = PygNodePropPredDataset("ogbn-products", root=root)
    data, split = ds[0], ds.get_idx_split()
    return (data.x.numpy(), data.y.view(-1).numpy(), data.edge_index.numpy(),
            {k: v.numpy() for k, v in split.items() if k != "valid"} | {"val": split["valid"].numpy()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--teacher_logits", default="", help="Optional .npy of GCN logits for KD.")
    args = parser.parse_args()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    x, y, edge_index, split = load_products(args.root)
    n, d = x.shape
    out_ch = int(y.max()) + 1
    print(f"products: n={n} d={d} edges={edge_index.shape[1]} classes={out_ch} "
          f"splits={ {k: len(v) for k, v in split.items()} } x_std_mean={x.std(0).mean():.3f}", flush=True)
    A_hat, T = build_operators(edge_index, n)
    print(f"operators ready ({time.time() - t0:.0f}s)", flush=True)
    bank = load_bank(x, A_hat, T, out_root / "bank")
    print(f"bank ready ({time.time() - t0:.0f}s)", flush=True)

    Y = {k: torch.from_numpy(y[v]).long() for k, v in split.items()}
    X0 = {k: torch.from_numpy(np.asarray(bank["x0"][v])) for k, v in split.items()}
    set_seed()
    mlp = fit(NodeMLP(d, HIDDEN, out_ch, LAYERS, "relu", DROPOUT).to(DEVICE), X0, Y)
    finish("mlp", mlp, out_root, evaluate(mlp, X0, Y), d, "mlp")

    summary, states = {}, {}
    for p, s in CONFIGS:
        names = branch_names(p, s)
        X = {k: stacked(bank, names, v) for k, v in split.items()}
        set_seed()
        net = fit(NodeMLP(len(names) * d, HIDDEN, out_ch, LAYERS, "relu", DROPOUT).to(DEVICE), X, Y)
        tag = f"p{p}_s{s}_t0"
        summary[tag] = evaluate(net, X, Y)
        states[tag] = (net, p, s)
        print(f"  sign {tag}: {summary[tag]} ({time.time() - t0:.0f}s)", flush=True)
        with (out_root / "sign_sweep.json").open("w") as f:
            json.dump(summary, f, indent=2)
    ranked = sorted(summary, key=lambda k: summary[k]["val_acc"], reverse=True)
    models = {"mlp": (mlp, ["x0"])}
    for tag in ranked[:TOP_SIGN]:
        net, p, s = states[tag]
        names = branch_names(p, s)
        finish(f"sign_{tag}", net, out_root, summary[tag], d, "sign",
               {"p": p, "s": s, "t": 0, "ppr_alpha": PPR_ALPHA, "ppr_terms": PPR_TERMS,
                "operator_names": names})
        models[f"sign_{tag}"] = (net, names)

    teacher, names = states[ranked[0]][0], branch_names(*states[ranked[0]][1:])
    with torch.no_grad():
        soft = F.softmax(predict(teacher, stacked(bank, names, split["train"])) / TEMP, -1)
    set_seed()
    kd = fit(NodeMLP(d, HIDDEN, out_ch, LAYERS, "relu", DROPOUT).to(DEVICE), X0, Y, soft)
    finish("mlp_kd", kd, out_root, evaluate(kd, X0, Y), d, "mlp")
    models["mlp_kd"] = (kd, ["x0"])

    eval_mask = np.zeros(n, dtype=bool)
    eval_mask[split["val"]] = True
    eval_nodes = stratified_nodes(y, eval_mask, NUM_EVAL_NODES)
    with (out_root / "eval_nodes.json").open("w") as f:
        json.dump(eval_nodes, f)
    export_bundles(models, x.astype(np.float64), y, A_hat, T, eval_nodes, out_root)
    print(f"done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
