"""MLP / GCN / MLP-Fair / SIGN(p,s,t) / baseline MLP-KD on a transductive node task.

Follows the CiteSeer-PCA protocol: PCA fit on training nodes, same widths and
hyperparameters, and baseline KD (lam=0.5, T=4) on training nodes. Verified nodes
are a seeded class-stratified sample of the validation split.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import savemat
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
from torch_geometric.data import Data

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import NodeGCN, NodeMLP
from train_citeseer_pca import export_model

from precompute_sign import build_operator_sequence

SEED = 8
MAX_HOPS = 4
PPR_ALPHA = 0.05
PCA_DIM = 32
LAM, TEMP = 0.5, 4.0
HP = {"lr": 0.01, "weight_decay": 5e-4, "max_epochs": 10000, "patience": 20, "eval_freq": 10}
MLP_HIDDEN, MLP_LAYERS, MLP_DROPOUT = 64, 2, 0.2
GCN_HIDDEN, GCN_DROPOUT = 64, 0.5
NUM_EVAL_NODES = 500
TOP_SIGN = 5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_mgtab(root: str) -> Data:
    """Bot label, relations collapsed to one simple undirected graph, official 7:2:1 split."""
    load = lambda name: torch.load(f"{root}/{name}.pt", weights_only=True)
    x, y = load("features").float(), load("labels_bot").long()
    ei = load("edge_index")
    ei = ei[:, ei[0] != ei[1]]
    ei = torch.unique(torch.cat([ei, ei.flip(0)], dim=1), dim=1)
    n = x.shape[0]
    masks = [torch.zeros(n, dtype=torch.bool) for _ in range(3)]
    masks[0][: int(0.7 * n)] = True
    masks[1][int(0.7 * n): int(0.9 * n)] = True
    masks[2][int(0.9 * n):] = True
    return Data(x=x, y=y, edge_index=ei, train_mask=masks[0], val_mask=masks[1], test_mask=masks[2])


LOADERS = {"mgtab": load_mgtab}


def apply_pca(data: Data, dim: int = PCA_DIM) -> float:
    pca = PCA(n_components=dim, random_state=SEED)
    pca.fit(data.x[data.train_mask].numpy())
    data.x = torch.from_numpy(pca.transform(data.x.numpy()).astype(np.float32))
    return float(pca.explained_variance_ratio_.sum())


def branch_indices(p: int, s: int, t: int, max_hops: int = MAX_HOPS) -> list[int]:
    """Positions in the x0,p1..,s1..,t1.. bank of the branches SIGN(p,s,t) uses."""
    return ([0] + list(range(1, p + 1)) + list(range(1 + max_hops, 1 + max_hops + s))
            + list(range(1 + 2 * max_hops, 1 + 2 * max_hops + t)))


def operator_bank(x, edge_index, n, eval_nodes):
    """Branches Phi^k*X and rows Phi^k[eval_nodes], by repeated products with Phi.

    Powers of Phi fill in, so they are never formed as matrices.
    """
    base = dict(build_operator_sequence(edge_index, n, 1, 1, 1, PPR_ALPHA))
    names, branches, rows = ["x0"], [x], {}
    identity_rows = np.zeros((len(eval_nodes), n))
    identity_rows[np.arange(len(eval_nodes)), eval_nodes] = 1.0
    for family in ("p", "s", "t"):
        op = base[f"{family}1"]
        cur_x, cur_rows = x, identity_rows
        for k in range(1, MAX_HOPS + 1):
            cur_x = op.dot(cur_x)
            cur_rows = op.T.dot(cur_rows.T).T
            names.append(f"{family}{k}")
            branches.append(cur_x)
            rows[f"{family}{k}"] = cur_rows
    return names, branches, rows


def metrics(logits: torch.Tensor, y: torch.Tensor) -> dict:
    pred = logits.argmax(-1)
    return {"acc": (pred == y).float().mean().item(),
            "macro_f1": f1_score(y.cpu().numpy(), pred.cpu().numpy(), average="macro")}


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def fair_hidden(target: int, in_ch: int, layers: int, out_ch: int) -> int:
    a, b, c = layers - 1, in_ch + layers + out_ch, out_ch - target
    return max(int((-b + math.sqrt(max(b ** 2 - 4 * a * c, 0))) / (2 * a)), 1)


def stratified_nodes(y: np.ndarray, mask: np.ndarray, n: int, seed: int = SEED) -> list[int]:
    rng = np.random.default_rng(seed)
    classes = np.unique(y[mask])
    picked = []
    for c in classes:
        idx = rng.permutation(np.flatnonzero(mask & (y == c)))
        picked.extend(idx[: n // len(classes)].tolist())
    return sorted(picked)


def fit(model, data, x, teacher_soft=None):
    """Early-stopped on validation loss; teacher_soft holds training-node soft targets."""
    opt = torch.optim.Adam(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    tr, va = data.train_mask, data.val_mask
    best_loss, best_state, bad = float("inf"), deepcopy(model.state_dict()), 0
    for epoch in range(1, HP["max_epochs"] + 1):
        model.train()
        opt.zero_grad()
        out = model(x, data.edge_index)
        loss = F.cross_entropy(out[tr], data.y[tr])
        if teacher_soft is not None:
            kd = F.kl_div(F.log_softmax(out[tr] / TEMP, dim=-1), teacher_soft,
                          reduction="batchmean") * TEMP ** 2
            loss = LAM * loss + (1 - LAM) * kd
        loss.backward()
        opt.step()
        if epoch % HP["eval_freq"] != 0:
            continue
        model.eval()
        with torch.no_grad():
            val_loss = F.cross_entropy(model(x, data.edge_index)[va], data.y[va]).item()
        if val_loss < best_loss:
            best_loss, best_state, bad = val_loss, deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= HP["patience"]:
                break
    model.load_state_dict(best_state)
    return model.eval()


def finish(name, model, data, x, out_root, family, extra, sign_config=None):
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        logits = model(x, data.edge_index)
    val, test = metrics(logits[data.val_mask], data.y[data.val_mask]), \
        metrics(logits[data.test_mask], data.y[data.test_mask])
    with (out_dir / "results.json").open("w") as f:
        json.dump({"model": name, "seed": SEED, "val_acc": val["acc"],
                   "val_macro_f1": val["macro_f1"], "test_acc": test["acc"],
                   "test_macro_f1": test["macro_f1"], "params": count_params(model),
                   **extra}, f, indent=2)
    torch.save(model.state_dict(), out_dir / "model.pt")
    export_model(name, model, str(out_dir))
    model_json = out_dir / "model_export.json"
    with model_json.open() as f:
        obj = json.load(f)
    obj["metadata"] = {"backend_format": "cora-json-v1", "model_family": family,
                       "task_level": "node", "uses_edge_features": False,
                       "feature_dim": int(data.x.shape[1])}
    if sign_config is not None:
        obj["metadata"].update(input_mode="sign_node_vector", sign_config=sign_config)
    with model_json.open("w") as f:
        json.dump(obj, f)
    with (out_dir / "logits.npy").open("wb") as f:
        np.save(f, logits.cpu().numpy())
    print(f"  {name}: val_acc={val['acc']:.4f} val_f1={val['macro_f1']:.4f} "
          f"test_acc={test['acc']:.4f} params={count_params(model)}", flush=True)
    return val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(LOADERS), required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--stage", choices=["gate", "all"], default="all")
    args = parser.parse_args()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    data = LOADERS[args.dataset](args.root)
    n, raw_dim = data.num_nodes, data.x.shape[1]
    set_seed()
    raw = NodeMLP(raw_dim, MLP_HIDDEN, 2, MLP_LAYERS, "relu", MLP_DROPOUT).to(DEVICE)
    raw_data = data.clone().to(DEVICE)
    raw = fit(raw, raw_data, raw_data.x)
    with torch.no_grad():
        print("raw-feature MLP:", metrics(raw(raw_data.x)[raw_data.val_mask],
                                          raw_data.y[raw_data.val_mask]), flush=True)

    explained = apply_pca(data)
    edge_index_np = data.edge_index.numpy()
    print(f"{args.dataset}: nodes={n} edges={edge_index_np.shape[1]} raw_dim={raw_dim} "
          f"pca_explained={explained:.3f} labels={torch.bincount(data.y).tolist()}", flush=True)

    x_np = data.x.numpy().astype(np.float64)
    eval_nodes = stratified_nodes(data.y.numpy(), data.val_mask.numpy(), NUM_EVAL_NODES)
    with (out_root / "eval_nodes.json").open("w") as f:
        json.dump(eval_nodes, f)
    names, branches, rows = operator_bank(x_np, edge_index_np, n, eval_nodes)
    bank = torch.stack([torch.from_numpy(b.astype(np.float32)) for b in branches]).to(DEVICE)
    savemat(out_root / "operator_rows.mat", {"x": x_np, "eval_nodes": np.array(eval_nodes) + 1,
                                             "y": data.y.numpy(), **rows}, do_compression=True)
    print(f"bank ready ({time.time() - t0:.0f}s)", flush=True)

    data = data.to(DEVICE)
    in_ch, out_ch = data.x.shape[1], int(data.y.max()) + 1

    set_seed()
    mlp = fit(NodeMLP(in_ch, MLP_HIDDEN, out_ch, MLP_LAYERS, "relu", MLP_DROPOUT).to(DEVICE), data, data.x)
    finish("mlp", mlp, data, data.x, out_root, "mlp", {"hidden": MLP_HIDDEN})

    set_seed()
    gcn = fit(NodeGCN(in_ch, GCN_HIDDEN, out_ch, 2, 2, act="relu", dropout=GCN_DROPOUT).to(DEVICE),
              data, data.x)
    finish("gcn", gcn, data, data.x, out_root, "gcn", {"hidden": GCN_HIDDEN})

    summary, states = {}, {}
    for p in range(MAX_HOPS + 1):
        for s in range(MAX_HOPS + 1):
            for t in range(MAX_HOPS + 1):
                if p + s + t == 0:
                    continue
                tag = f"p{p}_s{s}_t{t}"
                x = bank[branch_indices(p, s, t)].transpose(0, 1).flatten(1)
                set_seed()
                model = fit(NodeMLP(x.shape[1], MLP_HIDDEN, out_ch, MLP_LAYERS, "relu",
                                    MLP_DROPOUT).to(DEVICE), data, x)
                with torch.no_grad():
                    out = model(x)
                val = metrics(out[data.val_mask], data.y[data.val_mask])
                test = metrics(out[data.test_mask], data.y[data.test_mask])
                summary[tag] = {"val_acc": val["acc"], "val_macro_f1": val["macro_f1"],
                                "test_acc": test["acc"], "test_macro_f1": test["macro_f1"]}
                states[tag] = (deepcopy(model), x.shape[1], (p, s, t))
                print(f"  sign {tag}: val_acc={val['acc']:.4f} val_f1={val['macro_f1']:.4f}", flush=True)
    with (out_root / "sign_sweep.json").open("w") as f:
        json.dump(summary, f, indent=2)
    ranked = sorted(summary, key=lambda k: summary[k]["val_macro_f1"], reverse=True)
    print("best SIGN:", ranked[:TOP_SIGN], summary[ranked[0]], flush=True)
    for tag in ranked[:TOP_SIGN]:
        model, _, (p, s, t) = states[tag]
        x = bank[branch_indices(p, s, t)].transpose(0, 1).flatten(1)
        op_names = [names[i] for i in branch_indices(p, s, t)]
        finish(f"sign_{tag}", model, data, x, out_root, "sign", {},
               {"p": p, "s": s, "t": t, "ppr_alpha": PPR_ALPHA, "operator_names": op_names})
    if args.stage == "gate":
        return

    for k in range(1, 5):
        target = count_params(NodeMLP((k + 1) * in_ch, MLP_HIDDEN, out_ch, MLP_LAYERS, "relu"))
        hidden = fair_hidden(target, in_ch, MLP_LAYERS, out_ch)
        set_seed()
        m = fit(NodeMLP(in_ch, hidden, out_ch, MLP_LAYERS, "relu", MLP_DROPOUT).to(DEVICE), data, data.x)
        finish(f"mlp_fair_k{k}", m, data, data.x, out_root, "mlp",
               {"hidden": hidden, "sign_k": k, "sign_params": target})

    with torch.no_grad():
        soft = F.softmax(gcn(data.x, data.edge_index)[data.train_mask] / TEMP, dim=-1)
    set_seed()
    kd = NodeMLP(in_ch, MLP_HIDDEN, out_ch, MLP_LAYERS, "relu", MLP_DROPOUT).to(DEVICE)
    kd = fit(kd, data, data.x, teacher_soft=soft)
    finish("mlp_kd", kd, data, data.x, out_root, "mlp",
           {"hidden": MLP_HIDDEN, "lambda": LAM, "temperature": TEMP})
    print(f"done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
