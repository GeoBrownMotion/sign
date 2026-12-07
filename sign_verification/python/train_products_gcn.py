"""Full-batch GCN on ogbn-products, and the neighbourhoods its CORA attempt needs.

The model is a plain NodeGCN, so it exports like the other node GCNs. Training
propagates with one sparse A_hat product per layer instead of GCNConv's per-edge
messages (edges*hidden floats do not fit on the GPU). A_hat is GCNConv's own
normalisation (self-loops, symmetric), so both compute the same function.

CORA's node path extracts the (layers+1)-hop subgraph, which keeps the 2-hop nodes'
degrees exact. We record 1..3-hop sizes for every eval node and export that subgraph
for the eval nodes with the smallest neighbourhoods, the most favourable case.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import NodeGCN

from train_node_task import set_seed
from train_products import DEVICE, build_operators, finish, load_products

HIDDEN, CONV_LAYERS, LIN_LAYERS, DROPOUT = 256, 2, 2, 0.5
HP = {"lr": 1e-2, "max_epochs": 500, "eval_freq": 5, "patience": 10}
NUM_ATTEMPTS = 10
HOPS = CONV_LAYERS + 1


def to_torch(A: sp.csr_matrix) -> torch.Tensor:
    A = A.tocoo()
    idx = torch.from_numpy(np.vstack([A.row, A.col]).astype(np.int64))
    return torch.sparse_coo_tensor(idx, torch.from_numpy(A.data.astype(np.float32)), A.shape).coalesce()


class SymSpmm(torch.autograd.Function):
    """A @ h for symmetric A; the backward reuses A instead of building its transpose."""

    @staticmethod
    def forward(ctx, A, h):
        ctx.A = A
        return torch.sparse.mm(A, h)

    @staticmethod
    def backward(ctx, grad):
        return None, torch.sparse.mm(ctx.A, grad)


def forward(model: NodeGCN, x: torch.Tensor, A: torch.Tensor, A_rows=None) -> torch.Tensor:
    """NodeGCN.forward with GCNConv's propagation written as A_hat @ (h W) + b.

    With A_rows (the rows of A_hat for some nodes), the last conv and the linear head
    run only for those nodes; the output rows follow A_rows.
    """
    h = F.dropout(x, p=model.dropout, training=model.training)
    for k, conv in enumerate(model.convs):
        if A_rows is not None and k == len(model.convs) - 1:
            h = torch.sparse.mm(A_rows, conv.lin(h))
        else:
            h = SymSpmm.apply(A, conv.lin(h))
        h = model.act(h + conv.bias)
        h = F.dropout(h, p=model.dropout, training=model.training)
    return model.lins(h)


def fit(model, x, A, y, split, A_split):
    opt = torch.optim.Adam(model.parameters(), lr=HP["lr"])
    tr, va = split["train"], split["val"]
    best_loss, best_state, bad = float("inf"), deepcopy(model.state_dict()), 0
    for epoch in range(1, HP["max_epochs"] + 1):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(forward(model, x, A, A_split["train"]), y[tr])
        loss.backward()
        opt.step()
        if epoch % HP["eval_freq"] != 0:
            continue
        model.eval()
        with torch.no_grad():
            val_loss = F.cross_entropy(forward(model, x, A, A_split["val"]), y[va]).item()
        print(f"    epoch {epoch} train {loss.item():.4f} val {val_loss:.4f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_state, bad = val_loss, deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= HP["patience"]:
                break
    model.load_state_dict(best_state)
    return model.eval()


def evaluate(logits: torch.Tensor, y: torch.Tensor, split) -> dict:
    from train_node_task import metrics
    out = {}
    for k in ("val", "test"):
        m = metrics(logits[split[k]], y[split[k]])
        out[f"{k}_acc"], out[f"{k}_macro_f1"] = m["acc"], m["macro_f1"]
    return out


def neighbourhoods(A: sp.csr_matrix, nodes: list[int]) -> list[list[np.ndarray]]:
    """Node sets within 1..HOPS hops of each node, on the sparsity pattern of A."""
    P = (A != 0).astype(np.int8).tocsr()
    out = []
    for node in nodes:
        reach, sets = np.array([node]), []
        for _ in range(HOPS):
            reach = np.union1d(reach, P[reach].indices)
            sets.append(reach)
        out.append(sets)
    return out


def export_subgraph(path: Path, node: int, nodes: np.ndarray, x, logits, y, P: sp.csr_matrix):
    """data_export.json for one eval node: its HOPS-hop subgraph, target first."""
    order = np.concatenate([[node], nodes[nodes != node]])
    S = sp.triu(P[order][:, order], k=1).tocoo()
    hdr = ["input", "output", "output_label", "target_label", "edge_index", "edge_weight"]
    row = [x[order].tolist(), logits[order].tolist(), logits[order].argmax(1).tolist(),
           y[order].tolist(), [S.row.tolist(), S.col.tolist()], []]
    with path.open("w") as f:
        json.dump([hdr, row], f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()
    out_root = Path(args.out_dir)
    t0 = time.time()

    x, y, edge_index, split = load_products(args.root)
    n, d = x.shape
    out_ch = int(y.max()) + 1
    A_hat, _ = build_operators(edge_index, n)
    print(f"A_hat ready nnz={A_hat.nnz} ({time.time() - t0:.0f}s)", flush=True)

    X, Y = torch.from_numpy(x).float().to(DEVICE), torch.from_numpy(y).long().to(DEVICE)
    A = to_torch(A_hat).to(DEVICE)
    S = {k: torch.from_numpy(v).to(DEVICE) for k, v in split.items()}
    A_split = {k: to_torch(A_hat[split[k]]).to(DEVICE) for k in ("train", "val")}
    set_seed()
    model = NodeGCN(d, HIDDEN, out_ch, CONV_LAYERS, LIN_LAYERS, "relu", DROPOUT).to(DEVICE)
    model = fit(model, X, A, Y, S, A_split)
    del A_split
    with torch.no_grad():
        logits = forward(model, X, A)
    finish("gcn", model, out_root, evaluate(logits, Y, S), d, "gcn")
    logits = logits.cpu().numpy()
    np.save(out_root / "gcn" / "logits.npy", logits)
    print(f"trained ({time.time() - t0:.0f}s)", flush=True)

    eval_nodes = json.load((out_root / "eval_nodes.json").open())
    sets = neighbourhoods(A_hat, eval_nodes)
    sizes = np.array([[len(s) for s in node_sets] for node_sets in sets])
    with (out_root / "gcn" / "hop_sizes.json").open("w") as f:
        json.dump({"eval_nodes": eval_nodes, "sizes": sizes.tolist(), "hops": list(range(1, HOPS + 1))}, f)
    for h in range(HOPS):
        print(f"  {h + 1}-hop: median {np.median(sizes[:, h]):.0f} p10 {np.percentile(sizes[:, h], 10):.0f} "
              f"min {sizes[:, h].min()} max {sizes[:, h].max()}", flush=True)

    P = (A_hat != 0).astype(np.int8).tocsr()
    sub_dir = out_root / "gcn" / "subgraphs"
    sub_dir.mkdir(exist_ok=True)
    chosen = np.argsort(sizes[:, -1], kind="stable")[:NUM_ATTEMPTS]
    for i in chosen:
        export_subgraph(sub_dir / f"node_{eval_nodes[i]}.json", eval_nodes[i], sets[i][-1],
                        x, logits, y, P)
    with (sub_dir / "chosen.json").open("w") as f:
        json.dump([int(eval_nodes[i]) for i in chosen], f)
    print(f"done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
