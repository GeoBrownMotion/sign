"""Empirical accuracy under random feature noise and random edge removal (draft Tables VI/VII)
for MalNet-Tiny and ogbn-products.

Protocol of sign/export_perturbed.py (the draft's tables):
  features  x + U(-eps, eps) on every node, eps in FEATURE_EPS, seed 42 per eps;
  edges     remove a fraction f of the undirected non-self-loop edges (at least one), seed 42
            per f, both directions together; self-loops kept.
Scored on the full validation split: accuracy over the 500 MalNet val graphs, and over the
39,323 products val nodes.

Every model is rebuilt from its model_export.json, the network CORA verified (BatchNorm folded),
and the clean score is checked against results.json before anything is perturbed. SIGN features
are recomputed from the perturbed graph; GCN runs on it directly. On MalNet the node features are
degree profiles of the graph, so after edge removal they are recomputed too: unlike on the other
datasets, the MLP family is not edge-invariant here.

    python empirical_perturbation.py --task malnet --models DIR --splits SPLITS.pt --out OUT.json
    python empirical_perturbation.py --task products --models DIR --root DATA --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

from precompute_sign import _gcn_norm, _make_undirected_adj, _row_norm

SEED = 42
FEATURE_EPS = [0.001, 0.005, 0.01, 0.05]
EDGE_FRAC = [0.001, 0.005, 0.01, 0.05]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ACTS = {"relu": nn.ReLU, "tanh": nn.Tanh}


# ── models from CORA JSON ──────────────────────────────────────────────────

def linear(layer) -> nn.Linear:
    W = torch.tensor(layer["W"], dtype=torch.float32)
    lin = nn.Linear(W.shape[1], W.shape[0])
    lin.weight.data, lin.bias.data = W, torch.tensor(layer["b"], dtype=torch.float32)
    return lin


def load_export(path: Path):
    """('mlp', Sequential head without pooling) or ('gcn', [(kind, Linear, act)], pooled)."""
    obj = json.loads(path.read_text())
    layers, meta = obj["layers"], obj.get("metadata", {})
    if any(l["type"] == "gcn" for l in layers):
        stack = [(l["type"], linear(l), l.get("act", "")) for l in layers if l["type"] in ("gcn", "lin")]
        return "gcn", stack, any(l["type"] == "global_mean_pool" for l in layers), meta
    mods = []
    for l in layers:
        if l["type"] == "lin":
            mods.append(linear(l))
            if l.get("act") in ACTS:
                mods.append(ACTS[l["act"]]())
    return "mlp", nn.Sequential(*mods).eval(), None, meta


def to_torch_sparse(A: sp.csr_matrix) -> torch.Tensor:
    A = A.tocsr().astype(np.float32)
    return torch.sparse_csr_tensor(torch.from_numpy(A.indptr.astype(np.int64)),
                                   torch.from_numpy(A.indices.astype(np.int64)),
                                   torch.from_numpy(A.data), size=A.shape, device=DEVICE)


@torch.no_grad()
def gcn_forward(stack, x: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
    h = x
    for kind, lin, act in stack:
        lin = lin.to(x.device)
        h = A_hat @ (h @ lin.weight.T) + lin.bias if kind == "gcn" else lin(h)
        h = torch.relu(h) if act == "relu" else torch.tanh(h) if act == "tanh" else h
    return h


# ── perturbations ──────────────────────────────────────────────────────────

def feature_noise(shape, eps: float, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(-eps, eps, size=shape).astype(np.float32)


def drop_edges(A: sp.csr_matrix, frac: float, rng: np.random.Generator) -> sp.csr_matrix:
    """Remove a fraction of A's undirected non-self-loop edges; A is symmetric 0/1."""
    upper = sp.triu(A, k=1).tocoo()
    m = upper.nnz
    k = min(m, max(int(m * frac), 1 if (frac > 0 and m > 0) else 0))
    keep = np.ones(m, dtype=bool)
    keep[rng.choice(m, size=k, replace=False)] = False
    u, v = upper.row[keep], upper.col[keep]
    n = A.shape[0]
    off = sp.csr_matrix((np.ones(2 * len(u)), (np.r_[u, v], np.r_[v, u])), shape=(n, n))
    return (off + sp.diags(A.diagonal())).tocsr()


# ── MalNet-Tiny (graph level) ──────────────────────────────────────────────

def degree_profile(A: sp.csr_matrix, mean, std) -> np.ndarray:
    """MalNet's node features for graph A: standardized log1p local degree profile.
    Runs in the main process (torch inside forked workers can deadlock)."""
    from torch_geometric.data import Data
    from torch_geometric.transforms import LocalDegreeProfile
    ei = np.vstack(A.nonzero()).astype(np.int64)
    d = LocalDegreeProfile()(Data(edge_index=torch.from_numpy(ei), num_nodes=A.shape[0]))
    return ((torch.log1p(torch.nan_to_num(d.x.float())) - mean) / std).numpy()


def _malnet_graph(args):
    """Pooled SIGN bank [13, d], node features and GCN operator for one graph (pure numpy/scipy)."""
    import train_graph_task as T
    x, A = args
    ei = np.vstack(sp.triu(A, k=1).nonzero()).astype(np.int64)
    bank = T.pooled_branches(x.astype(np.float64), ei).astype(np.float32)
    n = A.shape[0]
    A_hat = _gcn_norm(_make_undirected_adj(ei, n) + sp.eye(n)).tocsr().astype(np.float32)
    return bank, x.astype(np.float32), A_hat


def run_malnet(args) -> dict:
    import train_graph_task as T
    splits = torch.load(args.splits, weights_only=False)
    mean, std = T.standardize(splits)
    graphs = splits["val"]
    y = np.array([int(g.y.item()) for g in graphs])
    adjs = [_make_undirected_adj(g.edge_index.numpy(), g.num_nodes) for g in graphs]
    xs = [g.x.numpy().astype(np.float32) for g in graphs]
    models = {d.name: load_export(d / "model_export.json") for d in sorted(Path(args.models).iterdir())
              if (d / "model_export.json").exists()}

    def conditions():
        yield "clean", list(zip(xs, adjs))
        for eps in FEATURE_EPS:
            rng = np.random.default_rng(SEED)
            yield f"feat_{eps}", [(x + feature_noise(x.shape, eps, rng), A) for x, A in zip(xs, adjs)]
        for frac in EDGE_FRAC:  # degree-profile features follow the perturbed graph
            rng = np.random.default_rng(SEED)
            dropped = [drop_edges(A, frac, rng) for A in adjs]
            yield f"edge_{frac}", [(degree_profile(B, mean, std), B) for B in dropped]

    out = {name: {} for name in models}
    with Pool(args.workers) as pool:
        for cond, jobs in conditions():
            t0 = time.time()
            done = pool.map(_malnet_graph, jobs, chunksize=4)
            bank = torch.from_numpy(np.stack([b for b, _, _ in done]))
            for name, (kind, model, pooled, meta) in models.items():
                if kind == "gcn":
                    logits = torch.stack([gcn_forward(model, torch.from_numpy(x), to_cpu_sparse(Ah)).mean(0)
                                          for _, x, Ah in done])
                else:
                    sc = meta.get("sign_config")
                    feats = (T.sign_tensor(bank.numpy(), sc["p"], sc["s"], sc["t"]).cpu() if sc
                             else bank[:, 0])
                    with torch.no_grad():
                        logits = model(feats)
                out[name][cond] = float((logits.argmax(-1).numpy() == y).mean())
            print(f"{cond}: {time.time() - t0:.0f}s " + " ".join(f"{k}={v[cond]:.3f}" for k, v in out.items()),
                  flush=True)
    return out


def to_cpu_sparse(A: sp.csr_matrix) -> torch.Tensor:
    A = A.tocoo()
    return torch.sparse_coo_tensor(np.vstack([A.row, A.col]), A.data, A.shape).coalesce()


# ── ogbn-products (node level) ─────────────────────────────────────────────

@torch.no_grad()
def products_branches(x: torch.Tensor, A_hat: torch.Tensor, T_op: torch.Tensor, alpha: float, terms: int,
                      max_p: int = 3, max_s: int = 2) -> dict:
    """x0, p1..p3, s1..s2 exactly as train_products.iter_branches, in float32 on the GPU."""
    out, cur = {"x0": x}, x
    for k in range(1, max_p + 1):
        cur = A_hat @ cur
        out[f"p{k}"] = cur
    cur = x
    for k in range(1, max_s + 1):
        term, total = cur, alpha * cur
        for m in range(1, terms + 1):
            term = T_op @ term
            total = total + alpha * (1 - alpha) ** m * term
        cur = total
        out[f"s{k}"] = cur
    return out


def run_products(args) -> dict:
    import train_products as P
    x_np, y_np, edge_index, split = P.load_products(args.root)
    n = x_np.shape[0]
    val = torch.from_numpy(split["val"]).long()
    y = torch.from_numpy(y_np[split["val"]]).long()
    t0 = time.time()
    A = _make_undirected_adj(edge_index, n)
    print(f"adjacency ready ({time.time() - t0:.0f}s), undirected edges {sp.triu(A, k=1).nnz}", flush=True)
    models = {d.name: load_export(d / "model_export.json") for d in sorted(Path(args.models).iterdir())
              if (d / "model_export.json").exists()}
    out = {name: {} for name in models}

    def score(cond, x_np_c, A_c):
        t1 = time.time()
        A_sl = (A_c + sp.eye(n, format="csr")).tocsr()
        A_hat, T_op = to_torch_sparse(_gcn_norm(A_sl)), to_torch_sparse(_row_norm(A_sl))
        x = torch.from_numpy(x_np_c).to(DEVICE)
        br = products_branches(x, A_hat, T_op, P.PPR_ALPHA, P.PPR_TERMS)
        for name, (kind, model, _, meta) in models.items():
            if kind == "gcn":
                logits = gcn_forward(model, x, A_hat)[val.to(DEVICE)]
            else:
                names = (meta.get("sign_config") or {}).get("operator_names", ["x0"])
                feats = torch.cat([br[b][val.to(DEVICE)] for b in names], dim=1)
                with torch.no_grad():
                    logits = model.to(DEVICE)(feats)
            out[name][cond] = float((logits.argmax(-1).cpu() == y).float().mean())
        del A_hat, T_op, br, x
        torch.cuda.empty_cache()
        print(f"{cond}: {time.time() - t1:.0f}s " + " ".join(f"{k}={v[cond]:.4f}" for k, v in out.items()),
              flush=True)

    score("clean", x_np.astype(np.float32), A)
    for eps in FEATURE_EPS:
        rng = np.random.default_rng(SEED)
        score(f"feat_{eps}", x_np.astype(np.float32) + feature_noise(x_np.shape, eps, rng), A)
    for frac in EDGE_FRAC:
        rng = np.random.default_rng(SEED)
        score(f"edge_{frac}", x_np.astype(np.float32), drop_edges(A, frac, rng))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["malnet", "products"], required=True)
    parser.add_argument("--models", required=True, help="directory of model dirs holding model_export.json")
    parser.add_argument("--splits", help="MalNet: cached raw splits (glnn/malnet/splits.pt)")
    parser.add_argument("--root", help="products: OGB data root")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    res = run_malnet(args) if args.task == "malnet" else run_products(args)
    Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
