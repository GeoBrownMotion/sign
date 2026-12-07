"""MLP-Fair k=1..4 on ogbn-products: raw-feature MLPs parameter-matched to SIGN with k+1 branches.

Same construction as train_node_task.py's MLP-Fair (fair_hidden on the paper's MLP layout) and
the same training loop as train_products.py's MLP, so the rows sit beside the draft's MLP.
Writes <out_dir>/mlp_fair_k{k}/ with model_export.json, results.json and the x0-only
node_bundle.mat that run_products_verification reads.

    python train_products_fair.py --root DATA --out_dir OUT/products
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import savemat

import train_products as P
from train_node_task import count_params, fair_hidden


def x0_bundle(model, x, y, eval_nodes, out_dir: Path):
    """Node bundle for an x0-only MLP: Phi is the one-hot row of the target node."""
    n, d = x.shape
    W1 = P.first_layer(model)
    rng = np.random.default_rng(P.SEED)
    s = {"phi_diag": [], "z0": [], "radius": [], "dz": [], "support": []}
    for node in eval_nodes:
        Phi = np.zeros((1, n))
        Phi[0, node] = 1.0
        radius, dz, support = P.node_problem(W1, Phi, node, d, rng)
        for k, v in zip(s, (Phi[:, node], x[node].astype(np.float64), radius, dz, support)):
            s[k].append(v)
    savemat(out_dir / "node_bundle.mat", {
        "eval_nodes": np.array(eval_nodes) + 1, "y": y[eval_nodes], "x_nodes": x[eval_nodes],
        **{k: (np.array(v) if k == "support" else np.stack(v)) for k, v in s.items()}},
        do_compression=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out_dir", required=True, help="train_products.py's output (holds eval_nodes.json)")
    args = parser.parse_args()
    out_root = Path(args.out_dir)
    t0 = time.time()

    x, y, _, split = P.load_products(args.root)
    n, d = x.shape
    out_ch = int(y.max()) + 1
    eval_nodes = json.loads((out_root / "eval_nodes.json").read_text())
    X0 = {k: torch.from_numpy(x[v]) for k, v in split.items()}
    Y = {k: torch.from_numpy(y[v]).long() for k, v in split.items()}

    for k in range(1, 5):
        target = count_params(P.NodeMLP((k + 1) * d, P.HIDDEN, out_ch, P.LAYERS, "relu"))
        hidden = fair_hidden(target, d, P.LAYERS, out_ch)
        P.set_seed()
        model = P.fit(P.NodeMLP(d, hidden, out_ch, P.LAYERS, "relu", P.DROPOUT).to(P.DEVICE), X0, Y)
        name = f"mlp_fair_k{k}"
        P.finish(name, model, out_root, {**P.evaluate(model, X0, Y), "hidden": hidden, "sign_k": k,
                                         "sign_params": target}, d, "mlp")
        x0_bundle(model, x, y, eval_nodes, out_root / name)
        print(f"  {name}: hidden {hidden} (target params {target}) ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
