"""The sparse-propagation forward must match NodeGCN with GCNConv."""
import numpy as np
import scipy.sparse as sp
import torch

from train_products import build_operators
from train_products_gcn import HOPS, NodeGCN, SymSpmm, forward, neighbourhoods, to_torch


def small_graph(n=40, m=90, seed=0):
    rng = np.random.default_rng(seed)
    ei = rng.integers(0, n, (2, m))
    return ei[:, ei[0] != ei[1]]


def test_forward_matches_gcnconv():
    torch.manual_seed(0)
    ei = small_graph()
    n, d = 40, 7
    A_hat, _ = build_operators(ei, n)
    x = torch.randn(n, d)
    model = NodeGCN(d, 16, 5, 2, 2, "relu", 0.5).eval()
    sym = torch.from_numpy(np.hstack([ei, ei[::-1]])).long()
    with torch.no_grad():
        ref = model(x, torch.unique(sym, dim=1))
        out = forward(model, x, to_torch(A_hat))
        rows = np.array([3, 17, 0, 29])
        sub = forward(model, x, to_torch(A_hat), to_torch(A_hat[rows]))
    assert torch.allclose(ref, out, atol=1e-5)
    assert torch.allclose(ref[rows], sub, atol=1e-5)


def test_sym_spmm_gradient():
    torch.manual_seed(0)
    A_hat, _ = build_operators(small_graph(), 40)
    A = to_torch(A_hat).double()
    h = torch.randn(40, 3, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda v: SymSpmm.apply(A, v), (h,))


def test_neighbourhoods_match_bfs():
    ei = small_graph()
    n = 40
    A_hat, _ = build_operators(ei, n)
    G = (A_hat != 0).toarray()
    for node, sets in zip([0, 5], neighbourhoods(A_hat, [0, 5])):
        reach = {node}
        for h in range(HOPS):
            reach |= {j for i in reach for j in np.flatnonzero(G[i])}
            assert set(sets[h].tolist()) == reach
