"""Checks for train_graph_task: the branch bank must equal the original precompute."""
import numpy as np
import pytest
import torch
from torch_geometric.nn import global_mean_pool

from precompute_sign import compute_pooled_sign_vector
from train_graph_task import (
    PPR_ALPHA,
    as_pool_first_mlp,
    branch_indices,
    fair_hidden,
    flatten_graph,
    pooled_branches,
    tfs,
)


def random_graph(n=40, d=5, m=120, seed=0):
    rng = np.random.default_rng(seed)
    edge_index = rng.integers(0, n, size=(2, m))
    edge_index = edge_index[:, edge_index[0] != edge_index[1]]
    return rng.normal(size=(n, d)), edge_index


@pytest.mark.parametrize("pst", [(1, 0, 0), (0, 2, 0), (0, 0, 3), (2, 1, 1), (4, 4, 4), (3, 4, 1)])
def test_bank_matches_precompute(pst):
    x, edge_index = random_graph()
    p, s, t = pst
    bank = pooled_branches(x, edge_index)
    got = bank[branch_indices(p, s, t)].reshape(-1)
    want, _ = compute_pooled_sign_vector(x, edge_index, p, s, t, PPR_ALPHA)
    np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-10)


def test_branch_count():
    assert len(branch_indices(2, 3, 1)) == 7


def test_pool_first_wrapper_matches_head():
    head = tfs.FairSIGNMLP(5, 16, 3, 2).eval()
    mlp = as_pool_first_mlp(head, 5, 16, 3, 2)
    x = torch.randn(9, 5)
    batch = torch.zeros(9, dtype=torch.long)
    torch.testing.assert_close(mlp(x, None, batch), head(global_mean_pool(x, batch)))


def test_flatten_is_column_major():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    assert flatten_graph(x).tolist() == [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]


def test_fair_hidden_close_to_target():
    target = sum(p.numel() for p in tfs.FairSIGNMLP(15, 256, 5, 4).parameters())
    h = fair_hidden(target, 5, 4, 5)
    got = sum(p.numel() for p in tfs.FairSIGNMLP(5, h, 5, 4).parameters())
    assert abs(got - target) / target < 0.01
