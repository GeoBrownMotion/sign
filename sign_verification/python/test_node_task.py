"""Checks for train_node_task: repeated products must equal explicit operator powers."""
import numpy as np

import train_products as tp

from precompute_sign import build_operator_sequence
from train_node_task import MAX_HOPS, PPR_ALPHA, branch_indices, operator_bank


def test_bank_matches_operator_powers():
    rng = np.random.default_rng(0)
    n, d = 30, 4
    x = rng.normal(size=(n, d))
    edge_index = rng.integers(0, n, size=(2, 90))
    edge_index = edge_index[:, edge_index[0] != edge_index[1]]
    nodes = [2, 7, 19]
    names, branches, rows = operator_bank(x, edge_index, n, nodes)
    ops = build_operator_sequence(edge_index, n, MAX_HOPS, MAX_HOPS, MAX_HOPS, PPR_ALPHA)
    assert names == [name for name, _ in ops]
    for (name, op), branch in zip(ops, branches):
        if op is None:
            continue
        np.testing.assert_allclose(branch, op.dot(x), atol=1e-10)
        np.testing.assert_allclose(rows[name], op[nodes].toarray(), atol=1e-10)


def test_branch_indices_follow_bank_order():
    assert branch_indices(1, 2, 1) == [0, 1, 5, 6, 9]


def test_truncated_ppr_converges_to_exact():
    rng = np.random.default_rng(1)
    n = 25
    edge_index = rng.integers(0, n, size=(2, 80))
    edge_index = edge_index[:, edge_index[0] != edge_index[1]]
    x = rng.normal(size=(n, 3))
    ops = dict(build_operator_sequence(edge_index, n, 0, 1, 0, PPR_ALPHA))
    _, T = tp.build_operators(edge_index, n)
    terms = tp.PPR_TERMS
    tp.PPR_TERMS = 2000
    try:
        np.testing.assert_allclose(tp.apply_ppr(T, x), ops["s1"].dot(x), atol=1e-8)
    finally:
        tp.PPR_TERMS = terms


def test_rows_match_explicit_operator():
    rng = np.random.default_rng(2)
    n = 25
    edge_index = rng.integers(0, n, size=(2, 80))
    edge_index = edge_index[:, edge_index[0] != edge_index[1]]
    A_hat, T = tp.build_operators(edge_index, n)
    x = rng.normal(size=(n, 3))
    nodes = [3, 11]
    e = np.zeros((n, 2))
    e[nodes, [0, 1]] = 1.0
    rows = dict(tp.iter_branches(e, A_hat.T.tocsr(), T.T.tocsr()))
    feats = dict(tp.iter_branches(x, A_hat, T))
    for name in rows:
        np.testing.assert_allclose(rows[name].T @ x, feats[name][nodes], atol=1e-10)
