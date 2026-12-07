"""The KD loss covers the intended nodes in each mode; inductive mode never reads test nodes."""
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

import train_kd
from train_kd import PLANETOID_LOOP, fit_student, graph_views, kd_loss, train_teacher

FAST = {**PLANETOID_LOOP, "max_epochs": 30, "patience": 10}


def toy(n=60, C=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    ei = torch.randint(0, n, (2, 200), generator=g)
    ei = ei[:, ei[0] != ei[1]]
    ei = torch.unique(torch.cat([ei, ei.flip(0)], 1), dim=1)
    masks = torch.zeros(3, n, dtype=torch.bool)
    masks[0, :12], masks[1, 12:24], masks[2, 24:40] = True, True, True
    x = torch.randn(n, 8, generator=g)
    return Data(x=x, x_raw=x.abs(), y=torch.randint(0, C, (n,), generator=g), edge_index=ei,
                train_mask=masks[0], val_mask=masks[1], test_mask=masks[2])


def test_distill_nodes_per_mode():
    data = toy()
    _, _, old = graph_views(data, "old")
    assert set(old.tolist()) == set(range(12))
    tr, va, trans = graph_views(data, "transductive")
    assert len(trans) == len(tr) == len(va) == data.num_nodes
    tr, va, ind = graph_views(data, "inductive")
    assert set(ind.tolist()) == set(tr.tolist()) == set(range(12)) | set(range(40, 60))
    assert set(va.tolist()) == set(range(24)) | set(range(40, 60))


def test_inductive_teacher_never_reads_test_nodes():
    for spec in ({"arch": "gcn", "input": "pca", "hidden": 16, "dropout": 0.5, **FAST},
                 {"arch": "sign", "input": "raw", "pst": (1, 1, 1), "hidden": 16, "dropout": 0.2, **FAST}):
        data = toy()
        logits, _ = train_teacher(spec, data, "inductive")
        unseen = data.val_mask | data.test_mask
        assert torch.isnan(logits[unseen]).all() and not torch.isnan(logits[~unseen]).any()
        # Change every test node's features and wire test nodes to observed ones.
        other = toy()
        test = torch.nonzero(other.test_mask).view(-1)
        other.x[test] += 5.0
        other.x_raw[test] += 5.0
        extra = torch.stack([test, torch.arange(len(test)) + 40])
        other.edge_index = torch.cat([other.edge_index, extra, extra.flip(0)], 1)
        again, _ = train_teacher(spec, other, "inductive")
        assert torch.allclose(logits[~unseen], again[~unseen])


def test_kd_loss_terms():
    torch.manual_seed(0)
    out, y = torch.randn(10, 3), torch.randint(0, 3, (10,))
    tr, distill = torch.arange(4), torch.arange(10)
    assert torch.isclose(kd_loss(out, y, tr, None, distill, 1.0, 4.0), F.cross_entropy(out[:4], y[:4]))
    assert torch.isclose(kd_loss(out, y, tr, out.clone(), distill, 0.0, 4.0), torch.tensor(0.0), atol=1e-6)
    # NaN teacher logits outside the distill set must not reach the loss.
    soft = out.clone()
    soft[6:] = float("nan")
    loss = kd_loss(out.requires_grad_(), y, tr, soft + 1.0, torch.arange(6), 0.3, 2.0)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(out.grad).all()


def test_student_runs_in_inductive_mode():
    data = toy()
    train_kd.STUDENT_HP = {**train_kd.STUDENT_HP, "max_epochs": 40}
    logits, _ = train_teacher({"arch": "gcn", "input": "pca", "hidden": 16, "dropout": 0.5, **FAST},
                              data, "inductive")
    _, _, distill = graph_views(data, "inductive")
    _, res = fit_student(data, logits, distill, 0.2, 2.0, 16, 0.2)
    assert np.isfinite(res["val_loss"])
