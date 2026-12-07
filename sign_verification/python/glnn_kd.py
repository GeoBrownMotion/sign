"""GLNN-style distillation (Zhang et al., ICLR 2022) into CORA-verifiable MLP students.

Follows the official code (snap-research/graphless-neural-networks, train_and_eval.py):
  soft targets   every node the teacher has seen: all nodes (transductive), or all nodes
                 except a held-out share of the test nodes (inductive, GLNN's graph_split);
  loop           per epoch one mini-batch pass on hard labels weighted lam, then one on soft
                 targets weighted 1 - lam (both passes always run, as in GLNN); the state with
                 the best validation metric, checked every epoch, is kept; patience 50;
  baseline MLP   the same loop with the soft pass switched off (GLNN's MLP "teacher").
Departures for our setting: a T^2-scaled temperature (GLNN's T = 1 stays in the grid),
BatchNorm folded into the preceding Linear before export, a binary KD term for multi-label
tasks, and teacher-labelled augmented copies where a task has no unlabelled data.
"""
from __future__ import annotations

import random
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import NodeMLP  # noqa: E402
from train_fair_sign import FairSIGNMLP  # noqa: E402

SEED = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOOP = {"max_epoch": 500, "patience": 50, "batch_size": 512}
SEARCH = {"lr": [0.01, 0.005, 0.001], "weight_decay": [0.0, 5e-4, 1e-3, 5e-3],
          "dropout": [0.0, 0.1, 0.2, 0.4, 0.6], "width": [1, 2, 4], "norm": ["none", "batch"]}
REFINE = {"lam": [0.0, 0.2, 0.5], "temp": [1.0, 2.0, 4.0]}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- splits

def inductive_split(test: torch.Tensor, rate: float = 0.2, seed: int = SEED):
    """GLNN's idx_split: (held-out inductive test nodes, observed test nodes)."""
    set_seed(seed)
    perm = torch.randperm(len(test))
    cut = int(len(test) * rate)
    return test[perm[:cut]], test[perm[cut:]]


def observed_nodes(n: int, held_out: torch.Tensor) -> torch.Tensor:
    """Every node except the held-out ones; unlabelled nodes outside any split stay observed."""
    keep = torch.ones(n, dtype=torch.bool)
    keep[held_out] = False
    return torch.nonzero(keep).view(-1)


# --------------------------------------------------------------------------- student

class Student(nn.Module):
    """[Linear -> BatchNorm? -> act -> Dropout] x layers -> Linear.

    With norm="none" this is NodeMLP (node tasks) or the pooled-vector head (graph tasks)
    layer for layer; with BatchNorm, `plain()` folds each eval-mode BatchNorm into the
    Linear before it, so the exported network is the same function without any norm layer.
    """

    def __init__(self, d, hidden, out, layers, act="relu", dropout=0.0, norm="none"):
        super().__init__()
        dims = [d] + [hidden] * layers
        self.lins = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        self.lins.append(nn.Linear(dims[-1], out))
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden) for _ in range(layers)) if norm == "batch" else None
        self.act, self.dropout, self.spec = act, dropout, (d, hidden, out, layers)

    def forward(self, x):
        for k, lin in enumerate(self.lins[:-1]):
            x = lin(x)
            if self.norms is not None:
                x = self.norms[k](x)
            x = torch.relu(x) if self.act == "relu" else torch.tanh(x)
            x = F.dropout(x, self.dropout, self.training)
        return self.lins[-1](x)

    @torch.no_grad()
    def folded(self):
        """(W, b) per Linear with eval-mode BatchNorm folded in."""
        out = []
        for k, lin in enumerate(self.lins):
            W, b = lin.weight.detach().clone(), lin.bias.detach().clone()
            if self.norms is not None and k < len(self.norms):
                bn = self.norms[k]
                s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                W, b = s[:, None] * W, s * (b - bn.running_mean) + bn.bias
            out.append((W.cpu(), b.cpu()))
        return out

    def plain(self, kind: str = "node") -> nn.Module:
        """The exportable model: NodeMLP for node tasks, the pooled-vector head for graph tasks."""
        d, hidden, out, layers = self.spec
        model = (NodeMLP(d, hidden, out, layers, self.act, self.dropout) if kind == "node"
                 else FairSIGNMLP(d, hidden, out, layers))
        lins = [m for m in model.net if isinstance(m, nn.Linear)]
        for lin, (W, b) in zip(lins, self.folded()):
            lin.weight.data.copy_(W)
            lin.bias.data.copy_(b)
        return model.eval()


# --------------------------------------------------------------------------- losses

def hard_loss(out, y, multilabel=False, weight=None):
    if multilabel:
        return F.binary_cross_entropy_with_logits(out, y)
    return F.cross_entropy(out, y, weight=weight)


def soft_loss(out, teacher, temp=1.0, multilabel=False):
    """T^2 * KL(teacher || student) at temperature T; per-label binary KL for multi-label."""
    if multilabel:
        return temp ** 2 * F.binary_cross_entropy_with_logits(out / temp, torch.sigmoid(teacher / temp))
    return temp ** 2 * F.kl_div(F.log_softmax(out / temp, -1), F.log_softmax(teacher / temp, -1),
                                reduction="batchmean", log_target=True)


# --------------------------------------------------------------------------- training

@dataclass
class Problem:
    """Tensors on DEVICE. `soft` is (x, teacher logits), or a callable epoch -> (x, logits)
    that draws a fresh set of teacher-labelled inputs per epoch; None trains a plain MLP."""
    x_l: torch.Tensor
    y_l: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    metric: Callable
    soft: Optional[object] = None
    multilabel: bool = False
    class_weight: Optional[torch.Tensor] = None


def batches(n: int, size: int):
    """GLNN's train_mini_batch order: a random permutation cut into full batches."""
    k = max(1, n // size)
    idx = torch.randperm(n)[: k * size] if k > 1 else torch.randperm(n)
    return idx.view(k, -1)


def one_pass(model, opt, x, target, size, loss_fn, weight):
    model.train()
    for idx in batches(len(x), size):
        idx = idx.to(x.device)
        loss = weight * loss_fn(model(x[idx]), target[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()


@torch.no_grad()
def predict(model, x, size=65536):
    model.eval()
    return torch.cat([model(x[i:i + size]) for i in range(0, len(x), size)])


def fit(model: Student, prob: Problem, lam=0.0, temp=1.0, lr=0.01, weight_decay=0.0,
        batch_size=LOOP["batch_size"], max_epoch=LOOP["max_epoch"], patience=LOOP["patience"],
        seed=SEED):
    """GLNN's distill_run: returns (model at its best validation metric, info)."""
    set_seed(seed)
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    hard = lambda out, y: hard_loss(out, y, prob.multilabel, prob.class_weight)
    soft = lambda out, t: soft_loss(out, t, temp, prob.multilabel)
    best, best_epoch, state, count = -1.0, 0, deepcopy(model.state_dict()), 0
    for epoch in range(1, max_epoch + 1):
        if prob.soft is None:
            one_pass(model, opt, prob.x_l, prob.y_l, batch_size, hard, 1.0)
        else:
            one_pass(model, opt, prob.x_l, prob.y_l, batch_size, hard, lam)
            x_t, z_t = prob.soft(epoch) if callable(prob.soft) else prob.soft
            one_pass(model, opt, x_t, z_t, batch_size, soft, 1.0 - lam)
        score = prob.metric(predict(model, prob.x_val), prob.y_val)
        if score >= best:
            best, best_epoch, state, count = score, epoch, deepcopy(model.state_dict()), 0
        else:
            count += 1
        if count == patience:
            break
    model.load_state_dict(state)
    return model.eval(), {"val_metric": best, "best_epoch": best_epoch, "epochs": epoch}


# --------------------------------------------------------------------------- search

def sample_configs(n: int, widths, seed: int = SEED, space=SEARCH) -> list[dict]:
    """One random draw of optimizer configs, shared by the MLP and every KD run."""
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    while len(out) < n:
        c = {k: (v[rng.integers(len(v))] if k != "width" else widths[rng.integers(len(widths))])
             for k, v in space.items()}
        c = {k: (float(v) if isinstance(v, (np.floating, float)) else
                 int(v) if isinstance(v, (np.integer, int)) else str(v)) for k, v in c.items()}
        key = tuple(sorted(c.items()))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


# --------------------------------------------------------------------------- augmentation

def drop_nodes(x: torch.Tensor, ei: torch.Tensor, p: float, gen: torch.Generator):
    keep = torch.rand(len(x), generator=gen) >= p
    if keep.sum() == 0:
        keep[torch.randint(len(x), (1,), generator=gen)] = True
    pos = torch.full((len(x),), -1, dtype=torch.long)
    pos[keep] = torch.arange(int(keep.sum()))
    m = keep[ei[0]] & keep[ei[1]]
    return x[keep], pos[ei[:, m]], keep


def drop_edges(ei: torch.Tensor, p: float, gen: torch.Generator):
    """Drops undirected edges: both directions of a pair go together."""
    lo, hi = torch.minimum(ei[0], ei[1]), torch.maximum(ei[0], ei[1])
    pair = lo * (int(ei.max()) + 1 if ei.numel() else 1) + hi
    uniq, inv = torch.unique(pair, return_inverse=True)
    keep = torch.rand(len(uniq), generator=gen) >= p
    return ei[:, keep[inv]]


def augment(x: torch.Tensor, ei: torch.Tensor, kind: str, scale: float, std: torch.Tensor,
            gen: torch.Generator):
    """One perturbed copy of a graph: (x, edge_index, kept-node mask or None)."""
    if kind == "noise":
        return x + scale * std * torch.randn(x.shape, generator=gen), ei, None
    if kind == "dropnode":
        return drop_nodes(x, ei, scale, gen)
    if kind == "dropedge":
        return x, drop_edges(ei, scale, gen), None
    raise ValueError(kind)


AUGMENTS = [("noise", 0.01), ("noise", 0.05), ("dropnode", 0.1), ("dropedge", 0.2)]
