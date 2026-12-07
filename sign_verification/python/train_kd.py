"""GLNN-style MLP-KD on CiteSeer-PCA: stronger teachers, a fixed protocol, a student sweep.

Modes
  old           the paper's protocol: the KD loss covers only the 120 training nodes.
  transductive  the teacher sees the whole graph; the KD loss covers every node (GLNN).
  inductive     val and test nodes are cut from the graph while the teacher trains and
                while the student distills. The teacher is selected on a graph that adds
                back only the val nodes, so no test node is read before evaluation.

The student is always the paper's verifiable NodeMLP on PCA-32 features. Teachers are
never verified, so they may use the raw 3,703-dim features. Teacher logits are cached;
nodes a teacher must not see keep NaN logits, so any leak into the KD loss shows up as NaN.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GATConv, GCN2Conv, GCNConv, GPSConv, SAGEConv, TransformerConv
from torch_geometric.utils import subgraph

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import NodeGCN, NodeMLP

from precompute_sign import build_operator_sequence
from train_node_task import set_seed
from train_pca_fair_kd import export_node_mlp

SEED, PCA_DIM, PPR_ALPHA = 8, 32, 0.05
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODES = ("old", "transductive", "inductive")

# The paper's student and its training loop (train_citeseer_pca.py).
STUDENT_HP = {"lr": 0.01, "weight_decay": 5e-4, "max_epochs": 10000, "patience": 20, "eval_freq": 10}
PAPER_KD = {"lam": 0.5, "temp": 4.0, "hidden": 64, "dropout": 0.2}
GRID = {"lam": [0.0, 0.2, 0.5, 0.8], "temp": [1.0, 2.0, 4.0],
        "hidden": [64, 128, 256], "dropout": [0.0, 0.2, 0.5]}

# "paper" teachers reproduce the draft's GCN and best SIGN with the paper's own loop
# (early stop on val loss); the others follow the usual Planetoid recipe (best val acc).
PAPER_LOOP = {"lr": 0.01, "max_epochs": 10000, "eval_freq": 10, "patience": 20, "select": "loss"}
PLANETOID_LOOP = {"lr": 0.01, "max_epochs": 1000, "eval_freq": 1, "patience": 200, "select": "acc"}
TEACHERS = {
    "gcn_paper": {"arch": "nodegcn", "input": "pca", "hidden": 64, "dropout": 0.5, **PAPER_LOOP},
    "sign_paper": {"arch": "sign", "input": "pca", "pst": (3, 4, 1), "hidden": 64, "dropout": 0.2,
                   **PAPER_LOOP},
    **{f"{arch}_{inp}": {"arch": arch, "input": inp, **PLANETOID_LOOP, **spec}
       for arch, spec in {
           "gcn": {"hidden": 256, "dropout": 0.5},
           "sage": {"hidden": 256, "dropout": 0.5},
           "gat": {"hidden": 64, "heads": 8, "dropout": 0.6, "lr": 0.005},
           "gcnii": {"hidden": 256, "layers": 32, "alpha": 0.1, "theta": 0.6, "dropout": 0.7},
           "transformer": {"hidden": 64, "heads": 8, "dropout": 0.5, "lr": 0.005},
           "gps": {"hidden": 64, "heads": 4, "layers": 2, "dropout": 0.5, "lr": 0.005},
           "sign": {"pst": (3, 4, 1), "hidden": 256, "dropout": 0.5},
       }.items()
       for inp in ("raw", "pca")},
}


def load_citeseer(root: str):
    """PCA-32 fit on the training nodes (the paper's features) plus row-normalised raw features."""
    data = Planetoid(root=root, name="CiteSeer")[0]
    x = data.x.numpy()
    pca = PCA(n_components=PCA_DIM, random_state=SEED).fit(x[data.train_mask.numpy()])
    data.x_raw = data.x / data.x.sum(1, keepdim=True).clamp(min=1)
    data.x = torch.from_numpy(pca.transform(x).astype(np.float32))
    return data


# --------------------------------------------------------------------------- graph views

def graph_views(data, mode: str):
    """Node sets the teacher trains on and is selected on, and the nodes the KD loss covers."""
    n = data.num_nodes
    if mode == "inductive":
        train_nodes = torch.nonzero(~(data.val_mask | data.test_mask)).view(-1)
        val_nodes = torch.nonzero(~data.test_mask).view(-1)
    else:
        train_nodes = val_nodes = torch.arange(n)
    distill = torch.nonzero(data.train_mask).view(-1) if mode == "old" else train_nodes
    return train_nodes, val_nodes, distill


def induced(data, nodes: torch.Tensor) -> torch.Tensor:
    ei, _ = subgraph(nodes, data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes)
    return ei


def positions(nodes: torch.Tensor, n: int) -> torch.Tensor:
    pos = torch.full((n,), -1, dtype=torch.long)
    pos[nodes] = torch.arange(len(nodes))
    return pos


# --------------------------------------------------------------------------- teachers

class TwoLayer(nn.Module):
    def __init__(self, arch, in_ch, hidden, out_ch, dropout, heads=8, **_):
        super().__init__()
        self.dropout = dropout
        if arch == "gcn":
            self.c1, self.c2 = GCNConv(in_ch, hidden), GCNConv(hidden, out_ch)
        elif arch == "sage":
            self.c1, self.c2 = SAGEConv(in_ch, hidden), SAGEConv(hidden, out_ch)
        elif arch == "gat":
            self.c1 = GATConv(in_ch, hidden // heads, heads=heads, dropout=dropout)
            self.c2 = GATConv(hidden, out_ch, heads=1, dropout=dropout)
        elif arch == "transformer":
            self.c1 = TransformerConv(in_ch, hidden // heads, heads=heads, dropout=dropout)
            self.c2 = TransformerConv(hidden, out_ch, heads=1, dropout=dropout)

    def forward(self, x, ei):
        x = F.dropout(x, self.dropout, self.training)
        x = F.elu(self.c1(x, ei))
        return self.c2(F.dropout(x, self.dropout, self.training), ei)


class GCNII(nn.Module):
    def __init__(self, in_ch, hidden, out_ch, layers, alpha, theta, dropout, **_):
        super().__init__()
        self.dropout = dropout
        self.lin_in, self.lin_out = nn.Linear(in_ch, hidden), nn.Linear(hidden, out_ch)
        self.convs = nn.ModuleList(GCN2Conv(hidden, alpha, theta, k + 1) for k in range(layers))

    def forward(self, x, ei):
        x0 = h = F.relu(self.lin_in(F.dropout(x, self.dropout, self.training)))
        for conv in self.convs:
            h = F.relu(conv(F.dropout(h, self.dropout, self.training), x0, ei))
        return self.lin_out(F.dropout(h, self.dropout, self.training))


class GPS(nn.Module):
    """Graph transformer: GCN message passing plus full multi-head attention over all nodes."""

    def __init__(self, in_ch, hidden, out_ch, layers, heads, dropout, **_):
        super().__init__()
        self.dropout = dropout
        self.lin_in, self.lin_out = nn.Linear(in_ch, hidden), nn.Linear(hidden, out_ch)
        self.convs = nn.ModuleList(GPSConv(hidden, GCNConv(hidden, hidden), heads=heads, dropout=dropout)
                                   for _ in range(layers))

    def forward(self, x, ei, batch=None):
        """Attention runs within each graph of `batch` (the whole input if None)."""
        h = self.lin_in(F.dropout(x, self.dropout, self.training))
        for conv in self.convs:
            h = conv(h, ei, batch)
        return self.lin_out(F.dropout(h, self.dropout, self.training))


class SIGNTeacher(nn.Module):
    """NodeMLP over a precomputed [X, Phi_1 X, ...] bank; the bank is the input, edges unused."""

    def __init__(self, in_ch, hidden, out_ch, dropout, **_):
        super().__init__()
        self.mlp = NodeMLP(in_ch, hidden, out_ch, 2, "relu", dropout)

    def forward(self, x, ei, batch=None):
        return self.mlp(x)


def build_teacher(spec: dict, in_ch: int, out_ch: int) -> nn.Module:
    arch = spec["arch"]
    if arch == "nodegcn":
        return NodeGCN(in_ch, spec["hidden"], out_ch, 2, 2, act="relu", dropout=spec["dropout"])
    if arch in ("sign", "gcnii", "gps"):
        cls = {"sign": SIGNTeacher, "gcnii": GCNII, "gps": GPS}[arch]
        return cls(in_ch, out_ch=out_ch, **spec)
    return TwoLayer(arch, in_ch, spec["hidden"], out_ch, spec["dropout"], spec.get("heads", 8))


def teacher_input(spec: dict, data, nodes: torch.Tensor, ei: torch.Tensor) -> torch.Tensor:
    """Teacher features of `nodes`, with SIGN branches computed on their induced graph only."""
    x = (data.x_raw if spec["input"] == "raw" else data.x)[nodes]
    return sign_bank(x, ei, spec["pst"]) if spec["arch"] == "sign" else x


def sign_bank(x: torch.Tensor, ei: torch.Tensor, pst) -> torch.Tensor:
    """[X, Phi_1 X, ...] in build_operator_sequence's branch order, by repeated products with Phi."""
    X = x.numpy().astype(np.float64)
    base = dict(build_operator_sequence(ei.numpy(), len(X), *(min(k, 1) for k in pst), PPR_ALPHA))
    parts = [X]
    for family, k in zip("pst", pst):
        cur = X
        for _ in range(k):
            cur = base[f"{family}1"].dot(cur)
            parts.append(cur)
    return torch.from_numpy(np.concatenate(parts, 1).astype(np.float32))


def train_teacher(spec: dict, data, mode: str, views=None):
    """Returns (n x C logits with NaN on nodes outside the training view, metrics).

    views = (train_nodes, val_nodes) overrides the mode's graph views (glnn_run.py passes
    GLNN's observed nodes for both)."""
    n, C = data.num_nodes, int(data.y.max()) + 1
    train_nodes, val_nodes = views if views is not None else graph_views(data, mode)[:2]
    views = {}
    for name, nodes in (("train", train_nodes), ("val", val_nodes), ("full", torch.arange(n))):
        ei = induced(data, nodes)
        views[name] = (teacher_input(spec, data, nodes, ei).to(DEVICE), ei.to(DEVICE))
    tr = positions(train_nodes, n)[data.train_mask].to(DEVICE)
    va = positions(val_nodes, n)[data.val_mask].to(DEVICE)
    y = data.y.to(DEVICE)

    set_seed(SEED)
    model = build_teacher(spec, views["train"][0].shape[1], C).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=spec["lr"], weight_decay=5e-4)
    best, best_state, bad = None, deepcopy(model.state_dict()), 0
    for epoch in range(1, spec["max_epochs"] + 1):
        model.train()
        opt.zero_grad()
        F.cross_entropy(model(*views["train"])[tr], y[data.train_mask]).backward()
        opt.step()
        if epoch % spec["eval_freq"]:
            continue
        model.eval()
        with torch.no_grad():
            out = model(*views["val"])[va]
        score = (F.cross_entropy(out, y[data.val_mask]).item() if spec["select"] == "loss"
                 else -(out.argmax(-1) == y[data.val_mask]).float().mean().item())
        if best is None or score < best:
            best, best_state, bad = score, deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= spec["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = torch.full((n, C), float("nan"))
        logits[train_nodes] = model(*views["train"]).cpu()
        val_out = model(*views["val"])[va].cpu()
        full_out = model(*views["full"]).cpu()
    acc = lambda out, m: (out.argmax(-1) == data.y[m]).float().mean().item()
    return logits, {"val_acc": acc(val_out, data.val_mask),
                    "test_acc": acc(full_out[data.test_mask], data.test_mask), "epochs": epoch}


# --------------------------------------------------------------------------- student

def kd_loss(out, y, train_idx, soft_logits, distill, lam, temp):
    """lam * CE on labelled nodes + (1 - lam) * T^2 * KL(teacher || student) on distill nodes."""
    loss = lam * F.cross_entropy(out[train_idx], y[train_idx]) if lam > 0 else 0.0
    if lam < 1:
        target = F.softmax(soft_logits[distill] / temp, -1)
        kd = F.kl_div(F.log_softmax(out[distill] / temp, -1), target, reduction="batchmean")
        loss = loss + (1 - lam) * temp ** 2 * kd
    return loss


def fit_student(data, soft_logits, distill, lam, temp, hidden, dropout):
    """The paper's student loop: early stop on validation loss."""
    x, y = data.x.to(DEVICE), data.y.to(DEVICE)
    tr = torch.nonzero(data.train_mask).view(-1).to(DEVICE)
    va = data.val_mask.to(DEVICE)
    soft = soft_logits.to(DEVICE) if soft_logits is not None else None
    distill = distill.to(DEVICE)
    set_seed(SEED)
    model = NodeMLP(x.shape[1], hidden, int(data.y.max()) + 1, 2, "relu", dropout).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=STUDENT_HP["lr"], weight_decay=STUDENT_HP["weight_decay"])
    best, best_state, bad = float("inf"), deepcopy(model.state_dict()), 0
    for epoch in range(1, STUDENT_HP["max_epochs"] + 1):
        model.train()
        opt.zero_grad()
        kd_loss(model(x), y, tr, soft, distill, lam, temp).backward()
        opt.step()
        if epoch % STUDENT_HP["eval_freq"]:
            continue
        model.eval()
        with torch.no_grad():
            val_loss = F.cross_entropy(model(x)[va], y[va]).item()
        if val_loss < best:
            best, best_state, bad = val_loss, deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= STUDENT_HP["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(-1).cpu()
    acc = lambda m: (pred[m] == data.y[m]).float().mean().item()
    return model.cpu(), {"val_acc": acc(data.val_mask), "test_acc": acc(data.test_mask),
                         "val_loss": best, "epochs": epoch,
                         "params": sum(p.numel() for p in model.parameters())}


# --------------------------------------------------------------------------- driver

def teacher_logits(name, data, mode, cache: Path):
    """Cached per (teacher, mode); old mode distills from the transductive teacher."""
    tmode = "transductive" if mode == "old" else mode
    path = cache / tmode / name
    if (path / "logits.pt").exists():
        return torch.load(path / "logits.pt"), json.loads((path / "results.json").read_text())
    t0 = time.time()
    logits, res = train_teacher(TEACHERS[name], data, tmode)
    res = {"teacher": name, "mode": tmode, **res, "seconds": time.time() - t0,
           "spec": {k: v for k, v in TEACHERS[name].items()}}
    path.mkdir(parents=True, exist_ok=True)
    torch.save(logits, path / "logits.pt")
    (path / "results.json").write_text(json.dumps(res, indent=2))
    print(f"  teacher {tmode}/{name}: val {res['val_acc']:.4f} test {res['test_acc']:.4f} "
          f"({res['seconds']:.0f}s)", flush=True)
    return logits, res


def student_tag(r: dict) -> str:
    return f"{r['teacher']}_l{r['lam']}_T{r['temp']:g}_h{r['hidden']}_d{r['dropout']}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--teachers", nargs="+", default=list(TEACHERS))
    parser.add_argument("--stage", choices=["teachers", "sweep", "export"], default="sweep")
    parser.add_argument("--top", type=int, default=3)
    args = parser.parse_args()
    out = Path(args.out_dir)
    data = load_citeseer(args.root)

    for mode in args.modes:
        teachers = ["gcn_paper"] if mode == "old" else args.teachers
        for name in teachers:
            teacher_logits(name, data, mode, out / "teachers")
    if args.stage == "teachers":
        return

    for mode in args.modes:
        path = out / mode / "sweep.json"
        rows = json.loads(path.read_text()) if path.exists() else []
        done = {student_tag(r) for r in rows}
        _, _, distill = graph_views(data, mode)
        if mode == "old":
            jobs = [("gcn_paper", PAPER_KD)]
        else:
            # The best of each family (raw or PCA input), plus the paper's two teachers.
            res = {t: teacher_logits(t, data, mode, out / "teachers")[1] for t in args.teachers}
            fam = {}
            for t, r in res.items():
                key = t if t.endswith("_paper") else t.rsplit("_", 1)[0]
                if key not in fam or r["val_acc"] > res[fam[key]]["val_acc"]:
                    fam[key] = t
            configs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
            jobs = [(t, c) for t in sorted(fam.values()) for c in configs]
            # No-KD references: lam = 1 at every width and dropout.
            jobs += [("none", {"lam": 1.0, "temp": 1.0, "hidden": h, "dropout": d})
                     for h in GRID["hidden"] for d in GRID["dropout"]]
        path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for i, (t, cfg) in enumerate(jobs):
            row = {"teacher": t, **cfg}
            if student_tag(row) in done:
                continue
            soft = None if t == "none" else teacher_logits(t, data, mode, out / "teachers")[0]
            _, res = fit_student(data, soft, distill, **cfg)
            rows.append({**row, "mode": mode, **res})
            if i % 25 == 0 or i == len(jobs) - 1:
                path.write_text(json.dumps(rows, indent=1))
                print(f"  {mode} {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s) "
                      f"best val {max(r['val_acc'] for r in rows):.4f}", flush=True)
        path.write_text(json.dumps(rows, indent=1))

    if args.stage != "export":
        return
    for mode in args.modes:
        rows = json.loads((out / mode / "sweep.json").read_text())
        rows = [r for r in rows if r["teacher"] != "none"]
        rows.sort(key=lambda r: (-r["val_acc"], r["val_loss"]))
        _, _, distill = graph_views(data, mode)
        for rank, r in enumerate(rows[: args.top], 1):
            cfg = {k: r[k] for k in ("lam", "temp", "hidden", "dropout")}
            soft = teacher_logits(r["teacher"], data, mode, out / "teachers")[0]
            model, res = fit_student(data, soft, distill, **cfg)
            assert abs(res["val_acc"] - r["val_acc"]) < 1e-6, (res, r)
            d = out / mode / "students" / f"top{rank}"
            export_acc = export_node_mlp(model, data, f"mlp_kd_{mode}_top{rank}", str(d))
            (d / "results.json").write_text(json.dumps(
                {**r, "tag": student_tag(r), "export_full_acc": export_acc}, indent=2))
            print(f"  export {mode} top{rank}: {student_tag(r)} val {r['val_acc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
