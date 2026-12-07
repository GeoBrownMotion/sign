"""MLP-KD on the multi-graph tasks: PPI (node, multi-label) and ENZYMES (graph-level).

Both are inductive by construction: students distill only on the training graphs, whose
nodes (PPI) or graphs (ENZYMES) are all labelled, so there are no unlabelled nodes to add.
Protocol fixes against the draft:
  PPI      the KD term now carries Eq. 6's T^2 factor ("old" reproduces the draft without it).
  ENZYMES  the draft's teacher applies tanh to its output before pooling, which squeezes its
           logits into [-1, 1]; the new teachers have a linear output layer.

Students are the paper's verifiable MLPs: NodeMLP on PPI's 50 features, and ENZYMES'
pool-first MLP (trained here on the mean-pooled features, which is the same function).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch_geometric.datasets import PPI
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, GCNConv, GPSConv, global_mean_pool

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import GCN, MLP, GCNNoOutAct, GINNoOutAct, NodeGCN, NodeMLP

from train_kd import GPS, SIGNTeacher, sign_bank
from train_node_task import set_seed

SEED = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- teachers

class PPIGAT(nn.Module):
    """Velickovic et al.'s inductive PPI GAT: three layers, heads (4, 4, 6), skip connections."""

    def __init__(self, in_ch, out_ch, hidden=256, **_):
        super().__init__()
        self.convs = nn.ModuleList([GATConv(in_ch, hidden, heads=4), GATConv(4 * hidden, hidden, heads=4),
                                    GATConv(4 * hidden, out_ch, heads=6, concat=False)])
        self.skips = nn.ModuleList([nn.Linear(in_ch, 4 * hidden), nn.Linear(4 * hidden, 4 * hidden),
                                    nn.Linear(4 * hidden, out_ch)])

    def forward(self, x, ei, batch=None):
        for k, (conv, skip) in enumerate(zip(self.convs, self.skips)):
            x = conv(x, ei) + skip(x)
            if k < 2:
                x = F.elu(x)
        return x


class GraphGPS(nn.Module):
    """Graph-level graph transformer: GPS layers with per-graph attention, then mean pooling."""

    def __init__(self, in_ch, out_ch, hidden=64, layers=3, heads=4, dropout=0.2, **_):
        super().__init__()
        self.body = GPS(in_ch, hidden, out_ch, layers, heads, dropout)

    def forward(self, x, ei, batch):
        return global_mean_pool(self.body(x, ei, batch), batch)


# --------------------------------------------------------------------------- tasks

def load_ppi(root):
    return {s: list(PPI(root, split=s)) for s in ("train", "val", "test")}


def load_enzymes(root):
    from train import load_enzymes as load
    train, val, _, _ = load(SEED, root)
    return {"train": train, "val": val}


def micro_f1(out, y):
    return f1_score(y.cpu().numpy(), (out > 0).cpu().numpy(), average="micro", zero_division=0)


def accuracy(out, y):
    return (out.argmax(-1) == y).float().mean().item()


def kd_multilabel(s, t, temp):
    """Per-label binary KL(teacher || student) at temperature T, up to a constant."""
    return F.binary_cross_entropy_with_logits(s / temp, torch.sigmoid(t / temp))


def kd_multiclass(s, t, temp):
    return F.kl_div(F.log_softmax(s / temp, -1), F.softmax(t / temp, -1), reduction="batchmean")


PPI_LOOP = {"lr": 0.005, "weight_decay": 0.0, "max_epochs": 2000, "eval_freq": 5, "patience": 50,
            "batch_size": 2, "select": "loss"}
ENZ_LOOP = {"lr": 0.003, "weight_decay": 0.0, "max_epochs": 20000, "eval_freq": 100, "patience": 10,
            "batch_size": 256, "select": "loss"}
ENZ_NEW_LOOP = {**ENZ_LOOP, "lr": 0.001, "max_epochs": 2000, "eval_freq": 5, "patience": 40,
                "batch_size": 32, "select": "metric"}

TASKS = {
    "ppi": {
        "load": load_ppi, "graph_level": False, "out": 121, "loop": PPI_LOOP,
        "sup": F.binary_cross_entropy_with_logits, "kd": kd_multilabel, "metric": micro_f1,
        "student": lambda d, out, hidden, dropout, **_: NodeMLP(d, hidden, out, 2, "relu", dropout),
        "paper_kd": {"lam": 0.5, "temp": 4.0, "hidden": 512, "dropout": 0.0},
        "grid": {"lam": [0.0, 0.2, 0.5, 0.8], "temp": [1.0, 2.0, 4.0],
                 "hidden": [512, 1024, 2048], "dropout": [0.0, 0.2]},
        "teachers": {
            "gcn_paper": {"build": lambda d, o: NodeGCN(d, 256, o, 3, 1, act="relu", dropout=0.0), **PPI_LOOP},
            "sign_paper": {"build": lambda d, o: SIGNTeacher(d, 512, o, 0.0), "pst": (4, 4, 3), **PPI_LOOP},
            "gat": {"build": lambda d, o: PPIGAT(d, o), **PPI_LOOP, "select": "metric"},
            "gps": {"build": lambda d, o: GPS(d, 256, o, 3, 4, 0.1), **PPI_LOOP, "select": "metric"},
        },
    },
    "enzymes": {
        "load": load_enzymes, "graph_level": True, "out": 6, "loop": ENZ_LOOP,
        "sup": F.cross_entropy, "kd": kd_multiclass, "metric": accuracy,
        "student": lambda d, out, hidden, layers, **_: MLP(d, hidden, out, layers),
        "paper_kd": {"lam": 0.5, "temp": 4.0, "hidden": 256, "layers": 4},
        "grid": {"lam": [0.0, 0.2, 0.5, 0.8], "temp": [1.0, 2.0, 4.0, 8.0],
                 "hidden": [128, 256, 512], "layers": [2, 4]},
        "teachers": {
            # The draft's teacher: tanh on the output layer, before pooling.
            "gcn_paper": {"build": lambda d, o: GCN(d, 128, o, 4, 1, act="tanh"), **ENZ_LOOP},
            "gcn": {"build": lambda d, o: GCNNoOutAct(d, 128, o, 4, 1, act="tanh"), **ENZ_LOOP},
            "gin": {"build": lambda d, o: GINNoOutAct(d, 128, o, 3, 1, act="relu"), **ENZ_NEW_LOOP},
            "gps": {"build": lambda d, o: GraphGPS(d, o), **ENZ_NEW_LOOP},
        },
    },
}


# --------------------------------------------------------------------------- training

class GraphBatches:
    """PyG mini-batches of whole graphs, for the GNN teachers."""

    def __init__(self, graphs):
        self.graphs = graphs

    def __call__(self, size, gen=None):
        loader = DataLoader(self.graphs, batch_size=size, shuffle=gen is not None, generator=gen)
        return (b.to(DEVICE) for b in loader)


class TensorBatches:
    """Edge-free student inputs kept on the device; a batch concatenates a few graphs' rows."""

    def __init__(self, graphs, logits=None):
        self.x = [d.x.to(DEVICE) for d in graphs]
        self.y = [d.y.to(DEVICE) for d in graphs]
        self.t = None if logits is None else [t.to(DEVICE) for t in logits]

    def __call__(self, size, gen=None):
        n = len(self.x)
        order = torch.randperm(n, generator=gen).tolist() if gen is not None else list(range(n))
        for i in range(0, n, size):
            idx = order[i: i + size]
            yield SimpleNamespace(x=torch.cat([self.x[j] for j in idx]), y=torch.cat([self.y[j] for j in idx]),
                                  t=None if self.t is None else torch.cat([self.t[j] for j in idx]))


def train_model(model, task, loop, train, val, forward, kd=None):
    """Mini-batch training on `train`, early stopped on `val` (both batch sources).

    forward(model, batch) -> outputs aligned with batch.y. kd = (lam, temp) adds the KD
    term against each batch's cached teacher outputs batch.t.
    """
    opt = torch.optim.Adam(model.parameters(), lr=loop["lr"], weight_decay=loop["weight_decay"])
    gen = torch.Generator().manual_seed(SEED)
    best, best_state, bad = None, deepcopy(model.state_dict()), 0
    for epoch in range(1, loop["max_epochs"] + 1):
        model.train()
        for batch in train(loop["batch_size"], gen):
            opt.zero_grad()
            out = forward(model, batch)
            loss = task["sup"](out, batch.y)
            if kd is not None:
                lam, temp = kd
                loss = lam * loss + (1 - lam) * temp ** 2 * task["kd"](out, batch.t, temp)
            loss.backward()
            opt.step()
        if epoch % loop["eval_freq"]:
            continue
        val_loss, val_metric = evaluate(model, task, val, forward)
        score = val_loss if loop["select"] == "loss" else -val_metric
        if best is None or score < best:
            best, best_state, bad = score, deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= loop["patience"]:
                break
    model.load_state_dict(best_state)
    return model.eval(), epoch


@torch.no_grad()
def predict(model, source, forward):
    """Outputs per graph, in order."""
    model.eval()
    return [forward(model, b).cpu() for b in source(1)]


def evaluate(model, task, source, forward):
    out = torch.cat(predict(model, source, forward))
    y = torch.cat([b.y.cpu() for b in source(1)])
    return task["sup"](out, y).item(), task["metric"](out, y)


def gnn_forward(model, b):
    return model(b.x, b.edge_index, b.batch)


def teacher_logits(task_name, name, splits, cache: Path):
    path = cache / task_name / "teachers" / name
    if (path / "logits.pt").exists():
        return torch.load(path / "logits.pt"), json.loads((path / "results.json").read_text())
    task, spec = TASKS[task_name], TASKS[task_name]["teachers"][name]
    if "pst" in spec:
        splits = {k: [d.clone() for d in v] for k, v in splits.items()}
        for graphs in splits.values():
            for d in graphs:
                d.x = sign_bank(d.x, d.edge_index, spec["pst"])
    t0 = time.time()
    src = {k: GraphBatches(v) for k, v in splits.items()}
    set_seed(SEED)
    model = spec["build"](splits["train"][0].x.shape[1], task["out"]).to(DEVICE)
    model, epochs = train_model(model, task, spec, src["train"], src["val"], gnn_forward)
    logits = predict(model, src["train"], gnn_forward)
    res = {"teacher": name, "epochs": epochs, "seconds": time.time() - t0}
    for k in splits:
        res[f"{k}_loss"], res[f"{k}_metric"] = evaluate(model, task, src[k], gnn_forward)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(logits, path / "logits.pt")
    (path / "results.json").write_text(json.dumps(res, indent=2))
    print(f"  teacher {task_name}/{name}: val {res['val_metric']:.4f} ({res['seconds']:.0f}s)", flush=True)
    return logits, res


def student_sources(task, splits, logits):
    """Student inputs per split; an ENZYMES graph becomes its mean-pooled feature row."""
    def rows(d):
        return d.x.mean(0, keepdim=True) if task["graph_level"] else d.x
    return {k: TensorBatches([SimpleNamespace(x=rows(d), y=d.y) for d in graphs],
                             logits if k == "train" else None)
            for k, graphs in splits.items()}


def student_forward(task):
    """ENZYMES' pool-first MLP applied to rows that are already pooled."""
    return (lambda m, b: m.net(b.x)) if task["graph_level"] else (lambda m, b: m(b.x))


def fit_student(task, splits, logits, lam, temp, **arch):
    src = student_sources(task, splits, logits)
    set_seed(SEED)
    model = task["student"](src["train"].x[0].shape[1], task["out"], **arch).to(DEVICE)
    fwd = student_forward(task)
    model, epochs = train_model(model, task, task["loop"], src["train"], src["val"], fwd,
                                None if logits is None else (lam, temp))
    res = {"epochs": epochs, "params": sum(p.numel() for p in model.parameters())}
    for k in src:
        res[f"{k}_loss"], res[f"{k}_metric"] = evaluate(model, task, src[k], fwd)
    return model.cpu(), res


# --------------------------------------------------------------------------- driver

def tag(r):
    return "_".join([r["teacher"], *(f"{k}{r[k]}" for k in ("lam", "temp", "hidden", "dropout", "layers", "old")
                                     if k in r)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--teachers", nargs="+")
    parser.add_argument("--stage", choices=["teachers", "sweep", "export"], default="sweep")
    parser.add_argument("--top", type=int, default=3)
    args = parser.parse_args()
    task = TASKS[args.task]
    out = Path(args.out_dir)
    splits = task["load"](args.root)
    teachers = args.teachers or list(task["teachers"])
    for name in teachers:
        teacher_logits(args.task, name, splits, out)
    if args.stage == "teachers":
        return

    path = out / args.task / "sweep.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    done = {tag(r) for r in rows}
    configs = [dict(zip(task["grid"], v)) for v in itertools.product(*task["grid"].values())]
    arch_keys = [k for k in task["grid"] if k not in ("lam", "temp")]
    jobs = [({"teacher": "gcn_paper", **task["paper_kd"], "old": True})]
    jobs += [{"teacher": t, **c} for t in teachers for c in configs]
    jobs += [{"teacher": "none", "lam": 1.0, "temp": 1.0, **dict(zip(arch_keys, v))}
             for v in itertools.product(*(task["grid"][k] for k in arch_keys))]
    t0 = time.time()
    for i, job in enumerate(jobs):
        if tag(job) in done:
            continue
        logits = None if job["teacher"] == "none" else teacher_logits(args.task, job["teacher"], splits, out)[0]
        kd_task = task
        if job.get("old") and args.task == "ppi":
            # The draft's PPI KD term had no T^2 factor.
            kd_task = {**task, "kd": lambda s, t, T: kd_multilabel(s, t, T) / T ** 2}
        cfg = {k: v for k, v in job.items() if k not in ("teacher", "old")}
        _, res = fit_student(kd_task, splits, logits, **cfg)
        rows.append({**job, **res})
        if i % 10 == 0 or i == len(jobs) - 1:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rows, indent=1))
            print(f"  {args.task} {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s) best val "
                  f"{max(r['val_metric'] for r in rows):.4f}", flush=True)
    path.write_text(json.dumps(rows, indent=1))
    if args.stage == "export":
        export_top(args.task, splits, rows, out, args.top)


def export_top(task_name, splits, rows, out: Path, top: int):
    """Retrain the best KD students by validation metric and write the draft's export files."""
    task = TASKS[task_name]
    rows = sorted((r for r in rows if r["teacher"] != "none" and not r.get("old")),
                  key=lambda r: (-r["val_metric"], r["val_loss"]))
    for rank, r in enumerate(rows[:top], 1):
        logits = teacher_logits(task_name, r["teacher"], splits, out)[0]
        cfg = {k: v for k, v in r.items() if k in task["grid"]}
        model, res = fit_student(task, splits, logits, **cfg)
        if abs(res["val_metric"] - r["val_metric"]) > 1e-3:
            print(f"  warning: retrained val {res['val_metric']:.4f} vs sweep {r['val_metric']:.4f}")
        d = out / task_name / "students" / f"top{rank}"
        d.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), d / "model.pt")
        name = f"mlp_kd_top{rank}"
        if task["graph_level"]:
            from export import export_data, export_model
            export_model(name, model, str(d))
            export_data(name, model, splits["val"], str(d))
        else:
            from train_ppi import export_node_model
            export_node_model(name, model, str(d), model.net[0].in_features)
            g = splits["val"][0]
            with torch.no_grad():
                logits_g = model(g.x)
            hdr = ["input", "output", "output_label", "target_label", "edge_index", "edge_weight"]
            row = [g.x.tolist(), logits_g.tolist(), (logits_g > 0).int().tolist(),
                   g.y.int().tolist(), g.edge_index.tolist(), []]
            (d / "data_export.json").write_text(json.dumps([hdr, row]))
        (d / "results.json").write_text(json.dumps({**r, "tag": tag(r), "retrained": res}, indent=2))
        print(f"  export {task_name} top{rank}: {tag(r)} val {r['val_metric']:.4f}", flush=True)


if __name__ == "__main__":
    main()
