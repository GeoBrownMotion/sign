"""GLNN-faithful MLP and MLP-KD on the multi-graph tasks: ENZYMES, MalNet-Tiny, IEEE24,
IEEE118 (graph-level) and PPI (node-level, multi-label).

Every training sample is labelled and test graphs are unseen, so GLNN's soft labels on
unlabelled nodes do not exist here. Two inductive settings:
  inductive      soft targets on the training graphs only (plain GLNN);
  inductive_aug  plus teacher-labelled perturbed copies of the training graphs (feature noise,
                 DropNode, DropEdge; glnn_kd.AUGMENTS): a bank of 20 copies per graph, 4 drawn
                 per graph each epoch. This is our extension, not part of GLNN.
The search is glnn_run's: the same 40 optimizer configs train the MLP and each teacher's
student (lam = 0, T = 1), then each teacher's best config is refined over lam x T.

Usage:
    python glnn_graph.py --task enzymes --root DATA --out_dir OUT [--stage export]
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch_geometric.data import Data

import glnn_kd as G
from glnn_run import key, ranked
from train_kd_multigraph import GraphBatches, gnn_forward, predict, train_model

MODES = ("inductive", "inductive_aug")
BANK, DRAW = 20, 4

accuracy = lambda out, y: (out.argmax(-1) == y).float().mean().item()
macro_f1 = lambda out, y: f1_score(y.cpu().numpy(), out.argmax(-1).cpu().numpy(), average="macro")
micro_f1 = lambda out, y: f1_score(y.cpu().numpy(), (out > 0).cpu().numpy(), average="micro", zero_division=0)


@dataclass
class GraphTask:
    splits: dict                      # split name -> list of Data (features already standardised)
    graph_level: bool
    out: int
    teachers: dict                    # name -> {"build": fn(d, out), loop keys of train_model}
    export: Callable                  # (plain student, dir, name, task) -> float
    hidden: int
    layers: int
    act: str
    metric: Callable
    report: dict = field(default_factory=dict)   # extra metrics recorded per eval split
    multilabel: bool = False
    widths: tuple = (1, 2, 4)
    batch_size: int = 512
    refeaturize: Optional[Callable] = None       # recompute x after structural augmentation
    space: dict = field(default_factory=lambda: dict(G.SEARCH))


# --------------------------------------------------------------------------- tasks

def teacher_task(task: GraphTask) -> dict:
    """The dict train_kd_multigraph.train_model expects."""
    sup = F.binary_cross_entropy_with_logits if task.multilabel else F.cross_entropy
    return {"sup": sup, "metric": task.metric}


def enzymes(root: str, out: Path) -> GraphTask:
    from export import export_data, export_model
    from train_graph_task import as_pool_first_mlp
    from train_kd_multigraph import TASKS, load_enzymes

    spec = TASKS["enzymes"]["teachers"]
    def export(plain, d, name, task):
        mlp = as_pool_first_mlp(plain, plain.net[0].in_features, plain.net[0].out_features, task.out, task.layers)
        export_model(name, mlp, str(d))
        return export_data(name, mlp, task.splits["val"], str(d))
    return GraphTask(splits=load_enzymes(root), graph_level=True, out=6,
                     teachers={k: spec[k] for k in ("gcn", "gps")}, export=export,
                     hidden=256, layers=4, act="tanh", metric=accuracy)


def graph_task(name: str):
    def load(root: str, out: Path) -> GraphTask:
        import train_graph_task as T
        from export import export_model
        from models import GCNNoOutAct

        cache = out / "splits.pt"  # reading the raw files takes tens of minutes for PowerGraph
        if cache.exists():
            splits = torch.load(cache)
        else:
            splits = T.LOADERS[name](root)
            out.mkdir(parents=True, exist_ok=True)
            torch.save(splits, cache)
        mean, std = T.standardize(splits)
        cfg = T.CONFIGS[name]
        out_ch = int(max(int(d.y.max()) for v in splits.values() for d in v)) + 1
        prev = out.parent.parent / "prev" / name
        eval_idx = json.loads((prev / "eval_indices.json").read_text())
        g, gt = cfg["gcn"], cfg["gcn_train"]
        teachers = {"gcn": {"build": lambda d, o: GCNNoOutAct(d, g["hidden"], o, g["conv"], g["lin"], act="tanh"),
                            "lr": gt["lr"], "weight_decay": gt["weight_decay"], "max_epochs": gt["max_epochs"],
                            "eval_freq": gt["eval_freq"], "patience": gt["patience"],
                            "batch_size": gt["batch_size"], "select": "loss"}}

        def export(plain, d, name_, task):
            d.mkdir(parents=True, exist_ok=True)
            mlp = T.as_pool_first_mlp(plain, plain.net[0].in_features, plain.net[0].out_features, task.out, task.layers)
            export_model(name_, mlp, str(d))
            graphs = [task.splits["val"][i] for i in eval_idx]
            x = torch.stack([gr.x.mean(0) for gr in graphs])
            with torch.no_grad():
                logits = plain(x)
            T.write_data_export(d / "data_export.json", graphs, logits)
            return float((logits.argmax(-1) == torch.cat([gr.y for gr in graphs])).float().mean())

        refeat = None
        if name == "malnet":
            from torch_geometric.transforms import LocalDegreeProfile
            ldp = LocalDegreeProfile()
            def refeat(x, ei):
                data = ldp(Data(edge_index=ei, num_nodes=len(x)))
                return (torch.log1p(torch.nan_to_num(data.x.float())) - mean) / std
        power = name.startswith("ieee")
        space = dict(G.SEARCH, class_weight=[False, True]) if power else dict(G.SEARCH)
        return GraphTask(splits=splits, graph_level=True, out=out_ch, teachers=teachers, export=export,
                         hidden=cfg["mlp"]["hidden"], layers=cfg["mlp"]["layers"], act="tanh",
                         metric=macro_f1 if power else accuracy,
                         report={"acc": accuracy} if power else {}, refeaturize=refeat, space=space)
    return load


def ppi(root: str, out: Path) -> GraphTask:
    from train_kd_multigraph import TASKS, load_ppi
    from train_ppi import export_node_model

    spec = TASKS["ppi"]["teachers"]
    def export(plain, d, name, task):
        d.mkdir(parents=True, exist_ok=True)
        export_node_model(name, plain, str(d), plain.net[0].in_features)
        g = task.splits["val"][0]
        with torch.no_grad():
            logits = plain(g.x)
        hdr = ["input", "output", "output_label", "target_label", "edge_index", "edge_weight"]
        row = [g.x.tolist(), logits.tolist(), (logits > 0).int().tolist(), g.y.int().tolist(),
               g.edge_index.tolist(), []]
        (d / "data_export.json").write_text(json.dumps([hdr, row]))
        return micro_f1(logits, g.y)
    return GraphTask(splits=load_ppi(root), graph_level=False, out=121,
                     teachers={k: spec[k] for k in ("gat", "gps")}, export=export,
                     hidden=512, layers=2, act="relu", metric=micro_f1, multilabel=True, batch_size=4096)


TASKS = {"enzymes": enzymes, "malnet": graph_task("malnet"), "ieee24": graph_task("ieee24"),
         "ieee118": graph_task("ieee118"), "ppi": ppi}


# --------------------------------------------------------------------------- teachers and inputs

def rows_of(task: GraphTask, x: torch.Tensor) -> torch.Tensor:
    """Student input rows of one graph: its mean-pooled features, or its nodes."""
    return x.mean(0, keepdim=True) if task.graph_level else x


def stack(task: GraphTask, graphs):
    x = torch.cat([rows_of(task, d.x) for d in graphs])
    y = torch.cat([d.y.view(1, -1) if task.graph_level else d.y for d in graphs])
    return x, (y.view(-1) if task.graph_level else y.float())


def teacher_model(task: GraphTask, name: str, cache: Path):
    spec = task.teachers[name]
    path = cache / f"{name}.pt"
    d = task.splits["train"][0].x.shape[1]
    G.set_seed()
    model = spec["build"](d, task.out).to(G.DEVICE)
    if path.exists():
        model.load_state_dict(torch.load(path, map_location=G.DEVICE))
        return model.eval()
    t0 = time.time()
    model, epochs = train_model(model, teacher_task(task), spec, GraphBatches(task.splits["train"]),
                                GraphBatches(task.splits["val"]), gnn_forward)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    res = {k: task.metric(torch.cat(predict(model, GraphBatches(v), gnn_forward)), stack(task, v)[1])
           for k, v in task.splits.items()}
    (cache / f"{name}.json").write_text(json.dumps({**res, "epochs": epochs, "seconds": time.time() - t0}))
    print(f"  teacher {name}: {res} ({time.time() - t0:.0f}s)", flush=True)
    return model.eval()


def outputs_batch(task: GraphTask) -> int:
    """PPI graphs are large enough that GPS attention over a batch of them fills the GPU."""
    return 64 if task.graph_level else 1


@torch.no_grad()
def teacher_outputs(model, graphs, size=64):
    model.eval()
    return torch.cat([gnn_forward(model, b).cpu() for b in GraphBatches(graphs)(size)])


def copies(task: GraphTask, cache: Path):
    """BANK perturbed copies of every training graph, fixed by the seed."""
    path = cache / "aug_graphs.pt"
    if path.exists():
        return torch.load(path)
    std = torch.cat([d.x for d in task.splits["train"]]).std(0)
    out = []
    for i, d in enumerate(task.splits["train"]):
        for c in range(BANK):
            kind, scale = G.AUGMENTS[c % len(G.AUGMENTS)]
            gen = torch.Generator().manual_seed(G.SEED * 100003 + i * BANK + c)
            x, ei, keep = G.augment(d.x, d.edge_index, kind, scale, std, gen)
            y = d.y if task.graph_level or keep is None else d.y[keep]
            if task.refeaturize is not None and kind != "noise":
                x = task.refeaturize(x, ei)
            out.append(Data(x=x, edge_index=ei, y=y))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return out


class AugSoft:
    """Per epoch: the real training graphs plus DRAW random bank copies per graph."""

    def __init__(self, task, real, bank_graphs, bank_logits):
        self.real = real
        self.x = [rows_of(task, g.x).to(G.DEVICE) for g in bank_graphs]
        sizes = [len(r) for r in self.x]
        z = bank_logits.to(G.DEVICE)
        offs = np.concatenate([[0], np.cumsum(sizes)])
        self.z = [z[offs[k]:offs[k + 1]] for k in range(len(sizes))]
        self.n = len(bank_graphs) // BANK

    def __call__(self, epoch):
        gen = torch.Generator().manual_seed(G.SEED + epoch)
        pick = torch.stack([torch.randperm(BANK, generator=gen)[:DRAW] for _ in range(self.n)])
        ids = (torch.arange(self.n)[:, None] * BANK + pick).view(-1).tolist()
        x = torch.cat([self.real[0]] + [self.x[k] for k in ids])
        z = torch.cat([self.real[1]] + [self.z[k] for k in ids])
        return x, z


# --------------------------------------------------------------------------- sweep and export

def prepare(task: GraphTask, mode: str, out: Path):
    data = {k: tuple(t.to(G.DEVICE) for t in stack(task, v)) for k, v in task.splits.items()}
    softs = {}
    for name in task.teachers:
        model = teacher_model(task, name, out / "teachers")
        # Cached: GNN scatter sums are not bit-exact on GPU, and export must refit on the
        # very targets the sweep used.
        tpath = out / "teachers" / f"{name}_train_logits.pt"
        if not tpath.exists():
            torch.save(teacher_outputs(model, task.splits["train"], outputs_batch(task)), tpath)
        z = torch.load(tpath).to(G.DEVICE)
        real = (data["train"][0], z)
        if mode == "inductive_aug":
            bank = copies(task, out / "teachers")
            zpath = out / "teachers" / f"{name}_aug_logits.pt"
            if not zpath.exists():
                torch.save(teacher_outputs(model, bank, outputs_batch(task)), zpath)
            softs[name] = AugSoft(task, real, bank, torch.load(zpath))
        else:
            softs[name] = real
        del model
    return data, softs


def train_one(task: GraphTask, data, job, soft):
    cw = None
    if job.get("class_weight"):
        counts = torch.bincount(data["train"][1], minlength=task.out).float()
        cw = (counts.sum() / (task.out * counts.clamp(min=1))).to(G.DEVICE)
    prob = G.Problem(*data["train"], *data["val"], task.metric, soft=soft,
                     multilabel=task.multilabel, class_weight=cw)
    G.set_seed()
    model = G.Student(data["train"][0].shape[1], task.hidden * job["width"], task.out, task.layers,
                      task.act, job["dropout"], job["norm"])
    return G.fit(model, prob, job["lam"], job["temp"], job["lr"], job["weight_decay"], task.batch_size)


def evaluate(task, model, data) -> dict:
    res = {}
    for k, (x, y) in data.items():
        if k == "train":
            continue
        o = G.predict(model, x)
        res[k] = task.metric(o, y)
        res.update({f"{k}_{m}": fn(o, y) for m, fn in task.report.items()})
    o = G.predict(model, data["val"][0])
    res["val_loss"] = G.hard_loss(o, data["val"][1], task.multilabel).item()
    return res


def gkey(r):
    return key(r) + ("|cw" if r.get("class_weight") else "")


def sweep(task: GraphTask, mode: str, out: Path, n_configs: int):
    data, softs = prepare(task, mode, out)
    path = out / mode / "sweep.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    other = out / "inductive" / "sweep.json"
    if mode == "inductive_aug" and not rows and other.exists():  # the MLP does not depend on the mode
        rows = [r for r in json.loads(other.read_text()) if r["kind"] == "mlp"]
    done = {gkey(r) for r in rows}
    configs = G.sample_configs(n_configs, list(task.widths), space=task.space)
    jobs = [{"kind": "mlp", "teacher": "none", "lam": 1.0, "temp": 1.0, **c} for c in configs]
    jobs += [{"kind": "kd", "teacher": t, "lam": 0.0, "temp": 1.0, **c} for t in task.teachers for c in configs]
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def run(jobs):
        for job in jobs:
            if gkey(job) in done:
                continue
            model, info = train_one(task, data, job, softs.get(job["teacher"]))
            rows.append({**job, **info, **evaluate(task, model, data)})
            done.add(gkey(job))
            if len(rows) % 20 == 0:
                path.write_text(json.dumps(rows, indent=1))
                best = lambda k: max((r["val"] for r in rows if r["kind"] == k), default=float("nan"))
                print(f"  {mode} {len(rows)} rows ({time.time() - t0:.0f}s) best val mlp "
                      f"{best('mlp'):.4f} kd {best('kd'):.4f}", flush=True)

    run(jobs)
    refine = []
    for t in task.teachers:
        best = max((r for r in rows if r["teacher"] == t and r["lam"] == 0.0 and r["temp"] == 1.0),
                   key=lambda r: (r["val"], -r["val_loss"]))
        refine += [{**{k: best[k] for k in task.space}, "kind": "kd", "teacher": t, "lam": lam, "temp": temp}
                   for lam in G.REFINE["lam"] for temp in G.REFINE["temp"]]
    run(refine)
    path.write_text(json.dumps(rows, indent=1))


def export(task: GraphTask, mode: str, out: Path, top: int):
    rows = json.loads((out / mode / "sweep.json").read_text())
    data, softs = prepare(task, mode, out)
    picks = [("mlp", ranked(rows, "mlp")[0])] + [(f"kd_top{i}", r) for i, r in enumerate(ranked(rows, "kd")[:top], 1)]
    for name, r in picks:
        model, _ = train_one(task, data, r, softs.get(r["teacher"]))
        res = evaluate(task, model, data)
        if abs(res["val"] - r["val"]) > 1e-6:
            print(f"  warning: {name} refit val {res['val']:.4f} vs sweep {r['val']:.4f}", flush=True)
        plain = model.plain("graph" if task.graph_level else "node").cpu()
        x = data["val"][0].cpu()
        with torch.no_grad():
            gap = (plain(x) - model.cpu()(x)).abs().max().item()
        assert gap < 1e-4, gap
        d = out / mode / "students" / name
        d.mkdir(parents=True, exist_ok=True)
        torch.save(plain.state_dict(), d / "model.pt")
        acc = task.export(plain, d, f"glnn_{mode}_{name}", task)
        (d / "results.json").write_text(json.dumps({**r, "refit": res, "export_metric": acc, "fold_gap": gap}, indent=2))
        print(f"  export {mode} {name}: {gkey(r)} val {r['val']:.4f} "
              + " ".join(f"{k} {v:.4f}" for k, v in r.items() if k.startswith("test")), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--stage", choices=["sweep", "export"], default="sweep")
    parser.add_argument("--configs", type=int, default=40)
    parser.add_argument("--top", type=int, default=3)
    args = parser.parse_args()
    out = Path(args.out_dir) / args.task
    task = TASKS[args.task](args.root, out)
    for mode in args.modes:
        (sweep if args.stage == "sweep" else export)(task, mode, out, args.configs if args.stage == "sweep" else args.top)


if __name__ == "__main__":
    main()
