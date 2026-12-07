"""GLNN-faithful MLP and MLP-KD on our datasets, with one search budget shared by both.

For every task and mode the same 40 optimizer configs (glnn_kd.sample_configs) train
  mlp   the plain MLP (labels only), and
  kd    one student per teacher at GLNN's default lam = 0, T = 1;
then the best KD config of each teacher is refined over lam x T. Rows land in
<out>/<task>/<mode>/sweep.json; `--stage export` refits the best MLP and the top KD students,
folds BatchNorm and writes the CORA JSON the MATLAB drivers read.

Usage:
    python glnn_run.py --task citeseer --root DATA --out_dir OUT --modes transductive inductive
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

import glnn_kd as G

MODES = ("transductive", "inductive")


@dataclass
class NodeTask:
    """A transductive node task. x feeds the student; teachers(obs) -> n x C logits."""
    x: torch.Tensor
    y: torch.Tensor
    train: torch.Tensor
    val: torch.Tensor
    test: torch.Tensor
    teachers: dict
    export: Callable
    hidden: int
    layers: int
    act: str = "relu"
    widths: tuple = (1, 2, 4)
    batch_size: int = 512
    max_epoch: int = G.LOOP["max_epoch"]
    patience: int = G.LOOP["patience"]
    multilabel: bool = False
    metric: Callable = field(default=lambda out, y: (out.argmax(-1) == y).float().mean().item())


# --------------------------------------------------------------------------- tasks

def citeseer(root: str, out: Path) -> NodeTask:
    from train_kd import TEACHERS, load_citeseer, train_teacher
    from train_pca_fair_kd import export_node_mlp

    data = load_citeseer(root)
    idx = lambda m: torch.nonzero(m).view(-1)

    def teacher(name):
        return lambda obs: train_teacher(TEACHERS[name], data, "transductive", views=(obs, obs))
    names = ("sign_raw", "gat_raw", "gcn_raw", "sage_raw", "gcnii_raw")
    return NodeTask(x=data.x, y=data.y, train=idx(data.train_mask), val=idx(data.val_mask),
                    test=idx(data.test_mask), teachers={n: teacher(n) for n in names},
                    export=lambda model, d, name: export_node_mlp(model, data, name, str(d)),
                    hidden=64, layers=2)


def cache_sign_bank():
    """train_teacher builds the SIGN bank once per graph view; on a dense graph that repeats
    minutes of sparse products, so memoise it on the view's nodes, edges and branches."""
    import train_kd
    if getattr(train_kd.sign_bank, "cached", False):
        return
    plain, memo = train_kd.sign_bank, {}

    def sign_bank(x, ei, pst):
        k = (tuple(x.shape), ei.shape[1], tuple(pst), float(x.double().sum()), int(ei.sum()))
        if k not in memo:
            memo[k] = plain(x, ei, pst)
        return memo[k]
    sign_bank.cached = True
    train_kd.sign_bank = sign_bank


def mgtab(root: str, out: Path) -> NodeTask:
    """The paper's PCA-32 student features; teachers read the standardised raw 788 features.
    The SIGN teacher keeps only adjacency powers: on this dense graph the PPR and triangle
    operators take tens of minutes per graph view, and the teacher need not be verifiable."""
    from train_kd import PLANETOID_LOOP, train_teacher
    from train_node_task import apply_pca, load_mgtab
    from train_pca_fair_kd import export_node_mlp

    data = load_mgtab(root)
    tr = data.train_mask
    data.x_raw = (data.x - data.x[tr].mean(0)) / data.x[tr].std(0).clamp(min=1e-6)
    apply_pca(data)
    idx = lambda m: torch.nonzero(m).view(-1)
    specs = {
        "sign_raw": {"arch": "sign", "pst": (4, 0, 0), "hidden": 256, "dropout": 0.5},
        "gcn_raw": {"arch": "gcn", "hidden": 256, "dropout": 0.5},
        "sage_raw": {"arch": "sage", "hidden": 256, "dropout": 0.5},
        "gat_raw": {"arch": "gat", "hidden": 64, "heads": 8, "dropout": 0.6, "lr": 0.005},
    }
    specs = {k: {"input": "raw", **PLANETOID_LOOP, **v} for k, v in specs.items()}
    cache_sign_bank()

    def teacher(name):
        return lambda obs: train_teacher(specs[name], data, "transductive", views=(obs, obs))
    return NodeTask(x=data.x, y=data.y, train=idx(tr), val=idx(data.val_mask), test=idx(data.test_mask),
                    teachers={n: teacher(n) for n in specs},
                    export=lambda model, d, name: export_node_mlp(model, data, name, str(d)),
                    hidden=64, layers=2)


def products(root: str, out: Path) -> NodeTask:
    """Raw 100-dim student features (the paper's MLP input) and the best SIGN as teacher.

    Inductive: the teacher's branch bank is rebuilt on the graph without the held-out nodes."""
    import numpy as np
    from scipy.io import savemat

    import train_products as P
    from train_citeseer_pca import export_model

    x, y, ei, split = P.load_products(root)
    n, d = x.shape
    names = P.branch_names(2, 2)  # SIGN(2,2,0), best on validation (sign_sweep.json)
    eval_nodes = json.loads((out / "eval_nodes.json").read_text())  # the paper's 235 nodes

    def teacher(obs: torch.Tensor):
        obs_np = obs.numpy()
        full = len(obs_np) == n
        pos = np.full(n, -1)
        pos[obs_np] = np.arange(len(obs_np))
        if full:
            sub_ei = ei
        else:
            keep = pos[ei[0]] >= 0
            keep &= pos[ei[1]] >= 0
            sub_ei = pos[ei[:, keep]]
        A_hat, T = P.build_operators(sub_ei, len(obs_np))
        bank = P.load_bank(x[obs_np], A_hat, T, out / f"bank_{'full' if full else 'observed'}")
        X = {k: P.stacked(bank, names, pos[split[k]]) for k in ("train", "val")}
        Y = {k: torch.from_numpy(y[split[k]]).long() for k in ("train", "val")}
        P.set_seed()
        net = P.fit(P.NodeMLP(len(names) * d, P.HIDDEN, int(y.max()) + 1, P.LAYERS, "relu", P.DROPOUT)
                    .to(P.DEVICE), X, Y)
        logits = torch.full((n, int(y.max()) + 1), float("nan"))
        for i in range(0, len(obs_np), 200000):
            logits[obs_np[i:i + 200000]] = P.predict(net, P.stacked(bank, names, np.arange(i, min(i + 200000, len(obs_np)))))
        acc = lambda k: (logits[split[k]].argmax(-1).numpy() == y[split[k]]).mean()
        test = split["test"][pos[split["test"]] >= 0]
        return logits, {"val_acc": float(acc("val")),
                        "test_acc": float((logits[test].argmax(-1).numpy() == y[test]).mean())}

    def export(model, d_out: Path, name):
        """CORA JSON plus the x0-only node bundle that run_products_verification reads."""
        d_out.mkdir(parents=True, exist_ok=True)
        export_model(name, model, str(d_out))
        path = d_out / "model_export.json"
        obj = json.loads(path.read_text())
        obj["metadata"] = {"backend_format": "cora-json-v1", "model_family": "mlp", "task_level": "node",
                           "uses_edge_features": False, "feature_dim": d}
        path.write_text(json.dumps(obj))
        W1 = P.first_layer(model)
        rng = np.random.default_rng(P.SEED)
        s = {"phi_diag": [], "z0": [], "radius": [], "dz": [], "support": []}
        for node in eval_nodes:
            Phi = np.zeros((1, n))
            Phi[0, node] = 1.0
            radius, dz, support = P.node_problem(W1, Phi, node, d, rng)
            for k, v in zip(s, (Phi[:, node], x[node].astype(np.float64), radius, dz, support)):
                s[k].append(v)
        savemat(d_out / "node_bundle.mat", {
            "eval_nodes": np.array(eval_nodes) + 1, "y": y[eval_nodes], "x_nodes": x[eval_nodes],
            **{k: (np.array(v) if k == "support" else np.stack(v)) for k, v in s.items()}},
            do_compression=True)
        pred = P.predict(model.to(P.DEVICE), torch.from_numpy(x[eval_nodes])).argmax(-1).numpy()
        return float((pred == y[eval_nodes]).mean())

    t = lambda k: torch.from_numpy(split[k]).long()
    return NodeTask(x=torch.from_numpy(x), y=torch.from_numpy(y).long(), train=t("train"), val=t("val"),
                    test=t("test"), teachers={"sign_p2_s2": teacher}, export=export,
                    hidden=P.HIDDEN, layers=P.LAYERS, batch_size=4096, max_epoch=200, patience=30)


TASKS = {"citeseer": citeseer, "mgtab": mgtab, "products": products}


# --------------------------------------------------------------------------- sweep

def split(task: NodeTask, mode: str):
    """(observed nodes, {eval set name: nodes}) under GLNN's two settings."""
    n = len(task.y)
    if mode == "transductive":
        return torch.arange(n), {"test": task.test}
    held, obs_test = G.inductive_split(task.test)
    return G.observed_nodes(n, held), {"test_tran": obs_test, "test_ind": held}


def teacher_logits(task: NodeTask, name: str, mode: str, obs, cache: Path):
    path = cache / mode / f"{name}.pt"
    if path.exists():
        return torch.load(path)
    t0 = time.time()
    logits, res = task.teachers[name](obs)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(logits, path)
    (cache / mode / f"{name}.json").write_text(json.dumps({**res, "seconds": time.time() - t0}, indent=2))
    print(f"  teacher {mode}/{name}: {res} ({time.time() - t0:.0f}s)", flush=True)
    return logits


def key(r: dict) -> str:
    return "|".join(str(r[k]) for k in ("kind", "teacher", "lam", "temp", "lr", "weight_decay",
                                        "dropout", "width", "norm"))


def train_one(task: NodeTask, job: dict, soft):
    dev = lambda t: t.to(G.DEVICE)
    x, y = dev(task.x), dev(task.y)
    prob = G.Problem(x[dev(task.train)], y[dev(task.train)], x[dev(task.val)], y[dev(task.val)],
                     task.metric, soft=soft, multilabel=task.multilabel)
    G.set_seed()  # the initial weights depend on the job only, so export can refit a row
    model = G.Student(x.shape[1], task.hidden * job["width"], int(task.y.max()) + 1, task.layers,
                      task.act, job["dropout"], job["norm"])
    model, info = G.fit(model, prob, job["lam"], job["temp"], job["lr"], job["weight_decay"],
                        task.batch_size, task.max_epoch, task.patience)
    return model, x, y, info


def evaluate(task, model, x, y, evals) -> dict:
    out = G.predict(model, x)
    res = {"val": task.metric(out[task.val], y[task.val]),
           "val_loss": G.hard_loss(out[task.val], y[task.val], task.multilabel).item()}
    res.update({k: task.metric(out[v], y[v]) for k, v in evals.items()})
    return res


def sweep(task: NodeTask, mode: str, out: Path, n_configs: int):
    obs, evals = split(task, mode)
    evals = {k: v.to(G.DEVICE) for k, v in evals.items()}
    path = out / mode / "sweep.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    done = {key(r) for r in rows}
    softs = {}
    for name in task.teachers:
        z = teacher_logits(task, name, mode, obs, out / "teachers")
        assert not torch.isnan(z[obs]).any()
        softs[name] = (task.x[obs].to(G.DEVICE), z[obs].to(G.DEVICE))

    configs = G.sample_configs(n_configs, list(task.widths))
    jobs = [{"kind": "mlp", "teacher": "none", "lam": 1.0, "temp": 1.0, **c} for c in configs]
    jobs += [{"kind": "kd", "teacher": t, "lam": 0.0, "temp": 1.0, **c} for t in task.teachers for c in configs]
    t0 = time.time()

    def run(jobs):
        for i, job in enumerate(jobs):
            if key(job) in done:
                continue
            model, x, y, info = train_one(task, job, softs.get(job["teacher"]))
            rows.append({**job, **info, **evaluate(task, model, x, y, evals)})
            done.add(key(job))
            if len(rows) % 20 == 0:
                path.write_text(json.dumps(rows, indent=1))
                best = lambda k: max((r["val"] for r in rows if r["kind"] == k), default=float("nan"))
                print(f"  {mode} {len(rows)} rows ({time.time() - t0:.0f}s) best val mlp "
                      f"{best('mlp'):.4f} kd {best('kd'):.4f}", flush=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    run(jobs)
    refine = []
    for t in task.teachers:
        best = max((r for r in rows if r["teacher"] == t and r["lam"] == 0.0 and r["temp"] == 1.0),
                   key=lambda r: (r["val"], -r["val_loss"]))
        refine += [{**{k: best[k] for k in G.SEARCH}, "kind": "kd", "teacher": t, "lam": lam, "temp": temp}
                   for lam in G.REFINE["lam"] for temp in G.REFINE["temp"]]
    run(refine)
    path.write_text(json.dumps(rows, indent=1))
    return rows


# --------------------------------------------------------------------------- export

def ranked(rows, kind):
    return sorted((r for r in rows if r["kind"] == kind), key=lambda r: (-r["val"], r["val_loss"]))


def export(task: NodeTask, mode: str, out: Path, top: int):
    rows = json.loads((out / mode / "sweep.json").read_text())
    obs, evals = split(task, mode)
    picks = [("mlp", ranked(rows, "mlp")[0])] + [(f"kd_top{i}", r) for i, r in enumerate(ranked(rows, "kd")[:top], 1)]
    for name, r in picks:
        soft = None
        if r["kind"] == "kd":
            z = teacher_logits(task, r["teacher"], mode, obs, out / "teachers")
            soft = (task.x[obs].to(G.DEVICE), z[obs].to(G.DEVICE))
        model, x, y, _ = train_one(task, r, soft)
        res = evaluate(task, model, x, y, {k: v.to(G.DEVICE) for k, v in evals.items()})
        assert abs(res["val"] - r["val"]) < 1e-6, (name, res, r)
        plain = model.plain("node").cpu()
        with torch.no_grad():  # relative: float32 rounding on millions of nodes reaches 1e-3 absolute
            ref = model.cpu()(task.x)
            gap = ((plain(task.x) - ref).abs().max() / ref.abs().max()).item()
        assert gap < 1e-5, gap
        d = out / mode / "students" / name
        full_acc = task.export(plain, d, f"glnn_{mode}_{name}")
        (d / "results.json").write_text(json.dumps({**r, "export_full_acc": full_acc, "fold_gap": gap}, indent=2))
        print(f"  export {mode} {name}: {key(r)} val {r['val']:.4f} "
              + " ".join(f"{k} {r[k]:.4f}" for k in evals), flush=True)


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
        if args.stage == "sweep":
            sweep(task, mode, out, args.configs)
        else:
            export(task, mode, out, args.top)


if __name__ == "__main__":
    main()
