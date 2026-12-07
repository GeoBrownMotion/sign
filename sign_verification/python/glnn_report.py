"""Collect the GLNN-faithful MLP-KD results into one Markdown report.

Every new number is read from a student's results.json (accuracies) and its CORA CSV
(verified rates); the draft's original MLP / MLP-KD rows are kept alongside for the record.

    python glnn_report.py [--out ../../../sign_nnv_project/results/kd_glnn/RESULTS.md]
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3] / "sign_nnv_project"
ART, RES = PROJECT / "artifacts", PROJECT / "results"
EPS = (0.001, 0.005, 0.01, 0.05)
STUDENTS = ("mlp", "kd_top1", "kd_top2", "kd_top3")

# The draft's rows, verbatim: clean metric, VR at EPS, rt_med, N and where they come from.
ORIGINAL = {
    "citeseer": ("draft Table IV (both threat models identical for an MLP)", 500, {
        "MLP": (55.2, 99.0, 96.4, 91.4, 50.4, 0.001),
        "MLP-KD": (55.6, 99.2, 95.2, 89.8, 25.8, 0.001)}),
    "enzymes": ("draft Table III", 120, {
        "MLP": (71.7, 69.2, 58.3, 38.3, 0.8, 0.15),
        "MLP-KD": (71.7, 69.2, 59.2, 25.0, 0.0, 0.15)}),
    "ppi": ("draft Table V(b), target-node (micro-F1)", None, {
        "MLP": (54.0, 99.7, 99.5, 98.4, 12.0, 0.011),
        "MLP-KD": (53.5, 99.7, 99.2, 97.5, 6.3, 0.011)}),
    "mgtab": ("results/mgtab/mgtab_tn_{mlp,mlp_kd}.csv", 500, {
        "MLP": (87.5, 79.4, 78.6, 78.2, 64.8, 0.002),
        "MLP-KD": (87.7, 79.8, 77.4, 76.4, 55.4, 0.002)}),
    "products": ("results/products/products_tn_{mlp,mlp_kd}.csv", 193, {
        "MLP": (77.4, 37.8, 35.2, 30.1, 6.7, 0.019),
        "MLP-KD": (75.4, 35.8, 34.2, 31.1, 6.7, 0.018)}),
    "malnet": ("results/malnet/malnet_{mlp,mlp_kd}.csv", 200, {
        "MLP": (81.0, 81.0, 74.5, 44.5, 0.0, 0.160),
        "MLP-KD": (80.4, 79.0, 68.5, 29.0, 0.0, 0.163)}),
}


# mode -> (results.json of a student, CORA CSV of a student); the aug MLP is the inductive MLP.
LAYOUT = {
    "citeseer": {
        "transductive": (lambda s: ART / f"kd_glnn/citeseer/transductive/students/{s}/results.json",
                         lambda s: RES / f"kd_glnn/kd_citeseer_glnn_trans_{s}.csv"),
        "inductive": (lambda s: ART / f"kd_glnn/citeseer/inductive/students/{s}/results.json",
                      lambda s: RES / f"kd_glnn/kd_citeseer_glnn_ind_{s}.csv")},
    "mgtab": {
        "transductive": (lambda s: ART / f"mgtab/glnn_tran_{s}/results.json",
                         lambda s: RES / f"mgtab/mgtab_tn_glnn_tran_{s}.csv"),
        "inductive": (lambda s: ART / f"mgtab/glnn_indu_{s}/results.json",
                      lambda s: RES / f"mgtab/mgtab_tn_glnn_indu_{s}.csv")},
    "products": {
        "transductive": (lambda s: ART / f"kd_glnn/products/tran_{s}/results.json",
                         lambda s: RES / f"kd_glnn/products/products_tn_tran_{s}.csv"),
        "inductive": (lambda s: ART / f"kd_glnn/products/indu_{s}/results.json",
                      lambda s: RES / f"kd_glnn/products/products_tn_indu_{s}.csv")},
    "enzymes": {
        "inductive": (lambda s: ART / f"kd_glnn/enzymes/inductive/students/{s}/results.json",
                      lambda s: RES / f"kd_glnn/kd_enzymes_glnn_ind_{s}.csv"),
        "inductive_aug": (lambda s: ART / f"kd_glnn/enzymes/inductive_aug/students/{s}/results.json",
                          lambda s: RES / f"kd_glnn/kd_enzymes_glnn_{'ind' if s == 'mlp' else 'aug'}_{s}.csv")},
    "malnet": {
        "inductive": (lambda s: ART / f"malnet/glnn_ind_{s}/results.json",
                      lambda s: RES / f"malnet/malnet_glnn_ind_{s}.csv"),
        "inductive_aug": (lambda s: ART / f"malnet/glnn_aug_{s}/results.json",
                          lambda s: RES / f"malnet/malnet_glnn_{'ind' if s == 'mlp' else 'aug'}_{s}.csv")},
    "ppi": {
        "inductive": (lambda s: ART / f"kd_glnn/ppi/ind_{s}/results.json",
                      lambda s: RES / f"kd_glnn/kd_ppi_glnn_ind_{s}.csv"),
        "inductive_aug": (lambda s: ART / f"kd_glnn/ppi/{'ind' if s == 'mlp' else 'aug'}_{s}/results.json",
                          lambda s: RES / f"kd_glnn/kd_ppi_glnn_{'ind' if s == 'mlp' else 'aug'}_{s}.csv")},
}

TITLES = {
    "citeseer": "CiteSeer-PCA32 (node, accuracy)",
    "mgtab": "MGTAB (node, accuracy)",
    "products": "ogbn-products (node, accuracy; VR on the 193 eval nodes)",
    "enzymes": "ENZYMES (graph, accuracy; selected and reported on validation)",
    "malnet": "MalNet-Tiny (graph, accuracy)",
    "ppi": "PPI (node, multi-label micro-F1)",
}
# Node tasks report GLNN's main (transductive) setting; graph tasks and PPI take the better
# validation score of plain and augmented inductive distillation.
PAPER_MODES = {"citeseer": ["transductive"], "mgtab": ["transductive"], "products": ["transductive"],
               "enzymes": ["inductive", "inductive_aug"], "malnet": ["inductive", "inductive_aug"],
               "ppi": ["inductive", "inductive_aug"]}


def verified(path: Path):
    """VR (%) at EPS, median runtime over decided/unknown runs, N; None if not run yet."""
    if not path.exists():
        return None
    rows = list(csv.DictReader(path.open()))
    n = len({r["sample_id"] for r in rows})
    vr = [100 * sum(r["status"] == "VERIFIED" and abs(float(r["eps"]) - e) < 1e-12 for r in rows) / n
          for e in EPS]
    rt = statistics.median(float(r["runtime_sec"]) for r in rows
                           if r["status"] in ("VERIFIED", "FALSIFIED", "UNKNOWN"))
    return vr, rt, n


def student(task, mode, name):
    res_path, csv_path = (f(name) for f in LAYOUT[task][mode])
    r = json.loads(res_path.read_text())
    test = r.get("test")
    tests = ([] if test is None else [test]) + [r[k] for k in ("test_tran", "test_ind") if k in r]
    return {"mode": mode, "name": name, "r": r, "val": 100 * r["val"], "tests": [100 * t for t in tests],
            "ver": verified(csv_path), "csv": csv_path.relative_to(PROJECT.parent)}


def config(r):
    if r["kind"] == "mlp":
        base = "MLP"
    else:
        base = f"{r['teacher']} λ={r['lam']:g} T={r['temp']:g}"
    return (f"{base}; lr {r['lr']:g}, wd {r['weight_decay']:g}, drop {r['dropout']:g}, "
            f"w{r['width']}, {'BN' if r['norm'] == 'batch' else 'no BN'}"
            + (", class-wt" if r.get("class_weight") else ""))


def fmt_ver(ver):
    if ver is None:
        return ["—"] * 5 + ["not run"]
    vr, rt, n = ver
    return [f"{v:.1f}" for v in vr] + [f"{rt:.4f}" if rt < 0.01 else f"{rt:.3f}", str(n)]


def fmt_test(tests):
    return " / ".join(f"{t:.1f}" for t in tests) if tests else "—"


def section(task):
    rows = [student(task, m, s) for m in LAYOUT[task] for s in STUDENTS]
    pool = [x for x in rows if x["mode"] in PAPER_MODES[task]]
    mlp = next(x for x in pool if x["name"] == "mlp")
    kd = max((x for x in pool if x["name"] != "mlp"), key=lambda x: x["val"])
    src, n_orig, orig = ORIGINAL[task]
    head = "| Row | Clean (val) | Test | VR@0.001 | VR@0.005 | VR@0.01 | VR@0.05 | rt_med (s) | N |"
    rule = "|---|---|---|---|---|---|---|---|---|"
    def draft_row(label, v):
        return "| " + " | ".join([label, f"{v[0]:.1f}", "—"] + [f"{a:.1f}" for a in v[1:5]]
                                 + [f"{v[5]:g}", str(n_orig or "—")]) + " |"

    def new_row(label, x):
        return "| " + " | ".join([label, f"{x['val']:.1f}", fmt_test(x["tests"])] + fmt_ver(x["ver"])) + " |"

    out = [f"### {TITLES[task]}", "", "**Paper rows** (draft MLP kept; MLP-KD replaced)", "", head, rule,
           draft_row("MLP (draft, unchanged)", orig["MLP"]), new_row(f"MLP-KD (GLNN, {x_mode(kd)})", kd),
           "", f"**Replaced row** (draft MLP-KD, kept for the record — {src})", "", head, rule,
           draft_row("MLP-KD (draft)", orig["MLP-KD"]),
           "", "**Control, not in the paper:** the MLP trained with the same search as MLP-KD; "
           "KD minus this row isolates the gain from distillation.", "", head, rule,
           new_row("MLP (tuned control)", mlp)]
    out += ["", "<details><summary>All exported students</summary>", "",
            "| Mode | Student | Config | Val | Test | VR@0.001 | VR@0.005 | VR@0.01 | VR@0.05 | rt_med | N | CSV |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        out.append("| " + " | ".join([x["mode"], x["name"], config(x["r"]), f"{x['val']:.1f}",
                                      fmt_test(x["tests"])] + fmt_ver(x["ver"]) + [f"`{x['csv']}`"]) + " |")
    out += ["", "</details>", ""]
    return out, (task, mlp, kd, orig)


def x_mode(x):
    return {"transductive": "transductive", "inductive": "inductive",
            "inductive_aug": "inductive + augmentation"}[x["mode"]]


def summary(entries):
    out = ["## Summary: does MLP-KD beat MLP?", "",
           "Clean metric on validation. The paper keeps the draft MLP; the tuned MLP is a control that "
           "separates the gain from distillation from the gain from tuning.", "",
           "| Dataset | MLP (draft, kept) | MLP-KD: draft → new | New KD − draft MLP | KD − draft MLP, VR@0.01 |"
           " Tuned MLP (control) | KD − tuned MLP (distillation only) |",
           "|---|---|---|---|---|---|---|"]
    for task, mlp, kd, orig in entries:
        dv = f"{kd['ver'][0][2] - orig['MLP'][3]:+.1f}" if kd["ver"] else "—"
        out.append(f"| {TITLES[task].split(' (')[0]} | {orig['MLP'][0]:.1f} | "
                   f"{orig['MLP-KD'][0]:.1f} → {kd['val']:.1f} | {kd['val'] - orig['MLP'][0]:+.1f} | {dv} | "
                   f"{mlp['val']:.1f} | {kd['val'] - mlp['val']:+.1f} |")
    return out + [""]


# Paper-format tables for the new datasets: the draft's rows (artifact dir -> CSV per scope),
# with MLP-KD swapped for the GLNN student chosen in section().
PAPER = {
    "malnet": {
        "caption": "MalNet-Tiny --- clean accuracy and CORA-certified rate under all-node $\\ell_\\infty$ "
                   "feature perturbation. VR and clean accuracy in percent; runtime in seconds.",
        "scopes": [("All-node perturbation", lambda tag: RES / f"malnet/malnet_{tag}.csv",
                    lambda kd: kd["csv"])],
        "rows": [("GCN", "gcn"), ("MLP", "mlp"), ("MLP-KD", None)]
                + [(f"MLP-Fair $k={k}$", f"mlp_fair_k{k}") for k in range(1, 5)]
                + [(f"SIGN({p},{s},{t})", f"sign_p{p}_s{s}_t{t}")
                   for p, s, t in ((0, 4, 1), (1, 2, 2), (1, 3, 1), (4, 4, 2), (4, 4, 3))]},
    "products": {
        "caption": "ogbn-products --- feature-perturbation verification under both threat models on the "
                   "193 evaluation nodes. VR and clean accuracy in percent; runtime in seconds.",
        # all-node: SIGN has a corrected run with its own generators ("allown"); GCN and MLP only "all".
        "scopes": [(name, (lambda tag, sc=sc: next(p for p in (RES / f"products/products_{x}_{tag}.csv"
                                                             for x in ((sc, "all") if sc == "allown" else (sc,)))
                                               if p.exists())),
                    (lambda kd, sc=sc: Path(str(kd["csv"]).replace("products_tn_", f"products_{sc}_"))))
                   for name, sc in (("Target-node-only perturbation", "tn"), ("All-node perturbation", "allown"))],
        "rows": [("GCN", "gcn"), ("MLP", "mlp"), ("MLP-KD", None)]
                + [(f"MLP-Fair $k={k}$", f"mlp_fair_k{k}") for k in range(1, 5)]
                + [(f"SIGN({p},{s},{t})", f"sign_p{p}_s{s}_t{t}") for p, s, t in ((1, 2, 0), (2, 2, 0), (3, 1, 0))]},
}


def counts(path: Path):
    """VR (%) at EPS, median runtime, N and the number of runs with no answer (error/timeout)."""
    rows = list(csv.DictReader(path.open()))
    n = len({r["sample_id"] for r in rows})
    vr, rt, _ = verified(path)
    return vr, rt, n, sum(r["status"] not in ("VERIFIED", "FALSIFIED", "UNKNOWN") for r in rows)


def paper_table(task, kd):
    spec = PAPER[task]
    md, tex, notes = [], [], []
    many = len(spec["scopes"]) > 1
    for i, (scope, csv_of, kd_csv) in enumerate(spec["scopes"]):
        sub = f"({'ab'[i]}) {scope}" if many else scope
        md += [f"*{sub}*", "", "| Model | Clean Acc | VR@0.001 | VR@0.005 | VR@0.01 | VR@0.05 | rt med |",
               "|---|---|---|---|---|---|---|"]
        if many:
            tex += ([] if i == 0 else ["\\midrule"]) + [f"\\multicolumn{{7}}{{l}}{{\\textit{{{sub}}}}} \\\\"]
        for label, tag in spec["rows"]:
            if tag is None:
                acc, path = kd["val"], (PROJECT.parent / kd_csv(kd))
            else:
                acc = 100 * json.loads((ART / task / tag / "results.json").read_text())["val_acc"]
                path = csv_of(tag)
            vr, rt, n, none = counts(path)
            mark = ""
            if none:
                mark = "†"
                notes.append(f"{label}{f' {sub[:3]}' if many else ''} {none}/{n * len(EPS)}")
            cells = [f"{acc:.1f}"] + [f"{v:.1f}" for v in vr] + [f"{rt:.3f}{mark}"]
            name = f"**{label}** (new)" if tag is None else label
            md.append("| " + " | ".join([name.replace("$", "")] + cells) + " |")
            tex.append(" & ".join([label] + [c.replace("†", "$^\\dagger$") for c in cells]) + " \\\\")
        md.append("")
    note = ("Runs with no answer (CORA error or timeout), counted as not verified: " + "; ".join(notes) + "."
            if notes else "")
    md += [f"† {note}", ""] if notes else []
    md.append("MLP-KD: " + config(kd["r"]) + f" ({x_mode(kd)}); source `{kd['csv']}`.")
    latex = ["\\begin{table}[t]", "\\centering", f"\\caption{{{spec['caption']}}}",
             f"\\label{{tab:{task}}}", "\\begin{tabular}{lrrrrrr}", "\\toprule",
             "Model & Clean Acc & VR@0.001 & VR@0.005 & VR@0.01 & VR@0.05 & rt$_{\\mathrm{med}}$ \\\\",
             "\\midrule"]
    latex += tex + ["\\bottomrule", "\\end{tabular}"]
    if notes:
        latex.append("\\\\[2pt]\\footnotesize{$^\\dagger$ " + note.replace("$", "") + "}")
    latex.append("\\end{table}")
    return md, "\n".join(latex)


HEADER = """# MLP-KD, re-implemented after GLNN — results

The draft's MLP-KD rows came from a KD setup that distilled on training nodes only, selected by
validation loss and used fixed optimiser settings, so it sometimes fell below the plain MLP. This
report replaces only the MLP-KD row with a GLNN-faithful re-implementation (Zhang et al., ICLR 2022;
`sign/sign_verification/python/glnn_kd.py`). The MLP, MLP-Fair, SIGN and GCN rows are the draft's,
unchanged, and the replaced MLP-KD row is kept beside the new one for the record.

**What changed**

- KD distils on every node the student may see: all nodes in the transductive setting; in the inductive setting, train + val + 80% of test, with 20% of test hidden from the teacher and student (GLNN's split).
- The loss is λ·CE + (1−λ)·T²·KL, applied as a label step then a soft step per epoch. Selection is by best validation metric, checked every epoch, with patience 50.
- MLP and KD share one random search of 40 configs (12 on ogbn-products): lr, weight decay, dropout, width {1,2,4}× and BatchNorm. Each config trains once as KD (λ=0, T=1) and once as a plain MLP. The best KD config is then refined over λ∈{0,.2,.5} × T∈{1,2,4}. The plain-MLP runs are reported only as a control; the paper keeps the draft MLP.
- BatchNorm is folded into the preceding Linear at export, so CORA verifies a plain Linear+activation network.
- Graph tasks and PPI have no unlabelled samples. They additionally try augmentation distillation: the teacher labels perturbed copies of the training graphs (feature noise, DropNode, DropEdge). This step is our extension beyond GLNN.
- The protocol is unchanged: one seed (8), the clean metric on the validation split, and each dataset's original N and ε grid. For an MLP, target-node and all-node perturbation are the same problem.
- CiteSeer and PPI keep the draft's node-batch protocol: they verify the first ≤500 nodes the model classifies correctly; for PPI that means all 121 labels right on validation graph 0. Their VR is therefore a rate among correctly classified nodes, and PPI's N differs between models.

**Paper-row selection.** The node tasks use GLNN's main transductive setting. Graph tasks and PPI take whichever of plain and augmented inductive distillation has the better validation score. Test columns for inductive students read "seen test / held-out test".
"""

FOOTER = """## IEEE24 / IEEE118

These datasets were not re-run to completion. On IEEE24, all 88 sweep rows (MLP and KD, with and
without class weights) give the identical majority-class prediction: accuracy 79.9, macro-F1 44.4.
The reason is that the mean-pooled node features, which are the pool-first MLP's only input, are
constant across graphs (std ≈ 3e-9), so no student can beat the majority class. The outage pattern
lives in the topology, which only the GCN teacher sees (97% accuracy). The runs were stopped and
the draft's IEEE rows stand, with this explanation added as a limitation of the input rather than
of KD.

## Draft text to update

- §IV-B(c), KD hyperparameters: λ and T are now searched; the reported KD uses GLNN's λ=0, T=1 search followed by refinement. Students are selected by validation metric, not validation loss.
- KD distils on all observed nodes, not only the labelled ones. Graph tasks additionally try augmentation distillation (our extension).
- "No BatchNorm": BatchNorm is used during training and folded at export, so the verified network is still Linear+activation.
- MLP-KD is now the only tuned model in the tables; say so, and cite the tuned-MLP control (Summary, last column) as the share of the gain that comes from distillation.
- The "dark knowledge" paragraph: KD gains are large where unlabelled nodes carry information (CiteSeer, ogbn-products, MGTAB). They are small or absent where the student's input caps utility (MalNet degree profile, PPI, and IEEE's constant pooled input).
- The inductive definition now follows GLNN's split (20% of test held out from the teacher and the student).
- Robustness trade-off: accuracy-selected students are wider and often use no weight decay. They certify less often at large ε, where the bounds loosen; this shows up as UNKNOWN, not FALSIFIED.
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(RES / "kd_glnn" / "RESULTS.md"))
    args = parser.parse_args()
    body, entries = [], {}
    for task in ("citeseer", "mgtab", "products", "enzymes", "malnet", "ppi"):
        lines, entry = section(task)
        body += lines
        entries[task] = entry
    tables, latex = ["## Paper tables: new datasets", "",
                     "Draft rows unchanged; only MLP-KD is new. LaTeX versions are in `paper_tables.tex`.", ""], []
    for task, title in (("malnet", "MalNet-Tiny"), ("products", "ogbn-products")):
        md, tex = paper_table(task, entries[task][2])
        tables += [f"### {title}", "", *md, ""]
        latex.append(tex)
    text = "\n".join([HEADER, *summary(entries.values()), *tables, "## Per dataset", "", *body, FOOTER])
    Path(args.out).write_text(text)
    tex_path = Path(args.out).with_name("paper_tables.tex")
    tex_path.write_text("% Generated by glnn_report.py; needs \\usepackage{booktabs}.\n\n" + "\n\n".join(latex) + "\n")
    print(f"wrote {args.out} and {tex_path}")


if __name__ == "__main__":
    main()
