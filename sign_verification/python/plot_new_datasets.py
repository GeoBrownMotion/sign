"""Draft Figures 2 and 3 for MalNet-Tiny and ogbn-products, from the verification CSVs.

Fig. 2: clean accuracy (validation) against VR at eps = 0.01, one panel per setting, one marker
shape and colour per model family (shape is the secondary encoding for print and CVD readers).
The shaded "sweet spot" is defined per panel as within 5 points of the best clean accuracy and
within 10 points of the best VR@0.01 among the plotted models.
Fig. 3: median per-sample CORA runtime per family and setting (log scale). A family's value is
the median of its models' rt_med (each over runs that returned an answer).

    python plot_new_datasets.py --project PATH/TO/sign_nnv_project --out DIR
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

FAMILY_STYLE = {  # validated categorical slots 1-5 (dataviz reference palette) + distinct shapes
    "GCN": ("#2a78d6", "o"), "MLP": ("#eb6834", "s"), "MLP-KD": ("#1baf7a", "^"),
    "MLP-Fair": ("#eda100", "D"), "SIGN": ("#e87ba4", "*"),
}
INK, MUTED = "#1f1f1e", "#6b6a64"


def vr_and_rt(path: Path, eps: float = 0.01):
    rows = list(csv.DictReader(path.open()))
    n = len({r["sample_id"] for r in rows})
    ok = [r for r in rows if abs(float(r["eps"]) - eps) < 1e-12]
    vr = 100 * sum(r["status"] == "VERIFIED" for r in ok) / n
    rts = [float(r["runtime_sec"]) for r in rows
           if r["status"] not in ("ERROR", "TIMEOUT") and r["runtime_sec"] not in ("", "NaN")]
    return vr, (statistics.median(rts) if rts else None), n


def val_acc(path: Path) -> float:
    j = json.loads(path.read_text())
    return 100 * (j["val_acc"] if "val_acc" in j else j["val"])


def settings(P: Path) -> dict:
    """{setting: [(family, label, clean, csv)]}"""
    A, R = P / "artifacts", P / "results"
    mal = [("GCN", "GCN", A / "malnet/gcn", R / "malnet/malnet_gcn.csv"),
           ("MLP", "MLP", A / "malnet/mlp", R / "malnet/malnet_mlp.csv"),
           ("MLP-KD", "MLP-KD", A / "malnet/glnn_ind_kd_top1", R / "malnet/malnet_glnn_ind_kd_top1.csv")]
    mal += [("MLP-Fair", f"k={k}", A / f"malnet/mlp_fair_k{k}", R / f"malnet/malnet_mlp_fair_k{k}.csv")
            for k in range(1, 5)]
    mal += [("SIGN", t, A / f"malnet/sign_{t}", R / f"malnet/malnet_sign_{t}.csv")
            for t in ("p0_s4_t1", "p1_s2_t2", "p1_s3_t1", "p4_s4_t2", "p4_s4_t3")]

    def products(scope, own):
        fall = lambda m: (R / f"products/products_{own}_{m}.csv" if (R / f"products/products_{own}_{m}.csv").exists()
                          else R / f"products/products_{scope}_{m}.csv")
        rows = [("GCN", "GCN (N=10)", A / "products/gcn", fall("gcn")),
                ("MLP", "MLP", A / "products/mlp", fall("mlp")),
                ("MLP-KD", "MLP-KD", A / "kd_glnn/products/tran_kd_top1",
                 R / f"kd_glnn/products/products_{own}_tran_kd_top1.csv")]
        rows += [("MLP-Fair", f"k={k}", A / f"products/mlp_fair_k{k}", fall(f"mlp_fair_k{k}")) for k in range(1, 5)]
        rows += [("SIGN", t, A / f"products/sign_{t}", fall(f"sign_{t}")) for t in ("p1_s2_t0", "p2_s2_t0", "p3_s1_t0")]
        return rows

    return {"(e) MalNet-Tiny, all-node": mal,
            "(f) ogbn-products, target-node-only": products("tn", "tn"),
            "(g) ogbn-products, all-node": products("all", "allown")}


def collect(P: Path) -> dict:
    out = {}
    for name, rows in settings(P).items():
        pts = []
        for fam, label, art, csv_path in rows:
            vr, rt, n = vr_and_rt(csv_path)
            pts.append({"family": fam, "label": label, "clean": val_acc(art / "results.json"),
                        "vr": vr, "rt": rt, "n": n, "csv": str(csv_path.relative_to(P))})
        out[name] = pts
    return out


def fig2(data: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, len(data), figsize=(4.2 * len(data), 3.6))
    for ax, (name, pts) in zip(axes, data.items()):
        best_x, best_y = max(p["clean"] for p in pts), max(p["vr"] for p in pts)
        x0, y0 = best_x - 5, best_y - 10
        xs = [p["clean"] for p in pts]
        lo, hi = min(xs) - 2, max(xs) + 3.5
        ax.add_patch(Rectangle((x0, y0), hi - x0, 105 - y0, color="#2a78d6", alpha=0.08, lw=0, zorder=0))
        ax.text(hi - 0.3, 101, "sweet spot", ha="right", va="top", fontsize=8, color=MUTED, style="italic")
        order = {"MLP-Fair": 3, "SIGN": 4, "GCN": 5, "MLP-KD": 6, "MLP": 7}  # MLP drawn above MLP-Fair
        for p in pts:
            c, m = FAMILY_STYLE[p["family"]]
            hollow = p["n"] < 50  # GCN on products: 10 nodes only
            ax.scatter(p["clean"], p["vr"], s=110 if m == "*" else 55, marker=m,
                       facecolor="white" if hollow else c, edgecolor=c if hollow else "white",
                       linewidth=1.4 if hollow else 1.0, zorder=order[p["family"]])
        offsets = {"MLP": (-8, 0, "right"), "MLP-KD": (0, -12, "center"), "GCN": (8, 0, "left")}
        for p in pts:  # selective direct labels: single-model families only
            if p["family"] in offsets:
                dx, dy, ha = offsets[p["family"]]
                ax.annotate(p["family"], (p["clean"], p["vr"]), xytext=(dx, dy), textcoords="offset points",
                            fontsize=7.5, color=INK, ha=ha, va="center")
        ax.set_xlim(lo, hi)
        ax.set_ylim(-3, 105)
        ax.set_xlabel("Clean accuracy (%)", fontsize=9, color=INK)
        ax.set_ylabel("Verified rate at ε = 0.01 (%)", fontsize=9, color=INK)
        ax.set_title(name, fontsize=9.5, color=INK)
        ax.grid(color="#e6e5e0", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8, colors=MUTED)
    handles = [plt.Line2D([], [], ls="", marker=m, markersize=9 if m == "*" else 7, markerfacecolor=c,
                          markeredgecolor="white", label=f) for f, (c, m) in FAMILY_STYLE.items()]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig2_new_datasets.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig3(data: dict, out: Path) -> dict:
    fams = ["MLP", "SIGN", "GCN"]
    table = {}
    for name, pts in data.items():
        table[name] = {}
        for f in fams:
            rts = [p["rt"] for p in pts if p["family"] == f and p["rt"] is not None]
            table[name][f] = statistics.median(rts) if rts else None
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    w = 0.26
    for i, name in enumerate(table):
        for j, f in enumerate(fams):
            v = table[name][f]
            if v is None:
                continue
            x = i + (j - 1) * (w + 0.02)
            ax.bar(x, v, w, color=FAMILY_STYLE[f][0], edgecolor="white", lw=1.0, zorder=2)
            ax.text(x, v * 1.12, f"{v:.3f}" if v < 1 else f"{v:.1f}", ha="center", va="bottom", fontsize=7.5,
                    color=INK)
    ax.set_yscale("log")
    ax.set_ylim(5e-3, 60)
    ax.set_xticks(range(len(table)))
    ax.set_xticklabels([n.split(") ")[1].replace(", ", "\n") for n in table], fontsize=8.5, color=INK)
    ax.set_ylabel("Median verification runtime (s, log scale)", fontsize=9, color=INK)
    ax.grid(axis="y", color="#e6e5e0", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, color=FAMILY_STYLE[f][0], label=f) for f in fams],
              frameon=False, fontsize=8.5, loc="upper left", ncol=3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig3_new_datasets.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    P, out = Path(args.project), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = collect(P)
    fig2(data, out)
    rt = fig3(data, out)
    (out / "fig_data_new_datasets.json").write_text(json.dumps({"points": data, "runtime": rt}, indent=2))
    for name, pts in data.items():
        print(name)
        for p in pts:
            print(f"  {p['family']:9s} {p['label']:12s} clean={p['clean']:.1f} vr@.01={p['vr']:.1f} "
                  f"rt={p['rt'] if p['rt'] is None else round(p['rt'], 4)} n={p['n']}")
    print(json.dumps(rt, indent=1))


if __name__ == "__main__":
    main()
