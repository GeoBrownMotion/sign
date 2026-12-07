"""Fig. 2 variant after Tyler's suggestion: shape = model family, marker area = parameter count
(log scale, shared across panels), colour = median CORA runtime (log scale, shared colourbar).
Clean metric against VR at eps = 0.01, all seven settings, sweet-spot boxes as in
plot_all_datasets.py.

Values for (a)-(d) are the Nov 12 draft's Tables III, V and VII (MLP-KD = new GLNN student);
parameter counts come from the exported CORA networks of the same architectures.
(e)-(g) are read from the verification CSVs.

    python plot_fig2_size_time.py --project PATH/TO/sign_nnv_project --repo PATH/TO/AutoVeri --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import plot_new_datasets as N  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 9})
MARKER = {"GCN": "*", "MLP": "o", "MLP-KD": "s", "MLP-Fair": "^", "SIGN": "D"}
MARKER_SCALE = {"*": 1.9, "o": 1.0, "s": 0.9, "^": 1.0, "D": 0.8}  # equalise perceived size
# one-hue sequential ramp (blue 250 -> 700 of the reference palette): fast = light, slow = dark
CMAP = LinearSegmentedColormap.from_list("rt", ["#cde2fb", "#6da7ec", "#2a78d6", "#1c5cab", "#0d366b"])
RT_NORM = LogNorm(vmin=1e-3, vmax=20)
P_MIN, P_MAX, A_MIN, A_MAX = 5e3, 3e6, 16, 280
SPOT = "#fff2b3"


def area(params: float) -> float:
    t = (math.log10(params) - math.log10(P_MIN)) / (math.log10(P_MAX) - math.log10(P_MIN))
    return A_MIN + max(0.0, min(1.0, t)) * (A_MAX - A_MIN)


def n_params(path: Path) -> int:
    obj = json.loads(path.read_text())
    return sum(len(l["W"]) * len(l["W"][0]) + len(l["b"]) for l in obj["layers"] if l.get("W"))


def draft_panels(R: Path, A: Path) -> dict:
    """(family, label, clean, VR@0.01, rt_med, export dir) from the draft tables."""
    S = R / "sign/results"
    ez = [("GCN", "GCN", 75.0, 10.8, 6.80, S / "gcn"), ("MLP", "MLP", 71.7, 38.3, 0.15, S / "mlp"),
          ("MLP-KD", "MLP-KD", 81.7, 1.7, 0.09, A / "kd_glnn/enzymes/inductive_aug/students/kd_top1")]
    ez += [("MLP-Fair", f"k={k}", x, y, t, S / f"mlp_fair_k{k}")
           for k, x, y, t in ((1, 65.8, 40.8, 0.16), (2, 70.8, 37.5, 0.15), (3, 70.0, 40.8, 0.15), (4, 67.5, 41.7, 0.16))]
    ez += [("SIGN", t, x, y, r, A / f"sweep_fair_valloss_pst/{t}") for t, x, y, r in (
        ("p0_s1_t0", 68.3, 41.7, 0.15), ("p2_s2_t1", 68.3, 45.0, 0.15), ("p1_s3_t1", 66.7, 46.7, 0.14))]
    # only the three SIGN configurations Table III keeps (SIGN(0,4,0) and SIGN(3,4,1) were dropped)

    cs_fair = [("MLP-Fair", f"k={k}", x, y, t, S / f"citeseer_pca/mlp_fair_k{k}") for k, x, y, t in (
        (1, 52.6, 90.4, 0.001), (2, 50.4, 87.6, 0.001), (3, 53.8, 90.4, 0.001), (4, 52.4, 88.0, 0.002))]
    cs_mlp = [("MLP", "MLP", 55.2, 91.4, 0.001, S / "citeseer_pca/mlp"),
              ("MLP-KD", "MLP-KD", 75.4, 68.6, 0.002, A / "kd_glnn/citeseer/transductive/students/kd_top1")]
    sp = A / "citeseer_pca_sign_pst"
    cs_all = [("GCN", "GCN", 66.0, 78.0, 0.046, S / "citeseer_pca/gcn")] + cs_mlp + cs_fair + [
        ("SIGN", "(1,2,2)", 71.8, 42.8, 0.016, sp / "p1_s2_t2"), ("SIGN", "(2,0,0)", 64.0, 42.4, 0.023, sp / "p2_s0_t0"),
        ("SIGN", "(0,3,0)", 71.2, 36.4, 0.039, sp / "p0_s3_t0")]
    cs_tn = [("GCN", "GCN", 66.0, 97.6, 0.007, S / "citeseer_pca/gcn")] + cs_mlp + cs_fair + [
        ("SIGN", "(1,2,2)", 71.8, 96.0, 0.003, sp / "p1_s2_t2"), ("SIGN", "(0,3,0)", 71.2, 96.8, 0.003, sp / "p0_s3_t0"),
        ("SIGN", "(2,0,0)", 64.0, 97.2, 0.003, sp / "p2_s0_t0")]

    pp = A / "ppi_sign_pst"
    ppi = [("GCN", "GCN", 81.2, 1.2, 0.319, S / "ppi/gcn"), ("MLP", "MLP", 54.0, 98.4, 0.011, S / "ppi/mlp"),
           ("MLP-KD", "MLP-KD", 54.4, 90.1, 0.021, A / "kd_glnn/ppi/ind_kd_top1")]
    ppi += [("MLP-Fair", f"k={k}", x, y, t, S / f"ppi/mlp_fair_k{k}") for k, x, y, t in (
        (1, 53.4, 96.5, 0.012), (2, 53.5, 98.3, 0.012), (3, 53.8, 97.2, 0.013), (4, 54.3, 97.6, 0.013))]
    ppi += [("SIGN", t, x, y, r, pp / t) for t, x, y, r in (
        ("p0_s2_t2", 94.7, 61.8, 0.045), ("p4_s2_t2", 96.2, 70.0, 0.044), ("p4_s4_t3", 96.3, 70.6, 0.044))]
    return {"(a) ENZYMES — all-node": (ez, (66, 35), "Clean accuracy (%)"),
            "(b) CiteSeer-PCA — all-node": (cs_all, (65, 80), "Clean accuracy (%)"),
            "(c) CiteSeer-PCA — target-node-only": (cs_tn, (65, 95), "Clean accuracy (%)"),
            "(d) PPI — target-node-only": (ppi, (80, 50), "Clean F1 (%)")}


# SIGN configurations kept in the paper's tables, where the verification run had more
RETAINED_SIGN = {"(e)": ("p0_s4_t1", "p1_s2_t2", "p1_s3_t1")}  # Table IV drops SIGN(4,4,2), SIGN(4,4,3)


def new_panels(P: Path) -> dict:
    titles = {"(e) MalNet-Tiny, all-node": ("(e) MalNet-Tiny — all-node", (85, 35)),
              "(f) ogbn-products, target-node-only": ("(f) ogbn-products — target-node-only", (88, 30)),
              "(g) ogbn-products, all-node": ("(g) ogbn-products — all-node", (88, 30))}
    data, rows = N.collect(P), N.settings(P)
    out = {}
    for name, pts in data.items():
        arts = {r[3].name: r[2] for r in rows[name]}  # csv file name -> export dir
        pts2 = [(p["family"], p["label"], p["clean"], p["vr"], p["rt"], arts[Path(p["csv"]).name], p["n"])
                for p in pts if p["family"] != "SIGN" or p["label"] in RETAINED_SIGN.get(name[:3], (p["label"],))]
        out[titles[name][0]] = (pts2, titles[name][1], "Clean accuracy (%)")
    return out


def draw(ax, title, pts, spot, xlabel):
    xs, ys = [p[2] for p in pts], [p[3] for p in pts]
    x_lo, x_hi = min(xs) - 2, max(xs) + 1.8
    y_lo, y_hi = max(min(ys) - 6, -4), min(max(ys) + 5, 106)
    ax.add_patch(Rectangle(spot, x_hi - spot[0], y_hi - spot[1], facecolor=SPOT, edgecolor="#c8b560",
                           ls="--", lw=0.6, zorder=0))
    ax.text(x_hi - 0.2, y_hi - 0.5, "sweet spot", ha="right", va="top", fontsize=7, color="#a68600", style="italic")
    order = {"MLP-Fair": 2, "SIGN": 3, "GCN": 4, "MLP": 5, "MLP-KD": 6}
    for fam, _, x, y, rt, params, n in sorted(pts, key=lambda p: (order[p[0]], -p[5])):
        m = MARKER[fam]
        ax.scatter(x, y, marker=m, s=area(params) * MARKER_SCALE[m], c=[CMAP(RT_NORM(rt))],
                   edgecolor="#1f1f1e", linewidth=0.6, alpha=0.9, zorder=order[fam] + 2)
        if n is not None and n < 50:  # products GCN: 10 nodes only
            ax.annotate("N=10", (x, y), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Verified rate at ε = 0.01 (%)")
    ax.grid(ls=":", lw=0.5, color="#cccccc")
    ax.set_axisbelow(True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    P, R, out = Path(args.project), Path(args.repo), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # every point: (family, label, clean, VR@0.01, rt_med, parameters, N verified)
    panels = {}
    for title, (pts, spot, xl) in draft_panels(R, P / "artifacts").items():
        panels[title] = ([(f, l, x, y, t, n_params(d / "model_export.json"), None) for f, l, x, y, t, d in pts],
                         spot, xl)
    for title, (pts, spot, xl) in new_panels(P).items():
        panels[title] = ([(f, l, x, y, t, n_params(d / "model_export.json"), n) for f, l, x, y, t, d, n in pts],
                         spot, xl)

    fig = plt.figure(figsize=(16, 7.6))
    gs = fig.add_gridspec(2, 4, wspace=0.28, hspace=0.38)
    axes = [fig.add_subplot(gs[i // 4, i % 4]) for i in range(7)]
    for ax, (title, (pts, spot, xl)) in zip(axes, panels.items()):
        draw(ax, title, pts, spot, xl)

    # legend cell: shapes, sizes, colourbar
    leg = fig.add_subplot(gs[1, 3])
    leg.axis("off")
    shape_h = [plt.Line2D([], [], ls="", marker=m, markersize=10 if m == "*" else 7, markerfacecolor="#e6e5e0",
                          markeredgecolor="#1f1f1e", markeredgewidth=0.6, label=f) for f, m in MARKER.items()]
    l1 = leg.legend(handles=shape_h, title="Model (shape)", loc="upper left", bbox_to_anchor=(0.0, 1.02),
                    frameon=False, fontsize=8.5, title_fontsize=8.5)
    leg.add_artist(l1)
    size_h = [plt.scatter([], [], s=area(v), marker="o", facecolor="none", edgecolor="#1f1f1e", lw=0.6,
                          label=lab) for v, lab in ((1e4, "10k"), (1e5, "100k"), (1e6, "1M"))]
    leg.legend(handles=size_h, title="Parameters (size)", loc="upper left", bbox_to_anchor=(0.5, 1.02),
               frameon=False, fontsize=8.5, title_fontsize=8.5, labelspacing=1.6, borderpad=0.8)
    cax = fig.add_axes([leg.get_position().x0 + 0.01, leg.get_position().y0 + 0.06,
                        leg.get_position().width * 0.9, 0.022])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=RT_NORM, cmap=CMAP), cax=cax, orientation="horizontal")
    cb.set_label("Median verification time, s (colour)", fontsize=8.5)
    cb.ax.tick_params(labelsize=8)

    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig2_size_time.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    (out / "fig2_size_time_data.json").write_text(json.dumps(
        {t: [list(p[:6]) for p in pts] for t, (pts, _, _) in panels.items()}, indent=1))
    for t, (pts, _, _) in panels.items():
        print(t, [(p[0], p[1], p[5]) for p in pts])


if __name__ == "__main__":
    main()
