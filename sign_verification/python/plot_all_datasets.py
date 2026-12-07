"""Figures 2 and 3 for all datasets, in the draft's style (Nov 12 draft, Figs. 2-3).

Panels (a)-(d) are the draft's four settings with the values of its Tables III, V and VII (the
MLP-KD point is the new GLNN student); (e)-(g) are MalNet-Tiny and ogbn-products, read from the
verification CSVs by plot_new_datasets.collect. Sweet-spot boxes for (a)-(d) are the draft's;
for (e)-(g) they follow the same idea: near the best graph-aware accuracy and at or above the
MLP's certified rate.

    python plot_all_datasets.py --project PATH/TO/sign_nnv_project --out DIR
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import plot_new_datasets as N  # noqa: E402

# the draft's encoding
STYLE = {"GCN": ("#2ca02c", "*", 150), "MLP": ("#1f77b4", "o", 60), "MLP-KD": ("#1f77b4", "s", 60),
         "MLP-Fair": ("#6baed6", "^", 55), "SIGN": ("#d62728", "D", 60)}
SPOT = "#fff2b3"
plt.rcParams.update({"font.family": "serif", "font.size": 9})

# (family, clean, VR@0.01) from the draft's tables; MLP-KD is the new student
DRAFT = {
    "(a) ENZYMES — all-node perturbation": dict(spot=(66, 35), xlabel="Clean accuracy (%)", pts=[
        ("GCN", 75.0, 10.8), ("MLP", 71.7, 38.3), ("MLP-KD", 81.7, 1.7),
        ("MLP-Fair", 65.8, 40.8), ("MLP-Fair", 70.8, 37.5), ("MLP-Fair", 70.0, 40.8), ("MLP-Fair", 67.5, 41.7),
        ("SIGN", 68.3, 41.7), ("SIGN", 68.3, 45.0), ("SIGN", 67.5, 41.7), ("SIGN", 67.5, 41.7), ("SIGN", 66.7, 46.7)]),
    "(b) CiteSeer-PCA — all-node perturbation": dict(spot=(65, 80), xlabel="Clean accuracy (%)", pts=[
        ("GCN", 66.0, 78.0), ("MLP", 55.2, 91.4), ("MLP-KD", 75.4, 68.6),
        ("MLP-Fair", 52.6, 90.4), ("MLP-Fair", 50.4, 87.6), ("MLP-Fair", 53.8, 90.4), ("MLP-Fair", 52.4, 88.0),
        ("SIGN", 71.8, 42.8), ("SIGN", 64.0, 42.4), ("SIGN", 71.2, 36.4)]),
    "(c) CiteSeer-PCA — target-node-only": dict(spot=(65, 95), xlabel="Clean accuracy (%)", pts=[
        ("GCN", 66.0, 97.6), ("MLP", 55.2, 91.4), ("MLP-KD", 75.4, 68.6),
        ("MLP-Fair", 52.6, 90.4), ("MLP-Fair", 50.4, 87.6), ("MLP-Fair", 53.8, 90.4), ("MLP-Fair", 52.4, 88.0),
        ("SIGN", 71.8, 96.0), ("SIGN", 71.2, 96.8), ("SIGN", 64.0, 97.2)]),
    "(d) PPI — target-node-only": dict(spot=(80, 50), xlabel="Clean F1 (%)", pts=[
        ("GCN", 81.2, 1.2), ("MLP", 54.0, 98.4), ("MLP-KD", 54.4, 90.1),
        ("MLP-Fair", 53.4, 96.5), ("MLP-Fair", 53.5, 98.3), ("MLP-Fair", 53.8, 97.2), ("MLP-Fair", 54.3, 97.6),
        ("SIGN", 94.7, 61.8), ("SIGN", 96.2, 70.0), ("SIGN", 96.3, 70.6)]),
}
NEW_SPOT = {"(e)": (85, 35), "(f)": (88, 30), "(g)": (88, 30)}
NEW_TITLE = {"(e) MalNet-Tiny, all-node": "(e) MalNet-Tiny — all-node perturbation",
             "(f) ogbn-products, target-node-only": "(f) ogbn-products — target-node-only",
             "(g) ogbn-products, all-node": "(g) ogbn-products — all-node perturbation"}
# Fig. 4 values, straight from the rt_med column of Tables III-VII: (MLP, MLP-KD, SIGN, GCN).
# SIGN is one representative per setting: the retained configuration with the highest clean
# accuracy (ties broken by VR@0.01) -- ENZYMES SIGN(2,2,1), CiteSeer-PCA SIGN(1,2,2), PPI SIGN(4,4,3),
# MalNet-Tiny SIGN(0,4,1), ogbn-products SIGN(2,2,0).
TABLE_RT = {"ENZYMES\nall-node": (0.15, 0.09, 0.15, 6.80),
            "CiteSeer-PCA\nall-node": (0.001, 0.002, 0.016, 0.046),
            "CiteSeer-PCA\ntarget": (0.001, 0.002, 0.003, 0.007),
            "PPI\ntarget": (0.011, 0.021, 0.044, 0.319),
            "MalNet-Tiny\nall-node": (0.160, 0.196, 0.213, 14.259),
            "ogbn-products\ntarget": (0.019, 0.037, 0.016, 0.396),
            "ogbn-products\nall-node": (0.018, 0.038, 0.068, 1.460)}
RT_FAMILIES = ("MLP", "MLP-KD", "SIGN", "GCN")
RT_COLORS = ("#c9c7bf", "#2a78d6", "#eb6834", "#5f5e5a")  # as in fig2_row: contributions in colour
NEW_RT_LABEL = {"(e) MalNet-Tiny, all-node": "MalNet-Tiny\nall-node",
                "(f) ogbn-products, target-node-only": "ogbn-products\ntarget",
                "(g) ogbn-products, all-node": "ogbn-products\nall-node"}


def panel(ax, title, pts, spot, xlabel, hollow=()):
    xs, ys = [p[1] for p in pts], [p[2] for p in pts]
    x_lo, x_hi = min(xs) - 2, max(xs) + 1.5
    y_lo, y_hi = max(min(ys) - 5, -3), min(max(ys) + 4, 104)
    ax.add_patch(Rectangle((spot[0], spot[1]), x_hi - spot[0], y_hi - spot[1], facecolor=SPOT,
                           edgecolor="#c8b560", ls="--", lw=0.6, zorder=0))
    ax.text(x_hi - 0.2, y_hi - 0.4, "sweet spot", ha="right", va="top", fontsize=7, color="#c9a200",
            style="italic")
    for i, (fam, x, y) in enumerate(pts):
        c, m, s = STYLE[fam]
        h = i in hollow
        ax.scatter(x, y, marker=m, s=s, facecolor="white" if h else c, edgecolor=c if h else "#222222",
                   linewidth=1.2 if h else 0.6, zorder=4 if fam in ("MLP", "MLP-KD") else 3)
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
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    new = N.collect(Path(args.project))

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.4))
    axes = axes.ravel()
    for ax, (title, d) in zip(axes, DRAFT.items()):
        panel(ax, title, d["pts"], d["spot"], d["xlabel"])
    for ax, (name, pts) in zip(axes[4:], new.items()):
        rows = [(p["family"], p["clean"], p["vr"]) for p in pts]
        hollow = {i for i, p in enumerate(pts) if p["n"] < 50}  # products GCN: 10 nodes only
        panel(ax, NEW_TITLE[name], rows, NEW_SPOT[name[:3]], "Clean accuracy (%)", hollow)
    leg = axes[7]
    leg.axis("off")
    handles = [plt.Line2D([], [], ls="", marker=m, markersize=11 if m == "*" else 7, markerfacecolor=c,
                          markeredgecolor="#222222", markeredgewidth=0.6, label=f)
               for f, (c, m, _) in STYLE.items()]
    handles.append(plt.Line2D([], [], ls="", marker="*", markersize=11, markerfacecolor="white",
                              markeredgecolor=STYLE["GCN"][0], markeredgewidth=1.2,
                              label="GCN, 10 nodes (ogbn-products)"))
    leg.legend(handles=handles, loc="center", frameon=False, fontsize=9.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig2_all_datasets.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    rt = dict(TABLE_RT)
    # single-column figure (\columnwidth = 3.5 in): horizontal bars, settings top to bottom, log time axis
    with plt.rc_context({"font.size": 7, "axes.linewidth": 0.6, "xtick.labelsize": 6.5, "ytick.labelsize": 7}):
        fig, ax = plt.subplots(figsize=(3.5, 2.85))
        h = 0.215
        labels = list(rt)
        for i, label in enumerate(labels):
            for j, v in enumerate(rt[label]):
                y = i + (j - 1.5) * h
                ax.barh(y, v, h * 0.9, color=RT_COLORS[j], edgecolor="none", zorder=2,
                        label=RT_FAMILIES[j] + (" (ours)" if RT_FAMILIES[j] in ("MLP-KD", "SIGN") else "") if i == 0 else None)
                ax.text(v * 1.12, y, f"{v:.{2 if label.startswith('ENZYMES') else 3}f}",  # the tables' precision
                        ha="left", va="center", fontsize=5, color="#1f1f1e")
        ax.set_xscale("log")
        ax.set_xlim(5e-4, 80)
        ax.set_ylim(len(labels) - 0.45, -0.55)  # first setting on top
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels([l.replace("\n", "\n") for l in labels], fontsize=6.5, linespacing=1.05)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Median verification time (s, log scale)", labelpad=2)
        ax.grid(axis="x", ls=":", lw=0.4, color="#cccccc")
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        handles, names = ax.get_legend_handles_labels()
        ax.legend(handles, names, loc="lower center", ncol=4, frameon=False, fontsize=6,
                  bbox_to_anchor=(0.39, 0.99), handlelength=1.0, handletextpad=0.35, columnspacing=0.9)
        fig.subplots_adjust(left=0.235, right=0.985, top=0.935, bottom=0.125)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig3_all_datasets.{ext}", dpi=300)
        plt.close(fig)
    (out / "fig_data_all_datasets.json").write_text(json.dumps(
        {"fig2_draft": DRAFT, "fig2_new": new, "fig3": {k.replace("\n", " "): v for k, v in rt.items()}},
        indent=2, default=str))
    print(json.dumps({k.replace("\n", " "): v for k, v in rt.items()}, indent=1))


if __name__ == "__main__":
    main()
