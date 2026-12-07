"""Fig. 2, contribution-first: MLP-KD and SIGN in colour, baselines (GCN, MLP, MLP-Fair) in grey.


- Median verification time is written next to three points per panel: MLP-KD, the SIGN model
  with the best VR@0.01, and GCN (Tyler's point about runtime, without a colour scale).
- Same data and sweet-spot boxes as plot_fig2_size_time.py.

    python plot_fig2_highlight.py --project PATH/TO/sign_nnv_project --repo PATH/TO/AutoVeri --out DIR
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import plot_fig2_size_time as F  # noqa: E402

# Drawn at print size for an IEEE two-column figure* (\textwidth = 7.16 in), so fonts are true points.
plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
WIDTH, HEIGHT = 7.16, 3.75
SHORT = {"(a) ENZYMES — all-node": "(a) ENZYMES, all-node", "(b) CiteSeer-PCA — all-node": "(b) CiteSeer-PCA, all-node",
         "(c) CiteSeer-PCA — target-node-only": "(c) CiteSeer-PCA, target node", "(d) PPI — target-node-only": "(d) PPI, target node",
         "(e) MalNet-Tiny — all-node": "(e) MalNet-Tiny, all-node", "(f) ogbn-products — target-node-only": "(f) ogbn-products, target node",
         "(g) ogbn-products — all-node": "(g) ogbn-products, all-node"}
KD, SIGN, GREY, DARK = "#2a78d6", "#eb6834", "#b4b2a9", "#5f5e5a"  # validated slots 1-2 + neutral
STYLE = {  # family: (marker, face, edge, size, zorder)
    "MLP-Fair": ("^", GREY, "white", 11, 2), "MLP": ("o", GREY, DARK, 15, 3), "GCN": ("*", DARK, "white", 48, 4),
    "SIGN": ("D", SIGN, "white", 20, 5), "MLP-KD": ("s", KD, "white", 24, 6)}
SPOT = "#fdf1c7"


def fmt_t(t: float) -> str:
    return f"{t * 1000:.0f} ms" if t < 0.1 else f"{t:.2f} s" if t < 10 else f"{t:.1f} s"


def draw(ax, title, pts, spot, xlabel, ylabel=True, label_size=6, row=False, times=True):
    xs, ys = [p[2] for p in pts], [p[3] for p in pts]
    room = 1.0 if times else 0.45  # without time labels the points need less margin
    x_lo = min(xs) - room * 0.08 * (max(xs) - min(xs)) - 1.5
    x_hi = max(xs) + room * 0.12 * (max(xs) - min(xs)) + 1.5
    pad = room * 0.26 * (max(ys) - min(ys))  # room for the time labels above and below the points
    y_lo, y_hi = min(ys) - pad, max(ys) + pad
    ax.add_patch(Rectangle(spot, x_hi - spot[0], y_hi - spot[1], facecolor=SPOT, edgecolor="none", zorder=0))
    # where the "sweet spot" label goes: top-right, or bottom-left for tall boxes; (d)'s narrow box
    # has SIGN points in both those corners, so it goes top-left
    corner = "top-left" if title.startswith("(d)") else (
        "bottom-left" if (y_hi - spot[1]) > 0.45 * (y_hi - y_lo) else "top-right")
    left, bottom = corner.endswith("left"), corner.startswith("bottom")
    if not row:  # in the one-row layout the legend names the shaded box
      ax.text(spot[0] + 0.01 * (x_hi - x_lo) if left else x_hi - 0.3,
            spot[1] + 0.012 * (y_hi - y_lo) if bottom else y_hi - 0.01 * (y_hi - y_lo), "sweet spot",
            ha="left" if left else "right", va="bottom" if bottom else "top", fontsize=5.5, color="#9a7b00", style="italic")
    for fam, _, x, y, rt, _, n in pts:
        m, face, edge, s, z = STYLE[fam]
        hollow = n is not None and n < 50 and not row  # one-row figure: N=10 goes in the caption
        ax.scatter(x, y, marker=m, s=s, facecolor="white" if hollow else face, edgecolor=face if hollow else edge,
                   linewidth=0.9 if hollow else 0.5, zorder=z)
    kd = next(p for p in pts if p[0] == "MLP-KD")
    best_sign = max((p for p in pts if p[0] == "SIGN"), key=lambda p: (p[3], p[2]))
    gcn = next(p for p in pts if p[0] == "GCN")
    # SIGN label above its point, MLP-KD and GCN below (they never share an x position)
    for p, color, dy in () if not times else ((kd, KD, -6.5 if row else -7.5), (best_sign, SIGN, 6 if row else 7), (gcn, DARK, -7 if row else -8)):
        label = fmt_t(p[4]) + ("" if row else " (N=10)" if p[6] is not None and p[6] < 50 else "")
        ax.annotate(label, (p[2], p[3]), xytext=(0, dy), textcoords="offset points", ha="center", va="center",
                    fontsize=label_size, color=color, fontweight="bold", zorder=8)
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= 100 and y_lo <= t <= y_hi])
    ax.set_title(SHORT.get(title, title), fontsize=7, pad=3)
    ax.set_xlabel(xlabel.replace("accuracy", "acc."), labelpad=1.5)
    if ylabel:
        ax.set_ylabel("VR at ε = 0.01 (%)", labelpad=1.5)
    ax.grid(ls=":", lw=0.4, color="#dddddd")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


ROW_TITLE = {"(a)": "(a) ENZYMES\nall-node", "(b)": "(b) CiteSeer-PCA\nall-node",
             "(c)": "(c) CiteSeer-PCA\ntarget node", "(d)": "(d) PPI\ntarget node",
             "(e)": "(e) MalNet-Tiny\nall-node", "(f)": "(f) ogbn-products\ntarget node",
             "(g)": "(g) ogbn-products\nall-node"}


def draw_row(panels: dict, out: Path, times: bool) -> None:
    """All seven panels in one row across the full text width, legend on top."""
    global STYLE
    # contributions stay large, baselines shrink, so MLP-KD and SIGN carry the eye
    STYLE = {f: (m, fc, ec, s * (1.0 if f in ("MLP-KD", "SIGN") else 0.6), z) for f, (m, fc, ec, s, z) in STYLE.items()}
    plt.rcParams.update({"xtick.labelsize": 5.5, "ytick.labelsize": 5.5})
    fig = plt.figure(figsize=(WIDTH, 1.8))
    gs = fig.add_gridspec(1, 7, wspace=0.42, left=0.045, right=0.995, top=0.775, bottom=0.215)
    for i, (title, (pts, spot, xl)) in enumerate(panels.items()):
        ax = fig.add_subplot(gs[0, i])
        draw(ax, title, pts, spot, xl, ylabel=i == 0, label_size=5, row=True, times=times)
        ax.set_title(ROW_TITLE[title[:3]], fontsize=6, pad=2, linespacing=1.1)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
        ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= 100 and ax.get_ylim()[0] <= t <= ax.get_ylim()[1]])
        ax.set_xlabel("Clean F1 (%)" if "F1" in xl else "Clean acc. (%)", fontsize=6, labelpad=1)
    order = ["MLP-KD", "SIGN", "GCN", "MLP", "MLP-Fair"]
    names = {"MLP-KD": "MLP-KD (ours)", "SIGN": "SIGN (ours)"}
    handles = [plt.Line2D([], [], ls="", marker=STYLE[f][0], markersize=7 if f == "GCN" else 4.5,
                          markerfacecolor=STYLE[f][1], markeredgecolor=STYLE[f][2] if f != "MLP" else DARK,
                          label=names.get(f, f)) for f in order]
    handles += [Rectangle((0, 0), 1, 1, facecolor=SPOT, label="sweet spot")]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.52, 1.02), handletextpad=0.3, columnspacing=1.6, borderaxespad=0.1)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig2_row{'_times' if times else ''}.{ext}", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--layout", choices=["grid", "row"], default="row",
                        help="row: all seven panels in one row across \\textwidth; grid: 2 x 4")
    parser.add_argument("--times", action="store_true", help="row layout: also write the median-time labels")
    args = parser.parse_args()
    P, R, out = Path(args.project), Path(args.repo), Path(args.out)
    panels = {}
    for title, (pts, spot, xl) in F.draft_panels(R, P / "artifacts").items():
        panels[title] = ([(f, l, x, y, t, None, None) for f, l, x, y, t, _ in pts], spot, xl)
    for title, (pts, spot, xl) in F.new_panels(P).items():
        panels[title] = ([(f, l, x, y, t, None, n) for f, l, x, y, t, _, n in pts], spot, xl)

    if args.layout == "row":
        return draw_row(panels, out, args.times)
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    gs = fig.add_gridspec(2, 4, wspace=0.3, hspace=0.55, left=0.06, right=0.995, top=0.95, bottom=0.1)
    for i, (title, (pts, spot, xl)) in enumerate(panels.items()):
        draw(fig.add_subplot(gs[i // 4, i % 4]), title, pts, spot, xl, ylabel=i % 4 == 0)
    leg = fig.add_subplot(gs[1, 3])
    leg.axis("off")
    order = ["MLP-KD", "SIGN", "GCN", "MLP", "MLP-Fair"]
    names = {"MLP-KD": "MLP-KD (ours)", "SIGN": "SIGN (ours)"}
    handles = [plt.Line2D([], [], ls="", marker=STYLE[f][0], markersize=8 if f == "GCN" else 5,
                          markerfacecolor=STYLE[f][1], markeredgecolor=STYLE[f][2] if f != "MLP" else DARK,
                          label=names.get(f, f)) for f in order]
    handles += [plt.Line2D([], [], ls="", marker="*", markersize=8, markerfacecolor="white",
                           markeredgecolor=DARK, label="GCN, 10 nodes only")]
    leg.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 1.0), frameon=False, fontsize=7,
               handletextpad=0.3, labelspacing=0.45)
    leg.text(0.04, 0.0, "Numbers: median CORA\ntime per sample", fontsize=6.5,
             color=DARK, transform=leg.transAxes)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig2_highlight.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
