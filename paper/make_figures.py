"""Figures for the Lador model paper.

Every number plotted is quoted in the main text and traceable to BENCHMARK.md (the append-only
result record), to a JSON under runs/grn_benchmark/, or to the mechinterp/ result files.
No number is computed here; this script only draws.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
    "axes.edgecolor": "#4C4D4F", "axes.linewidth": 0.9,
    "text.color": "#161616", "axes.labelcolor": "#161616",
    "xtick.color": "#4C4D4F", "ytick.color": "#4C4D4F",
    "pdf.fonttype": 42,
})


def strip(ax, left=True):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if not left:
        ax.spines["left"].set_visible(False)

# Pivotal brand palette, shared with the poster so the two read as one piece of work.
ORANGE = "#F15F22"    # our models
BLUE   = "#3A82B5"    # other foundation models
GRAY   = "#4C4D4F"    # classical methods and baselines
TAUPE  = "#818089"    # our models read through a probe they share with everyone
NIGHT  = "#161616"    # rules, chance lines, text
ALICE  = "#EDF2F7"    # grid

OURS  = ORANGE
OURS2 = "#F79463"     # the second of our checkpoints
EXT   = BLUE
CLASS = GRAY
BASE  = "#C9CBCE"
GOOD  = ORANGE


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=220)
    plt.close(fig)
    print("wrote", name)


# ----------------------------------------------------------------------------- Fig 1
def fig1_architecture():
    fig = plt.figure(figsize=(7.2, 3.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.28, 0.86], wspace=0.55,
                          left=0.015, right=0.985, top=0.90, bottom=0.10)

    # --- panel a: the two blocks
    ax = fig.add_subplot(gs[0]); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.0, 1.00, "a", fontsize=11, fontweight="bold", va="bottom")

    def block(y0, title, attn, ffn, colour):
        ax.add_patch(Rectangle((0.02, y0), 0.96, 0.32, fc=colour, ec="black", lw=0.7, alpha=0.13))
        ax.text(0.50, y0 + 0.245, title, ha="center", fontsize=8, fontweight="bold")
        ax.text(0.50, y0 + 0.145, attn, ha="center", fontsize=7.4)
        ax.text(0.50, y0 + 0.045, ffn, ha="center", fontsize=7.4)

    block(0.60, "standard encoder block", r"$a_{ij}=\mathrm{softmax}_j(s_{ij})$",
          r"$W_2\,\sigma(W_1x)$", EXT)
    block(0.14, "Lador block", r"$a_{ij}=s_{ij}^2/\sum_{j'}s_{ij'}^2$",
          r"$W_2[(W_{1a}x)\odot(W_{1b}x)]$", OURS)
    ax.annotate("", xy=(0.20, 0.475), xytext=(0.20, 0.585),
                arrowprops=dict(arrowstyle="-|>", lw=1.1, color="black"))
    ax.text(0.26, 0.525, "two substitutions", fontsize=7, va="center")

    # --- panel b: closed form -> probe
    ax = fig.add_subplot(gs[1]); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(-0.02, 1.00, "b", fontsize=11, fontweight="bold", va="bottom")
    ax.text(0.5, 0.925, "the feed-forward block is exactly a quadratic form", ha="center",
            fontsize=8, fontweight="bold")
    ax.text(0.5, 0.795, r"$u\cdot\mathrm{ffn}(x)=x^{\top}B_u\,x+w_u\!\cdot\!x+k_u$",
            ha="center", fontsize=8.4)
    ax.text(0.5, 0.685, r"$B_u=\mathrm{sym}(\sum_h c_h\,a_h b_h^{\top})$",
            ha="center", fontsize=8.0)
    ax.plot([0.08, 0.92], [0.605, 0.605], color="black", lw=0.6)
    ax.text(0.5, 0.525, "contract over two gene embeddings", ha="center", fontsize=7.2)
    ax.text(0.5, 0.385, r"$D(g,h)=\|W_2[(W_{1a}x_g)\odot(W_{1b}x_h)]\|$",
            ha="center", fontsize=8.0,
            bbox=dict(fc=OURS, alpha=0.12, ec=OURS, lw=0.8, pad=4.0))
    ax.text(0.5, 0.245, "no forward pass  ·  no cells  ·  no co-expression",
            ha="center", fontsize=7.2, style="italic")
    ax.text(0.5, 0.115, "verified: algebra $1.2{\\times}10^{-15}$\nbehavioural $\\rho=1.000000$",
            ha="center", fontsize=7.0, color=GOOD, linespacing=1.5)

    # --- panel c: four-way split of the attention score
    ax = fig.add_subplot(gs[2])
    ax.text(-0.42, 1.00, "c", fontsize=11, fontweight="bold", va="bottom",
            transform=ax.transAxes)
    layers = ["L0", "L10", "L23"]
    gg = np.array([0.0049, 0.1763, 0.3014])
    gl = np.array([0.0724, 0.2115, 0.2954])
    lg = np.array([0.0540, 0.2300, 0.2024])
    ll = np.array([0.8688, 0.3823, 0.2009])
    x = np.arange(3)
    ax.bar(x, gg, 0.62, label="gene $\\times$ gene", color=OURS)
    ax.bar(x, gl, 0.62, bottom=gg, label="gene $\\times$ level", color=OURS2)
    ax.bar(x, lg, 0.62, bottom=gg + gl, label="level $\\times$ gene", color="#aed6f1")
    ax.bar(x, ll, 0.62, bottom=gg + gl + lg, label="level $\\times$ level", color=BASE)
    ax.set_xticks(x); ax.set_xticklabels(layers)
    ax.set_ylabel("share of $\\|s\\|^2$", labelpad=1.5)
    ax.set_ylim(0, 1.0)
    ax.set_title("attention score,\nsplit exactly", fontsize=8)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.06, -0.11), frameon=False, ncol=2,
              handlelength=1.0, labelspacing=0.22, columnspacing=0.8, fontsize=6.6)
    ax.annotate("0.49%", xy=(0.30, 0.010), xytext=(0.42, 0.955), fontsize=7, color=OURS,
                ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=OURS,
                                connectionstyle="arc3,rad=-0.25"))
    save(fig, "fig1_architecture")


# ----------------------------------------------------------------------------- Fig 2
# Raw against matched, as a paired dumbbell: the open dot is the score with no control, the filled
# dot the score once the negative is matched on co-expression and abundance. The line between them is
# what the control removes. Values: GRN_RESULTS_FOR_REPORT.md section 4 (2,500 cells, 212 paired TFs,
# aging, DoRothEA union TRRUST), plus the Lador 1.13B row computed for this paper on the same ruler.
def fig2_orthogonal(rows=None):
    if rows is None:
        rows = [
            ("Lador 1.13B : FFN",       0.6853, 0.6623, ORANGE),
            ("Lador 314M : FFN",        0.6606, 0.6508, OURS2),
            ("scGPT : attention",       0.6387, 0.6163, BLUE),
            ("Lador 314M : attention",  0.5937, 0.5896, TAUPE),
            ("Pearson co-expression",   0.5557, 0.5099, GRAY),
            ("scGPT : cosine",          0.5438, 0.5240, BLUE),
            ("GRNBoost2",               0.5247, 0.4965, GRAY),
            ("GENIE3",                  0.5157, 0.4634, GRAY),
            ("partial correlation",     0.5031, 0.4846, GRAY),
            ("Lador 314M : cosine",     0.5029, 0.5037, TAUPE),
        ]
    rows = [r for r in rows if r[1] is not None]
    rows = sorted(rows, key=lambda r: -r[2])
    fig, ax = plt.subplots(figsize=(6.4, 3.25))
    y = np.arange(len(rows))[::-1]
    for yy, (name, raw, matched, c) in zip(y, rows):
        ax.plot([matched, raw], [yy, yy], color=c, lw=1.7, alpha=0.42, zorder=2,
                solid_capstyle="round")
        ax.scatter([raw], [yy], s=30, facecolor="white", edgecolor=c, lw=1.4, zorder=3)
        ax.scatter([matched], [yy], s=38, color=c, zorder=4)
    ax.axvline(0.5, color=NIGHT, lw=1.0, ls=(0, (5, 4)), zorder=1)
    ax.text(0.5015, len(rows) - 0.45, "coin flip", fontsize=6.6, rotation=90, va="top")
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=7.2)
    for t, r in zip(ax.get_yticklabels(), rows):
        if r[3] in (ORANGE, OURS2): t.set_color(ORANGE); t.set_fontweight("bold")
        elif r[3] is TAUPE: t.set_color(GRAY)
    ax.set_xlabel("AUROC against curated edges (DoRothEA $\\cup$ TRRUST, 212 paired TFs)",
                  fontsize=7.4)
    ax.set_xlim(0.44, 0.70)
    ax.scatter([], [], s=30, facecolor="white", edgecolor=NIGHT, lw=1.3, label="no control (raw)")
    ax.scatter([], [], s=38, color=NIGHT,
               label="negatives matched on\nco-expression $+$ abundance")
    ax.legend(loc="lower right", frameon=False, handletextpad=0.5, labelspacing=0.8,
              fontsize=6.8, borderpad=0.2)
    strip(ax, left=False); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=ALICE, lw=0.9, zorder=0)
    save(fig, "fig2_orthogonal")


# ----------------------------------------------------------------------------- Fig 3
# Every model on one ruler. Ruler: aging tissue, 126 HELD-OUT transcription factors, each layered
# probe choosing its layer on the other 125 (split-half, no free best-of-N), negatives matched on
# co-expression AND log-occurrence. Co-expression and random both land at 0.501 by construction,
# which is the check that the matching worked.
# Source: GRN_SUMMARY.md section 1 / CONCLUSIONS.md section 1a.
def fig3_board():
    board = [
        ("Lador 1.13B", "attention + FFN", 0.627, ORANGE),
        ("Lador 1.13B", "FFN, combined",   0.622, ORANGE),
        ("Lador 314M",  "FFN, one layer",  0.613, ORANGE),
        ("Lador 314M",  "FFN, combined",   0.609, ORANGE),
        ("Geneformer-30M",     "attention", 0.555, BLUE),
        ("Geneformer-V2-104M", "attention", 0.552, BLUE),
        ("MaxToki-1B",         "attention", 0.548, BLUE),
        ("Lador 1.13B",        "attention", 0.543, TAUPE),
        ("scGPT",              "attention", 0.539, BLUE),
        ("MaxToki-217M",       "attention", 0.538, BLUE),
        ("scGPT",              "cosine",    0.520, BLUE),
        ("co-expression",      "",          0.501, GRAY),
        ("random",             "",          0.501, GRAY),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 3.30))
    y = np.arange(len(board))[::-1]
    ax.barh(y, [b[2] for b in board], 0.68, color=[b[3] for b in board], zorder=3)
    for yi, (m, how, v, c) in zip(y, board):
        ax.text(v + 0.0015, yi, f"{v:.3f}", va="center", ha="left", fontsize=6.4,
                color=NIGHT, fontweight="bold" if c is ORANGE else "normal")
    labels = [f"{m}  {how}" if how else m for m, how, v, c in board]
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=6.8)
    for t, b in zip(ax.get_yticklabels(), board):
        if b[3] is ORANGE: t.set_color(ORANGE); t.set_fontweight("bold")
        elif b[3] is TAUPE: t.set_color(GRAY); t.set_fontweight("bold")
    ax.axvline(0.501, color=NIGHT, ls=(0, (5, 4)), lw=1.1, zorder=4)
    ax.set_xlim(0.49, 0.663); ax.set_xticks([0.50, 0.55, 0.60, 0.65])
    ax.set_xlabel("AUROC against negatives matched on co-expression and abundance", fontsize=7.4)
    strip(ax, left=False); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=ALICE, lw=0.9, zorder=0)
    ax.set_ylim(-0.8, 14.2)
    ax.annotate("", xy=(0.5555, 12.7), xytext=(0.6265, 12.7),
                arrowprops=dict(arrowstyle="<|-|>", color=ORANGE, lw=1.3))
    ax.text(0.591, 12.95, "+0.07 over the best competitor", fontsize=6.9,
            color=ORANGE, ha="center", va="bottom", fontweight="bold")
    ax.annotate("", xy=(0.5455, 5.3), xytext=(0.5900, 5.9),
                arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.0,
                                connectionstyle="arc3,rad=0.18"))
    ax.text(0.5925, 5.95, "read our own model through\nattention and it joins the pack",
            fontsize=6.4, color=GRAY, ha="left", va="center", linespacing=1.3)
    save(fig, "fig3_board")


# ----------------------------------------------------------------------------- Fig 3
def fig4_tissues():
    tis = ["aging", "gut", "lung", "agingmds", "cd34", "pancreas"]
    d = [0.0317, 0.0159, 0.0479, 0.0505, 0.0621, 0.0452]
    lo = [0.0130, -0.0062, 0.0307, 0.0313, 0.0411, 0.0233]
    hi = [0.0507, 0.0406, 0.0649, 0.0705, 0.0833, 0.0659]
    nf = [212, 145, 259, 213, 201, 145]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.15, 1]},
                             constrained_layout=True)

    ax = axes[0]
    y = np.arange(len(tis))[::-1]
    for yy, (t, m, l, h, n) in zip(y, zip(tis, d, lo, hi, nf)):
        sig = l > 0
        ax.plot([l, h], [yy, yy], color=OURS if sig else TAUPE, lw=1.6)
        ax.scatter([m], [yy], s=34, color=OURS if sig else TAUPE, zorder=3)
        ax.text(0.089, yy, f"n={n}", fontsize=6.8, va="center", color="0.35")
    # pooled + random effects
    ax.plot([0.0295, 0.0470], [-1.15, -1.15], color=GOOD, lw=2.0)
    ax.scatter([0.0383], [-1.15], s=44, color=GOOD, marker="D", zorder=3)
    ax.plot([0.0252, 0.0592], [-2.1, -2.1], color=GOOD, lw=2.0)
    ax.scatter([0.0422], [-2.1], s=44, color=GOOD, marker="D", zorder=3)
    ax.axvline(0, color="black", lw=0.8, ls=":")
    ax.set_yticks(list(y) + [-1.15, -2.1])
    ax.set_yticklabels(tis + ["pooled (1,175 units)", "random effects (6 tissues)"])
    for lab in ax.get_yticklabels()[-2:]:
        lab.set_fontweight("bold")
    ax.set_xlim(-0.012, 0.105)
    ax.set_xlabel("$\\Delta$ depth-fair excess, Lador-314M $-$ scGPT")
    ax.set_title("Six tissues, parameters frozen", fontsize=8.5, loc="left")

    ax = axes[1]
    labels = ["Lador\n1.13B\nFFN", "Lador\n314M\nFFN", "scGPT\ncosine", "co-\nexpr.", "random"]
    fwd = [0.167, 0.150, 0.112, 0.067, 0.052]
    worst = [0.157, 0.139, 0.111, np.nan, np.nan]
    cols = [OURS, OURS2, EXT, CLASS, BASE]
    x = np.arange(len(labels))
    ax.bar(x, fwd, 0.6, color=cols)
    for xi, w in zip(x, worst):
        if not np.isnan(w):
            ax.plot([xi - 0.3, xi + 0.3], [w, w], color="white", lw=1.4)
            ax.plot([xi - 0.3, xi + 0.3], [w, w], color="black", lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylabel("P@20, forward query")
    ax.set_ylim(0, 0.20)
    ax.set_title("Frozen transfer to held-out tissues", fontsize=8.5, loc="left")
    ax.text(0.98, 0.94, "dashed = worst of 6 fit tissues", transform=ax.transAxes,
            ha="right", fontsize=6.8, color="0.3")
    save(fig, "fig4_tissues")


# ----------------------------------------------------------------------------- Fig 4
def fig6_direction():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85),
                             gridspec_kw={"width_ratios": [1.35, 1]}, constrained_layout=True)
    ax = axes[0]
    rows = [
        ("Lador-314M  bilinear FFN",   0.5193, 0.5510, OURS),
        ("Lador-1.13B bilinear FFN",   0.5267, 0.5502, OURS2),
        ("MaxToki-1B  attention",      0.4977, 0.5041, EXT),
        ("Lador-314M  attention",      0.4961, 0.4644, EXT),
        ("Geneformer-30M attention",   0.4998, 0.4809, EXT),
        ("scGPT attention",            0.5023, 0.4611, EXT),
        ("Geneformer-V2 attention",    0.4884, 0.4546, EXT),
        ("Pearson (symmetric)",        0.5000, 0.5000, CLASS),
    ]
    y = np.arange(len(rows))[::-1]
    ax.barh(y + 0.19, [r[1] - 0.5 for r in rows], 0.36, left=0.5,
            color=[r[3] for r in rows], alpha=0.42)
    ax.barh(y - 0.19, [r[2] - 0.5 for r in rows], 0.36, left=0.5,
            color=[r[3] for r in rows])
    from matplotlib.patches import Patch
    handles = [Patch(fc="0.55", alpha=0.42, label="per pair"),
               Patch(fc="0.25", label="aggregated over ${\sim}652$ comparisons")]
    ax.plot([0.5052, 0.5968], [y[0] - 0.19, y[0] - 0.19], color="black", lw=1.1)
    ax.axvline(0.5, color="black", lw=0.9)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0.44, 0.615)
    ax.set_xlabel("AUROC for orienting a regulatory edge (14,141 one-way TF$\\to$TF edges)")
    ax.set_title("Only the bilinear operator encodes direction", fontsize=8.5, loc="left")
    ax.text(0.5015, y[-1], "0.5000 by construction", fontsize=6.6, va="center", color="0.35")
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.20),
              frameon=False, ncol=2, handlelength=1.1, columnspacing=1.2, fontsize=7)

    ax = axes[1]
    ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.0, 0.97, "unsupervised hierarchy, nothing told it", fontsize=8, fontweight="bold")
    ax.text(0.02, 0.845, "most upstream", fontsize=7.5, color=OURS, fontweight="bold")
    ax.text(0.02, 0.745, "FOSL2 · REL · ATF5 · ZFP36\nKLF5 · KLF2 · JUND · JUN",
            fontsize=7.5, va="top")
    ax.text(0.02, 0.585, "AP-1 and NF-$\\kappa$B immediate-early factors,\ncanonically top of cascade",
            fontsize=6.9, va="top", style="italic", color="0.35")
    ax.text(0.02, 0.425, "most downstream", fontsize=7.5, color=CLASS, fontweight="bold")
    ax.text(0.02, 0.325, "UHRF1 · BRCA2 · SSB · SNW1\nPCBD1 · REST · TFEB", fontsize=7.5, va="top")
    ax.text(0.02, 0.165, "repair, splicing and metabolic effectors",
            fontsize=6.9, va="top", style="italic", color="0.35")
    ax.text(0.02, 0.065, "abundance as a direction predictor: 0.4688 (below chance)",
            fontsize=6.9, color="0.25")
    save(fig, "fig6_direction")


# ----------------------------------------------------------------------------- Fig 5
def fig7_controls():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)

    ax = axes[0]
    x = np.arange(2)
    ax.bar([0], [379591], 0.55, color=OURS, label="real ablation")
    ax.bar([1], [293678], 0.55, color=BASE, hatch="//", ec="0.4", label="equal-norm random")
    ax.set_xticks(x); ax.set_xticklabels(["real", "random\ndirection"])
    ax.set_ylabel("'causal' circuit edges found")
    ax.set_title("77% of circuit edges are\nthe cost of deleting any vector", fontsize=8, loc="left")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(3, 3))

    ax = axes[1]
    names = ["published\nprotocol", "same features,\nmatched null", "the null\nfloor itself"]
    vals = [52.4, 9.3, 4.2]
    cols = [EXT, OURS, BASE]
    ax.bar(np.arange(3), vals, 0.6, color=cols)
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(names, fontsize=6.8)
    ax.set_ylabel("% of SAE features called biological")
    ax.set_ylim(0, 60)
    for xi, v in zip(range(3), vals):
        ax.text(xi, v + 1.2, f"{v}%", ha="center", fontsize=7)
    ax.set_title("Feature annotation under\na matched null", fontsize=8, loc="left")

    ax = axes[2]
    ax.bar([0, 1], [0.946, 0.507], 0.55, color=[CLASS, OURS])
    ax.axhline(0.5, color="black", lw=0.8, ls=":")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["argsort of\nargsort", "average\nranks"])
    ax.set_ylabel("AUROC of a 9-valued score")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Tie handling, on the same data", fontsize=8, loc="left")
    save(fig, "fig7_controls")


# ----------------------------------------------------------------------------- Fig 6
def fig8_bench():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1, 0.95]})

    ax = axes[0]
    labels = ["log1p\n+PCA", "Lador\n314M", "Lador\n1.13B", "HVG\n+PCA", "scGPT", "Gene-\nformer"]
    vals = [0.8494, 0.8384, 0.8366, 0.8163, 0.8115, 0.7911]
    cols = [CLASS, OURS, OURS2, CLASS, EXT, EXT]
    ax.bar(np.arange(6), vals, 0.62, color=cols)
    ax.set_ylim(0.75, 0.87)
    ax.set_xticks(np.arange(6))
    ax.set_xticklabels(labels, fontsize=6.2, rotation=32, ha="right",
                       rotation_mode="anchor")
    ax.set_ylabel("mean over 8 cell-level tasks")
    ax.set_title("Cell level: PCA wins", fontsize=8, loc="left")

    ax = axes[1]
    labels = ["scGPT", "Lador\n1.13B", "Lador\n314M", "Gene-\nformer", "expression\nbaseline", "random\nweights"]
    vals = [0.8452, 0.8083, 0.7976, 0.7778, 0.6448, 0.5688]
    cols = [EXT, OURS, OURS2, EXT, GRAY, BASE]
    ax.bar(np.arange(6), vals, 0.62, color=cols)
    ax.axhline(0.5, color="black", lw=0.8, ls=":")
    ax.set_ylim(0.45, 0.92)
    ax.set_xticks(np.arange(6))
    ax.set_xticklabels(labels, fontsize=6.2, rotation=32, ha="right",
                       rotation_mode="anchor")
    ax.set_ylabel("mean AUROC over 4 gene-level tasks")
    ax.set_title("Gene level, layer chosen on gene tasks", fontsize=8, loc="left")

    ax = axes[2]
    sizes = [52.4, 315.2, 1135.9]
    cell = [0.7799, 0.8384, 0.8366]
    gene = [0.7243, 0.7976, 0.8083]
    ax.semilogx(sizes, cell, "o-", color=OURS, lw=1.4, ms=4.5, label="cell tasks")
    ax.semilogx(sizes, gene, "s-", color=OURS2, lw=1.4, ms=4.5, label="gene tasks")
    ax.scatter([52.4], [0.7815], s=18, facecolor="white", edgecolor=OURS, lw=1.0, zorder=4)
    ax.scatter([52.4], [0.6563], s=18, marker="s", facecolor="white",
               edgecolor=OURS2, lw=1.0, zorder=4)
    ax.text(56, 0.663, "52M at 1M cells", fontsize=6.2, color="0.35", va="center")
    ax.text(52.4, 0.845, "52M points are\nundertrained\n(2-13 tok/param)", fontsize=5.6,
            color="0.45", ha="left", va="top", linespacing=1.3)
    ax.set_xlabel("parameters (M)")
    ax.set_ylabel("mean score")
    ax.set_title("Where scale still pays", fontsize=8, loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.set_xticks([52.4, 315.2, 1135.9])
    ax.set_xticklabels(["52M", "314M", "1.13B"])
    ax.minorticks_off()
    save(fig, "fig8_bench")


# ----------------------------------------------------------------------------- Fig 7
def fig5_ceiling():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    # every row from papalexi_perturb2.json, the one run that contains the 1.13B arms
    rows = [("Lador-314M\nattention",  0.7232, (0.660, 0.773), ORANGE),
            ("Lador-314M\nFFN",        0.6896, (0.638, 0.730), OURS2),
            ("co-\nexpression",        0.6841, (0.638, 0.732), GRAY),
            ("Lador-1.13B\nFFN",       0.6662, (0.620, 0.704), OURS2),
            ("scGPT\nattention",       0.6654, (0.615, 0.715), BLUE),
            ("Lador-1.13B\nattention", 0.6246, (0.589, 0.658), TAUPE),
            ("MaxToki\nattention",     0.5840, (0.538, 0.626), BLUE),
            ("random",                 0.4975, (0.492, 0.502), BASE)]
    vals = [r[1] for r in rows]
    err = [[r[1] - r[2][0] for r in rows], [r[2][1] - r[1] for r in rows]]
    ax.bar(np.arange(len(rows)), vals, 0.62, yerr=err, color=[r[3] for r in rows],
           error_kw=dict(lw=0.9, capsize=2, ecolor="0.35"))
    ax.axhline(0.7986, color=ORANGE, lw=1.4, ls="--")
    ax.text(len(rows) - 0.55, 0.806, "attenuation ceiling 0.799", ha="right", fontsize=6.8,
            color=ORANGE, fontweight="bold")
    ax.axhline(0.5, color=NIGHT, lw=0.9, ls=":")
    ax.set_ylim(0.42, 0.86)
    ax.set_xticks(np.arange(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], fontsize=5.7, rotation=32, ha="right",
                       rotation_mode="anchor")
    ax.set_ylabel("AUROC vs measured $|\\Delta E|$")
    ax.set_title("Papalexi: near the ceiling, not near chance", fontsize=8, loc="left")

    ax = axes[1]
    ax.bar([0, 1], [0.09, 0.7986], 0.5, color=[GRAY, ORANGE])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Replogle K562\n(460 scored TFs)", "Papalexi\n(13 TFs)"])
    ax.set_ylabel("split-half attenuation ceiling")
    ax.set_ylim(0, 0.9)
    for xi, (c, s) in zip([0, 1], [(0.09, "best method ~0.52"), (0.7986, "best method 0.7232")]):
        ax.text(xi, c + 0.03, s, ha="center", fontsize=6.8)
    ax.set_title("The benchmark trade-off: many TFs or a real ceiling", fontsize=8, loc="left")
    save(fig, "fig5_ceiling")


if __name__ == "__main__":
    fig1_architecture()
    fig2_orthogonal()
    fig3_board()
    fig4_tissues()
    fig6_direction()
    fig7_controls()
    fig8_bench()
    fig5_ceiling()
