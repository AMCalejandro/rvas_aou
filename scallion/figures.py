import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
from matplotlib.transforms import blended_transform_factory
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

from utils.io import ensure_parent_dir, open_file
from utils.plotting import (
    FS_ANNOT,
    FS_LABEL,
    FS_PANEL,
    LW_AXIS,
    LW_DATA,
    LW_REF,
    MM,
    C_GREY,
    C_GREY_LIGHT,
    C_INK,
    C_LOF,
    C_OPP,
    C_SEQ4,
    WIDTH_2COL,
    panel_label,
    save_figure,
    spread_labels,
    use_style,
    wilson,
)
from utils.resources import (
    AM_BENIGN,
    AM_PATH,
    CLASS_COLS,
    GOF_LIKE,
    PLOF_LIKE,
    SCORE,
    get_scallion_null_path,
    get_scallion_results_path,
    get_scallion_table_path,
)
from utils.scallion import DELTA, load_annotated, load_eb_prior, load_gene_summary

FIG_DIR = get_scallion_results_path("figures", "").rstrip("/")
FIG1_H, FIG2_H = 120 * MM, 120 * MM                 # main figures, double column (183 mm)
EXT1_H, EXT2_H, EXT3_H, EXT4_H = 58 * MM, 140 * MM, 72 * MM, 135 * MM
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")
C_LOF_TINT = "#eeb38a"                              # lighter vermilion: same direction, smaller score

# Fig. 1a: the cartoon. Illustrative inputs, made up, not data: one gene with five traits.
CARTOON_DELTAS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
CARTOON_PRIOR = np.array([0.004, 0.008, 0.873, 0.054, 0.061])   # rounded shape of the fitted prior
CARTOON_BETA_LOF = np.array([-0.80, -0.55, 0.40, -0.70, -0.35])
CARTOON_SE_LOF = np.full(5, 0.08)
CARTOON_R = np.array([[1.0, 0.6, -0.2, 0.5, 0.3],
                      [0.6, 1.0, -0.1, 0.4, 0.2],
                      [-0.2, -0.1, 1.0, -0.3, 0.0],
                      [0.5, 0.4, -0.3, 1.0, 0.3],
                      [0.3, 0.2, 0.0, 0.3, 1.0]])
CARTOON_VARIANTS = [   # label, colour, delta it is drawn around, missense estimates, standard error
    ("LoF-like", C_LOF, 1.0, np.array([-0.88, -0.45, 0.47, -0.60, -0.45]), 0.25),
    ("No shared effect", C_GREY, 0.0, np.array([0.10, -0.12, -0.08, 0.12, 0.05]), 0.40),
    ("Opposite", C_OPP, -1.0, np.array([0.72, 0.62, -0.30, 0.78, 0.30]), 0.20),
]
SIGN_COLOUR = {-1.0: C_OPP, -0.5: C_OPP, 0.0: C_GREY, 0.5: C_LOF, 1.0: C_LOF}
CARTOON_X, CARTOON_Y = 3.0, 62.0                    # mm: lower-left corner of the cartoon in Fig. 1
ROWS_Y, ROW_H = [35.5, 20.5, 5.5], 11               # mm, inside the cartoon: the three variant rows

# Fig. 1b: PCSK9 variants (scallion/build_tables.py --pcsk9-per-trait)
PCSK9_STYLE = {"N157K": (C_LOF, -0.012), "R46L": (C_LOF_TINT, 0.0), "E40K": (C_OPP, 0.012)}   # colour, x offset

# Extended Data Fig. 1a: classes from delta = -1 (left) to +1 (right)
CLASS_LAB = ["−1\nOpposite", "−0.5\nPartial", "0\nNone", "+0.5\nPartial", "+1\nLoF-like"]
CLASS_C = [C_OPP, C_OPP, C_GREY, C_LOF, C_LOF]      # hue = direction of effect; position gives the size

# score intervals (Fig. 2b, Extended Data Fig. 2b)
BINS = [-1.01, -0.25, -0.05, 0.05, 0.25, 0.5, 0.75, 1.01]
BIN_LAB = ["below\n−0.25", "−0.25\n−0.05", "−0.05\n0.05", "0.05\n0.25", "0.25\n0.5", "0.5\n0.75", "above\n0.75"]
# tick labels of the score intervals (BIN_LAB stays the key written to the tables)
BIN_SHOW = ["< −0.25", "−0.25 to\n−0.05", "−0.05 to\n0.05", "0.05 to\n0.25", "0.25 to\n0.5", "0.5 to\n0.75", "> 0.75"]
# hue = direction of effect only: the opposite-direction interval is blue, the two LoF-like intervals are vermilion
BIN_C = [C_OPP, C_GREY, C_GREY, C_GREY, C_GREY, C_LOF, C_LOF]

# Extended Data Fig. 4
MIN_HQ = 50                                         # informative variants a gene needs for the per-gene panels
SHOW = ["ALPL", "SLC22A12", "GCK", "GPT", "LDLR", "MC4R", "CASR", "BRCA2", "PCSK9", "APOB", "HNF1A", "HBB"]
LABEL = ["ALPL", "SLC22A12", "GCK", "MIP", "GPT", "GOT1", "MC4R", "LDLR"]   # the six highest shares, and two examples

# lollipops (Fig. 2c-d, Extended Data Fig. 3)
# gene -> {variant: offset of the label from its point (dx, dy in points)}; the label is right-aligned
# for dx < 0, centred for dx = 0 and left-aligned for dx > 0
ANNOT = {
    "PCSK9": {"R46L": (8, 10), "R237W": (4, 11), "S462P": (8, 10), "E498K": (6, 9), "N157K": (-6, 9),
              "E40K": (9, 0), "D129G": (-9, -4), "E197K": (9, -7), "D374Y": (9, -10)},
    "CASR": {"T151M": (9, -3), "H766Q": (9, 0), "N855S": (9, -3), "E297K": (5, 9), "R185Q": (-5, 9),
             "R680H": (8, 10)},
    "MC4R": {"R165Q": (-5, 9), "C271Y": (5, 9)},
    "LDLR": {"E101K": (-4, 9), "P685L": (5, 9), "C313Y": (0, 9), "S849L": (-9, -5), "C261Y": (9, -4)},
}
N_TRAITS = {"PCSK9": 8, "CASR": 1, "MC4R": 31, "LDLR": 21}          # traits the gene was scored on
C_STEM, C_UNLAB = "#d0d0d0", "#a6a6a6"             # variants without a ClinVar B/LB/LP/P assertion
AC_KEY = [1, 10, 100, 1000]

# numbers for the text
N_BOOT_GENE = 1000
N_BOOT_AUC = 2000                  # gene resamples of the AUROC intervals (Extended Data Fig. 2a)


def table_path(name):
    path = get_scallion_results_path("tables", name)
    ensure_parent_dir(path)
    return path


def write_json(obj, name):
    with open_file(table_path(name), "w") as f:
        json.dump(obj, f, indent=1, default=float)
    print(json.dumps(obj, indent=1, default=float))


def mm_axes(fig, x, y, w, h):
    """Axes placed in millimetres from the lower-left corner of the figure."""
    W, H = fig.get_size_inches() / MM
    return fig.add_axes([x / W, y / H, w / W, h / H])


def labelled(hq):
    """Classified variants with y as 0/1."""
    lab = hq[hq.y.notna()].copy()
    lab["y"] = lab.y.astype(int)
    return lab


# ---------------------------------------------------------------------------
# Fig. 1a: how Scallion scores a missense variant (illustrative values)
# ---------------------------------------------------------------------------
def cartoon_posterior(b, s):
    """Posterior over the five deltas under the Scallion likelihood, for the made-up inputs."""
    S, D = np.diag(np.full(5, s)), np.diag(CARTOON_SE_LOF)
    ll = []
    for d in CARTOON_DELTAS:
        cov = S @ CARTOON_R @ S + d ** 2 * D @ CARTOON_R @ D
        r = b - d * CARTOON_BETA_LOF
        ll.append(-0.5 * (r @ np.linalg.solve(cov, r) + np.linalg.slogdet(cov)[1]))
    w = np.log(CARTOON_PRIOR) + np.array(ll)
    p = np.exp(w - w.max())
    return p / p.sum()


def cartoon_axes(fig, x, y, w, h):
    return mm_axes(fig, CARTOON_X + x, CARTOON_Y + y, w, h)


def cartoon_text(fig, x, y, s, **kw):
    W, H = fig.get_size_inches() / MM
    kw.setdefault("fontsize", FS_ANNOT)
    return fig.text((CARTOON_X + x) / W, (CARTOON_Y + y) / H, s, **kw)


def cartoon_arrow(fig, x0, x1, y):
    W, H = fig.get_size_inches() / MM
    x0, x1, y = (CARTOON_X + x0) / W, (CARTOON_X + x1) / W, (CARTOON_Y + y) / H
    fig.patches.append(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=7, lw=0.8, color=C_INK))


def cartoon_header(fig, x, y, number, s):
    cartoon_text(fig, x, y, number, fontsize=FS_LABEL, fontweight="bold", va="baseline")
    cartoon_text(fig, x + 3.2, y, s, fontsize=FS_LABEL, va="baseline")


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def gene_cartoon(ax):
    """Exons on a line; pLoF variants (crosses) above, the three missense variants below."""
    ax.set_xlim(0, 100)
    ax.set_ylim(-6, 6)
    ax.axis("off")
    ax.plot([2, 98], [0, 0], color=C_INK, lw=0.6, zorder=1)
    for x0, w in [(4, 9), (20, 12), (38, 8), (52, 14), (72, 9), (86, 10)]:
        ax.add_patch(Rectangle((x0, -1.6), w, 3.2, facecolor=C_GREY_LIGHT, edgecolor=C_INK, lw=0.5, zorder=2))
    for x in [9, 26, 43, 58, 63, 77, 90]:
        ax.plot([x, x], [1.6, 4.3], color=C_INK, lw=0.6)
        ax.scatter([x], [4.7], marker="X", s=12, color=C_INK, lw=0, zorder=3)
    for x, v in zip([30, 55, 80], CARTOON_VARIANTS):
        ax.plot([x, x], [-1.6, -4.3], color=v[1], lw=0.6)
        ax.scatter([x], [-4.7], s=10, color=v[1], lw=0, zorder=3)


def trait_profile(ax, values, errors, colour, ghost=None, trait_numbers=False):
    """Effects across the five traits, points with 95% intervals around a zero line."""
    x = np.arange(5)
    ax.axhline(0, color=C_GREY_LIGHT, lw=LW_REF, zorder=0)
    if ghost is not None:
        ax.scatter(x, ghost, s=16, facecolor="none", edgecolor=C_GREY, lw=0.6, zorder=2)
    ax.errorbar(x, values, yerr=1.96 * errors, fmt="none", ecolor=colour, elinewidth=0.8, zorder=3)
    ax.scatter(x, values, s=13, color=colour, lw=0, zorder=4)
    ax.set_xlim(-0.6, 4.6)
    ax.set_ylim(-1.45, 1.45)
    bare(ax)
    if trait_numbers:
        for i in x:
            ax.text(i, -1.45, str(i + 1), fontsize=FS_ANNOT - 1, color=C_GREY, ha="center", va="top")


def cartoon_posterior_bars(ax, p, bottom):
    """Posterior over delta as bars, its mean (the Scallion score) as a triangle."""
    ax.bar(CARTOON_DELTAS, p, width=0.36, color=[SIGN_COLOUR[d] for d in CARTOON_DELTAS], lw=0, zorder=2)
    score = float(p @ CARTOON_DELTAS)
    ax.scatter([score], [1.16], marker="v", s=22, color=C_INK, lw=0, zorder=4, clip_on=False)
    right = score > 0.5
    ax.text(score + (-0.1 if right else 0.1), 1.16, f"{score:+.2f}".replace("-", "−"), fontsize=FS_ANNOT,
            va="center", ha="right" if right else "left")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 1])
    ax.spines["left"].set_bounds(0, 1)
    ax.set_xticks(CARTOON_DELTAS)
    ax.set_xticklabels(["−1", "−0.5", "0", "+0.5", "+1"] if bottom else [])


def scallion_cartoon(fig):
    """Fig. 1a, drawn in millimetres inside a 180 x 58 mm block whose corner is (CARTOON_X, CARTOON_Y)."""
    # 1. pLoF variants of a gene and their effects on the traits
    cartoon_header(fig, 3, 53.5, "1", "pLoF variants of one gene")
    gene_cartoon(cartoon_axes(fig, 3, 41, 44, 9))
    cartoon_text(fig, 3.5, 38.5, "pLoF effect on each trait", va="top")
    trait_profile(cartoon_axes(fig, 6, 17, 38, 18), CARTOON_BETA_LOF, CARTOON_SE_LOF, C_INK, trait_numbers=True)
    cartoon_text(fig, 25, 12.5, "Traits of the gene", ha="center", va="top")
    ax = cartoon_axes(fig, 6, 1.5, 7, 7)
    ax.imshow(np.abs(CARTOON_R), cmap="Greys", vmin=0, vmax=1.4)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(LW_AXIS)
    cartoon_text(fig, 15, 5, "traits are correlated;\nboth sets of effects are uncertain", va="center", color=C_GREY)
    cartoon_arrow(fig, 48, 54, 26)

    # 2. missense variants of the same gene, against delta x the pLoF effects
    x0 = 57
    cartoon_header(fig, x0, 53.5, "2", "Its missense variants, same traits")
    ax = cartoon_axes(fig, x0, 48.5, 60, 3)
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    ax.scatter([2], [0.5], s=13, color=C_INK, lw=0)
    ax.text(5, 0.5, "missense effect", fontsize=FS_ANNOT, va="center")
    ax.scatter([45], [0.5], s=16, facecolor="none", edgecolor=C_GREY, lw=0.6)
    ax.text(48, 0.5, "δ × pLoF effect", fontsize=FS_ANNOT, va="center")
    for i, ((label, colour, d, b, s), y0) in enumerate(zip(CARTOON_VARIANTS, ROWS_Y)):
        trait_profile(cartoon_axes(fig, x0 + 26, y0, 30, ROW_H), b, np.full(5, s), colour,
                      ghost=d * CARTOON_BETA_LOF, trait_numbers=(i == 2))
        cartoon_text(fig, x0 + 24, y0 + ROW_H / 2 + 1.6, label, color=C_INK if colour == C_GREY else colour,
                     ha="right", va="center")
        cartoon_text(fig, x0 + 24, y0 + ROW_H / 2 - 1.6, "δ ≈ " + {1.0: "+1", 0.0: "0", -1.0: "−1"}[d],
                     color=C_GREY, ha="right", va="center")
    cartoon_arrow(fig, 115, 125, 26)

    # the prior, estimated once from all variants, small above the arrow into step 3
    ax = cartoon_axes(fig, 114.5, 29, 11, 7)
    ax.bar(CARTOON_DELTAS, CARTOON_PRIOR, width=0.36, color=[SIGN_COLOUR[d] for d in CARTOON_DELTAS], lw=0)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(0, 1)
    bare(ax)
    ax.spines["bottom"].set_visible(True)
    cartoon_text(fig, 120, 37, "prior,\nall variants", ha="center", va="bottom", color=C_GREY)

    # 3. posterior over delta and its mean, the Scallion score
    x0 = 137
    cartoon_header(fig, x0 - 10, 53.5, "3", "Which multiple δ of the pLoF effect?")
    for i, (v, y0) in enumerate(zip(CARTOON_VARIANTS, ROWS_Y)):
        ax = cartoon_axes(fig, x0, y0 + 0.5, 34, ROW_H - 1.5)
        cartoon_posterior_bars(ax, cartoon_posterior(v[3], v[4]), bottom=(i == 2))
        if i == 1:
            ax.set_ylabel("Posterior", fontsize=FS_ANNOT, labelpad=1)
    ax.set_xlabel("δ   (▼ posterior mean = Scallion score)", fontsize=FS_ANNOT, labelpad=1.5)


# ---------------------------------------------------------------------------
# panels of Fig. 1 and Extended Data Fig. 1
# ---------------------------------------------------------------------------
def pcsk9_panel(ax):
    """Fig. 1b: missense against combined pLoF effect, trait by trait, three PCSK9 variants."""
    t = pd.read_csv(get_scallion_table_path("pcsk9_per_trait"), sep="\t")
    xx = np.array([-1.12, 0.42])
    for slope, c, lab, va in [(1.0, C_LOF, "+1", "bottom"), (0.5, C_LOF_TINT, "+0.5", "top"), (-1.0, C_OPP, "−1", "center")]:
        ax.plot(xx, slope * xx, color=c, lw=LW_REF, zorder=1)
        ax.text(xx[1] + 0.02, slope * xx[1], lab, color=c, fontsize=FS_ANNOT, ha="left", va=va)
    ax.axhline(0, color=C_GREY_LIGHT, lw=LW_REF, zorder=0)
    ax.axvline(0, color=C_GREY_LIGHT, lw=LW_REF, zorder=0)
    handles = []
    for v, d in t[t.used].groupby("protein_variant", sort=False):
        c, dx = PCSK9_STYLE[v]
        ax.errorbar(d.BETA_meta + dx, d.BETA, yerr=1.96 * d.SE, fmt="o", color=c, ms=2.8, mec="white", mew=0.3,
                    elinewidth=0.6, capsize=0, zorder=3)
        handles.append(Line2D([], [], ls="none", marker="o", ms=3.2, color=c,
                              label=f"{v}  {d[SCORE].iloc[0]:.2f}".replace("-", "−")))
    ax.legend(handles=handles, loc="upper right", title="Variant, score", title_fontsize=FS_ANNOT,
              alignment="left", handletextpad=0.2)
    ax.set_xlim(-1.2, 0.62)
    ax.spines["bottom"].set_bounds(-1.2, 0.42)
    ax.set_ylim(-2.1, 4.1)
    ax.set_xticks([-1, -0.5, 0])
    ax.set_yticks([-2, -1, 0, 1, 2, 3, 4])
    ax.set_xlabel("Combined pLoF effect")
    ax.set_ylabel("Missense effect (95% interval)")


def score_distribution_panel(ax, df, hq):
    """Fig. 1c. Grey = all variants; a hue only on the two tails the text is about."""
    bins = np.linspace(-1, 1, 81)                    # 0.025 wide; both cut-offs fall on bin edges
    kw = dict(bins=bins, histtype="stepfilled", lw=0)
    ax.hist(df[SCORE], color=C_GREY_LIGHT, label=f"All scored (n = {len(df):,})", **kw)
    ax.hist(hq[SCORE], color=C_GREY, label=f"Informative (n = {len(hq):,})", **kw)
    lof, opp = hq[hq[SCORE] > PLOF_LIKE], hq[hq[SCORE] < GOF_LIKE]
    ax.hist(lof[SCORE], color=C_LOF, **kw)
    ax.hist(opp[SCORE], color=C_OPP, **kw)
    ax.set_yscale("log")
    ax.set_ylim(1, 6e5)
    ax.set_xlim(-1.03, 1.03)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.yaxis.set_minor_locator(NullLocator())
    pm = load_eb_prior() @ DELTA
    ax.annotate("Prior mean", xy=(pm, 9e4), xytext=(pm + 0.3, 2.2e5), ha="left", va="center", fontsize=FS_ANNOT,
                arrowprops=dict(arrowstyle="-", lw=LW_REF, color=C_INK, shrinkA=4, shrinkB=0))
    ax.text((PLOF_LIKE + 1) / 2, 3.5e3, f"LoF-like\n> {PLOF_LIKE:g}\nn = {len(lof):,}",
            ha="center", va="bottom", fontsize=FS_ANNOT, linespacing=1.15)
    ax.text((GOF_LIKE - 1) / 2, 3.5e2, f"Opposite\n< {GOF_LIKE:g}\nn = {len(opp):,}".replace("-", "−"),
            ha="center", va="bottom", fontsize=FS_ANNOT, linespacing=1.15)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.06), handleheight=0.8)
    ax.set_xlabel("Scallion score (posterior mean of δ)")
    ax.set_ylabel("Missense variants")


def shuffled_null_panel(ax, stats):
    """Fig. 1d: observed vs shuffled-trait null, all multi-trait genes (tables of scallion/shuffled_null.py:
    derangements of the reference pLoF effects across the traits of a gene, production likelihood)."""
    by = pd.read_csv(get_scallion_null_path("by_threshold"), sep="\t")
    by = by[(by.set == "all") & (by.stratum == "all") & (by.side == "gt")].sort_values("threshold")
    curve = by[by.threshold.round(4).isin(np.round(np.linspace(0.1, 0.95, 35), 4))]
    ax.plot(curve.threshold, curve.null_pct, color=C_GREY)
    ax.plot(curve.threshold, curve.observed_pct, color=C_LOF)
    for t in (0.25, 0.5, 0.75):
        row = by[np.isclose(by.threshold, t)].iloc[0]
        rt, nt = row.observed_pct, row.null_pct
        stats[f"real_over_null_gt_{t}"] = round(float(row.ratio), 2)
        stats[f"real_over_null_gt_{t}_ci"] = [round(float(row.ratio_ci_low), 2), round(float(row.ratio_ci_high), 2)]
        ax.plot([t, t], [nt * 1.12, rt / 1.12], color=C_INK, lw=LW_REF, solid_capstyle="butt")
        ax.text(t + 0.012, np.sqrt(rt * nt), f"{row.ratio:.1f}×", fontsize=FS_ANNOT, va="center", ha="left")
    stats["null_genes"], stats["null_variants"] = int(by.n_genes.iloc[0]), int(by.n_variants.iloc[0])
    ax.text(0.62, 3.0, "Observed", fontsize=FS_ANNOT, ha="left", va="bottom")
    ax.text(0.12, 0.32, "pLoF effects shuffled\nacross traits", fontsize=FS_ANNOT, ha="left", va="top",
            linespacing=1.15)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 30)
    ax.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 5, 10, 20]))
    ax.yaxis.set_major_formatter(PLAIN)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.08, 0.97)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Scallion score threshold")
    ax.set_ylabel("Variants above threshold (%)")


def class_mass(hq):
    """Mean posterior probability of each class over the informative variants, in DELTA order (+1 to -1), %."""
    return hq[CLASS_COLS].mean().to_numpy() * 100


def posterior_mass_panel(ax, hq):
    """Extended Data Fig. 1a. Points, not bars: on a logarithmic axis a bar's length has no meaning."""
    mass = class_mass(hq)[::-1]                      # delta from -1 (left) to +1 (right)
    ax.scatter(range(5), mass, s=22, c=CLASS_C, zorder=3, clip_on=False)
    for i, m in enumerate(mass):
        ax.annotate(f"{m:.1f}", (i, m), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                    fontsize=FS_ANNOT)
    ax.set_yscale("log")
    ax.set_ylim(0.2, 300)
    ax.yaxis.set_major_locator(FixedLocator([1, 10, 100]))
    ax.yaxis.set_major_formatter(PLAIN)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(-0.5, 4.5)
    ax.set_xticks(range(5), CLASS_LAB)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlabel("Effect class δ (missense relative to pLoF effect)")
    ax.set_ylabel("Posterior mass (%)")


def informative_share_panel(ax, df):
    """Extended Data Fig. 1b: what makes a variant informative."""
    ac_bins = [0, 1.5, 2.5, 5.5, 10.5, 1e9]
    ac_lab = ["1", "2", "3–5", "6–10", ">10"]
    tr_bins, tr_lab = [0, 1, 3, 10, 1e9], ["1 trait", "2–3 traits", "4–10 traits", ">10 traits"]
    df = df.assign(ac_bin=pd.cut(df.mean_AC, ac_bins, labels=ac_lab), tr_bin=pd.cut(df.traits_used, tr_bins, labels=tr_lab))
    tab = df.groupby(["tr_bin", "ac_bin"], observed=True).hq.agg(["mean", "size"])
    ends = []
    for c, t in zip(C_SEQ4, tr_lab):
        y = tab.loc[t, "mean"].to_numpy() * 100
        ax.plot(range(5), y, "-o", color=c, ms=3, mec="white", mew=0.4, clip_on=False)
        ends.append(y[-1])
    for t, y in zip(tr_lab, spread_labels(ends, min_gap=6.5)):
        ax.text(4.15, y, t, fontsize=FS_ANNOT, va="center", ha="left")
    ax.set_xticks(range(5), ac_lab)
    ax.set_xlim(-0.25, 5.6)
    ax.spines["bottom"].set_bounds(-0.25, 4.25)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Allele count in UK Biobank", x=2.25 / 5.85)       # centred on the data, not the labels
    ax.set_ylabel("Informative variants (%)")
    tab.reset_index().to_csv(table_path("fig1c_informative_by_ac_traits.tsv"), sep="\t", index=False)


def null_by_traits_panel(ax):
    """Extended Data Fig. 1c: observed-to-shuffled ratio above 0.5 by the number of traits of the gene."""
    by = pd.read_csv(get_scallion_null_path("by_threshold"), sep="\t")
    by = by[(by.set == "all") & (by.side == "gt") & np.isclose(by.threshold, PLOF_LIKE)].set_index("stratum")
    strata = ["2 traits", "3-5 traits", ">5 traits", "all"]
    shown = ["2", "3–5", ">5", "All"]
    r = by.loc[strata]
    x = np.array([0, 1, 2, 3.4])
    c = [C_LOF] * 3 + [C_INK]
    ax.axhline(1, color=C_GREY, lw=LW_REF, ls=(0, (3, 2)), zorder=0)
    for xi, ci, row in zip(x, c, r.itertuples()):
        ax.errorbar(xi, row.ratio, yerr=[[row.ratio - row.ratio_ci_low], [row.ratio_ci_high - row.ratio]], fmt="o",
                    color=ci, ms=3.5, elinewidth=LW_DATA, capsize=0)
        ax.text(xi + 0.14, row.ratio, f"{row.ratio:.1f}×", fontsize=FS_ANNOT, va="center", ha="left")
    ax.set_yscale("log")
    ax.set_ylim(0.8, 10)
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(PLAIN)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(x, [f"{s}\n({int(n)})" for s, n in zip(shown, r.n_genes)])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.5, 4.0)
    ax.set_xlabel("Traits of the gene (number of genes)")
    ax.set_ylabel("Observed / shuffled, score > 0.5")
    print(r[["n_genes", "n_variants", "observed_pct", "null_pct", "ratio", "ratio_ci_low", "ratio_ci_high"]].round(3)
          .to_string())


# ---------------------------------------------------------------------------
# Fig. 1
# ---------------------------------------------------------------------------
def fig1_scallion_score():
    """Fig. 1: the model (cartoon), PCSK9 in real data, the score distribution, the shuffled-trait control."""
    use_style()
    df = load_annotated()
    hq = df[df.hq]
    fig = plt.figure(figsize=(WIDTH_2COL, FIG1_H))
    stats = {"class_mass_hq_pct": dict(zip(CLASS_COLS, class_mass(hq).round(2)))}

    scallion_cartoon(fig)
    W, H = fig.get_size_inches() / MM
    fig.text(1 / W, (CARTOON_Y + 53.5) / H, "a", fontsize=FS_PANEL, fontweight="bold", va="baseline")

    ax = mm_axes(fig, 14, 10, 42, 43)
    pcsk9_panel(ax)
    panel_label(ax, "b", dx=-34)

    ax = mm_axes(fig, 75, 10, 52, 43)
    score_distribution_panel(ax, df, hq)
    panel_label(ax, "c", dx=-30)

    ax = mm_axes(fig, 141, 10, 39, 43)
    shuffled_null_panel(ax, stats)
    panel_label(ax, "d", dx=-28)

    save_figure(fig, "fig1_scallion_score", FIG_DIR)

    q = lambda s: s.quantile([.05, .25, .5, .75, .95, .99]).round(3).to_dict()
    summ = pd.DataFrame({
        "all": {"n": len(df), "genes": df.gene_symbol.nunique(), "mean": df[SCORE].mean(), **q(df[SCORE]),
                "pct_gt_0.5": (df[SCORE] > .5).mean() * 100, "pct_lt_-0.25": (df[SCORE] < GOF_LIKE).mean() * 100,
                "n_gt_0.5": (df[SCORE] > .5).sum(), "n_lt_-0.25": (df[SCORE] < GOF_LIKE).sum()},
        "informative": {"n": len(hq), "genes": hq.gene_symbol.nunique(), "mean": hq[SCORE].mean(), **q(hq[SCORE]),
                        "pct_gt_0.5": (hq[SCORE] > .5).mean() * 100, "pct_lt_-0.25": (hq[SCORE] < GOF_LIKE).mean() * 100,
                        "n_gt_0.5": (hq[SCORE] > .5).sum(), "n_lt_-0.25": (hq[SCORE] < GOF_LIKE).sum()}}).T
    summ.to_csv(table_path("fig1_score_summary.tsv"), sep="\t")
    with open_file(table_path("fig1_stats.json"), "w") as f:
        pd.Series(stats).to_json(f, indent=1)
    print(summ.T.to_string()); print(stats)
    print("singletons %", (df.mean_AC < 1.5).mean() * 100, "single-trait variants %", (df.traits_used == 1).mean() * 100)
    print("genes with >=1 HQ variant > 0.5:", hq[hq[SCORE] > .5].gene_symbol.nunique())


# ---------------------------------------------------------------------------
# Extended Data Fig. 1
# ---------------------------------------------------------------------------
def ext_fig1_score_properties():
    """Extended Data Fig. 1: posterior mass by class, what makes a variant informative, the shuffled-trait
    control by number of traits."""
    use_style()
    df = load_annotated(columns=["hq", "mean_AC", "traits_used"] + CLASS_COLS)
    fig = plt.figure(figsize=(WIDTH_2COL, EXT1_H))
    gs = fig.add_gridspec(1, 3, left=0.065, right=0.985, bottom=0.215, top=0.92, wspace=0.42,
                          width_ratios=[1.05, 1.05, 0.9])
    ax = fig.add_subplot(gs[0, 0])
    posterior_mass_panel(ax, df[df.hq])
    panel_label(ax, "a")
    ax = fig.add_subplot(gs[0, 1])
    informative_share_panel(ax, df)
    panel_label(ax, "b")
    ax = fig.add_subplot(gs[0, 2])
    null_by_traits_panel(ax)
    panel_label(ax, "c")
    save_figure(fig, "extended_data_fig1_score_properties", FIG_DIR)


# ---------------------------------------------------------------------------
# panels of Fig. 2 and Extended Data Fig. 2
# ---------------------------------------------------------------------------
def auc_gene_ci(d, col, seed=0):
    """Pooled AUROC and within-gene AUROC (mean of per-gene AUROCs weighted by the number of
    P/LP x B/LB pairs), each with a percentile interval from N_BOOT_AUC resamples of genes; a
    resampled gene brings all its variants."""
    d = d.dropna(subset=[col]).reset_index(drop=True)
    y, s = d.y.to_numpy().astype(int), d[col].to_numpy(float)
    idx = [np.asarray(ix) for ix in d.groupby("gene_symbol", sort=True).indices.values()]
    w = np.array([y[ix].sum() * (len(ix) - y[ix].sum()) for ix in idx], float)
    a = np.array([_auc(y[ix], s[ix]) if wi > 0 else 0.0 for ix, wi in zip(idx, w)])
    rng = np.random.default_rng(seed)
    pooled, within = [], []
    for _ in range(N_BOOT_AUC):
        g = rng.integers(0, len(idx), len(idx))
        i = np.concatenate([idx[j] for j in g])
        if 0 < y[i].sum() < len(i):
            pooled.append(_auc(y[i], s[i]))
        if w[g].sum() > 0:
            within.append((a[g] * w[g]).sum() / w[g].sum())
    lo, hi = np.percentile(pooled, [2.5, 97.5])
    wlo, whi = np.percentile(within, [2.5, 97.5])
    return dict(auroc=_auc(y, s), lo=lo, hi=hi, n=len(d), n_path=int(y.sum()),
                within_gene=(a * w).sum() / w.sum(), within_lo=wlo, within_hi=whi,
                n_genes=len(idx), n_genes_both_classes=int((w > 0).sum()))


def share_bars(ax, frac, lo, hi, n, ymax):
    """Shares by score interval with Wilson intervals and the number of variants above each bar."""
    x = np.arange(len(frac))
    ax.bar(x, frac * 100, color=BIN_C, width=0.72)
    ax.errorbar(x, frac * 100, yerr=[(frac - lo) * 100, (hi - frac) * 100], fmt="none", ecolor=C_INK,
                elinewidth=LW_REF, capsize=1.5, capthick=LW_REF)
    for i, (k, h) in enumerate(zip(n, hi)):
        ax.text(i, h * 100 + ymax * 0.02, f"{int(k):,}", ha="center", va="bottom", fontsize=FS_ANNOT)
    ax.set_xticks(x, BIN_SHOW)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.6, len(frac) - 0.4)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Scallion score")


def clinvar_violin_panel(ax, hq):
    """Fig. 2a: score by ClinVar class (grey ramp: the classes are ordered, not directions of effect)."""
    order = ["Benign", "Likely_benign", "Likely_pathogenic", "Pathogenic"]
    shown = ["Benign", "Likely\nbenign", "Likely\npathogenic", "Pathogenic"]
    data = [hq.loc[hq.CLNSIG_mapped == k, SCORE].to_numpy() for k in order]
    parts = ax.violinplot(data, positions=range(4), widths=0.85, showextrema=False, bw_method=0.15)
    for body in parts["bodies"]:
        body.set_facecolor(C_GREY_LIGHT); body.set_alpha(1); body.set_edgecolor("none")
    for i, d in enumerate(data):
        q1, m, q3 = np.percentile(d, [25, 50, 75])
        ax.plot([i, i], [q1, q3], color=C_INK, lw=1.5, solid_capstyle="butt")
        ax.plot(i, m, "o", color="white", mec=C_INK, mew=0.6, ms=3.2, zorder=3)
    ax.axhline(PLOF_LIKE, color=C_INK, lw=LW_REF, ls=(0, (3, 2)), zorder=0)
    ax.text(-0.45, PLOF_LIKE + 0.03, "LoF-like", fontsize=FS_ANNOT, ha="left", va="bottom")
    ax.set_xticks(range(4), [f"{k}\nn = {len(d):,}" for k, d in zip(shown, data)])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(-1.03, 1.03)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_ylabel("Scallion score")


def clinvar_share_panel(ax, hq):
    """Fig. 2b: P/LP share by score interval."""
    hq = hq.assign(bin=pd.cut(hq[SCORE], BINS, labels=BIN_LAB))
    t = hq.groupby("bin", observed=False).y.agg(["sum", "size"])
    t["frac"] = t["sum"] / t["size"]
    ci = np.array([wilson(k, n) for k, n in zip(t["sum"], t["size"])])
    share_bars(ax, t.frac.to_numpy(), ci[:, 0], ci[:, 1], t["size"], 100)
    base = hq.y.mean() * 100
    ax.axhline(base, color=C_INK, lw=LW_REF, ls=(0, (1, 2)), zorder=0)
    ax.text(-0.5, 98, f"Dotted line, all informative classified variants ({base:.0f}%)", fontsize=FS_ANNOT, ha="left", va="top")
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Pathogenic or likely pathogenic (%)")
    t.assign(ci_lo=ci[:, 0], ci_hi=ci[:, 1]).to_csv(table_path("fig2b_clinvar_by_score_bin.tsv"), sep="\t")


def auroc_panel(ax, lab, hq):
    """Extended Data Fig. 2a: AUROC, Scallion and reference predictors, pooled and within genes; Scallion
    among singletons and allele count alone (lower allele count ranks as pathogenic). Points with intervals
    from resampling genes: the axis does not start at zero."""
    rows = []
    for name, d in [("all scored", lab), ("informative", hq), ("strict (spread ≥ 2)", lab[lab.hq_strict]),
                    ("singletons", hq[hq.mean_AC < 1.5])]:
        rows.append(dict(score="scallion", subset=name, **auc_gene_ci(d, SCORE)))
    for col, nm in [("AM", "AlphaMissense"), ("popEVE", "popEVE"), ("esm1b", "ESM-1b"), ("cadd", "CADD")]:
        rows.append(dict(score=nm, subset="informative", **auc_gene_ci(hq, col)))
    rows.append(dict(score="allele count", subset="informative",
                     **auc_gene_ci(hq.assign(minus_AC=-hq.mean_AC), "minus_AC")))
    res = pd.DataFrame(rows)
    res.to_csv(table_path("fig2c_auroc.tsv"), sep="\t", index=False)
    print(res.round(3).to_string())
    sub = {"all scored": "all classified", "informative": "informative",
           "strict (spread ≥ 2)": "Δ log-likelihood ≥ 2", "singletons": "singletons"}
    names = [f"Scallion, {sub[s]}" if sc == "scallion" else "Allele count alone" if sc == "allele count" else sc
             for sc, s in zip(res.score, res.subset)]
    names = [f"{nm}\nn = {n:,}" for nm, n in zip(names, res.n)]
    # gaps between Scallion, the predictors and allele count
    yy = np.array([10.8, 9.8, 8.8, 7.8, 6.0, 5.0, 4.0, 3.0, 1.2])
    cc = [C_INK] * 4 + [C_GREY] * 5
    for y, c, r in zip(yy, cc, res.itertuples()):
        ax.errorbar(r.auroc, y + 0.14, xerr=[[r.auroc - r.lo], [r.hi - r.auroc]], fmt="o", color=c, ms=3.2,
                    elinewidth=LW_DATA, capsize=0)
        ax.errorbar(r.within_gene, y - 0.2, xerr=[[r.within_gene - r.within_lo], [r.within_hi - r.within_gene]],
                    fmt="D", color=c, mfc="white", mec=c, mew=0.7, ms=3, elinewidth=LW_DATA, capsize=0)
    ax.plot([], [], "o", color=C_INK, ms=3.2, label="All genes pooled")
    ax.plot([], [], "D", color="white", mec=C_INK, mew=0.7, ms=3, label="Within gene")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=1.2, borderaxespad=0.1)
    ax.set_yticks(yy, names)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_ylim(0.4, 11.6)
    ax.set_xlim(0.7, 1.0)
    ax.set_xticks([0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("AUROC")


def alphamissense_by_bin_panel(ax, df):
    """Extended Data Fig. 2b: AlphaMissense by Scallion interval, every informative variant (no ClinVar)."""
    allhq = df[df.hq & df.AM.notna()].copy()
    allhq["bin"] = pd.cut(allhq[SCORE], BINS, labels=BIN_LAB)
    a = allhq.groupby("bin", observed=False).AM.agg(n="size", median="median", frac_path=lambda s: (s > AM_PATH).mean())
    ci = np.array([wilson(f * n, n) for f, n in zip(a.frac_path, a.n)])
    share_bars(ax, a.frac_path.to_numpy(), ci[:, 0], ci[:, 1], a.n, 60)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("AlphaMissense likely pathogenic (%)")
    a.to_csv(table_path("fig2d_alphamissense_by_score_bin.tsv"), sep="\t")


def clinvar_by_am_class_panel(ax):
    """Extended Data Fig. 2c: P/LP share within AlphaMissense classes, LoF-like against other variants
    (scallion/build_tables.py --clinvar-by-am-class)."""
    t = pd.read_csv(get_scallion_table_path("clinvar_by_am_class"), sep="\t")
    classes = ["likely benign", "ambiguous", "likely pathogenic"]
    shown = [f"Likely benign\n(< {AM_BENIGN:g})", "Ambiguous", f"Likely pathogenic\n(> {AM_PATH:g})"]
    for grp, dx, c, lab in [("LoF-like", -0.19, C_LOF, f"LoF-like (score > {PLOF_LIKE:g})"),
                            ("other", 0.19, C_GREY, "Other informative variants")]:
        r = t[t.group == grp].set_index("am_class").loc[classes]
        x = np.arange(3) + dx
        ax.bar(x, r.pct_path, width=0.36, color=c, label=lab)
        ax.errorbar(x, r.pct_path, yerr=[r.pct_path - r.wilson_lo, r.wilson_hi - r.pct_path], fmt="none",
                    ecolor=C_INK, elinewidth=LW_REF, capsize=1.5, capthick=LW_REF)
        for xi, k, n, h in zip(x, r.n_path, r.n, r.wilson_hi):
            ax.text(xi, h + 2, f"{k:,}/\n{n:,}", ha="center", va="bottom", fontsize=FS_ANNOT - 1, linespacing=1.0)
    ax.set_xticks(range(3), shown)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.set_xlabel("AlphaMissense class")
    ax.set_ylabel("Pathogenic or likely pathogenic (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.03, 0.9))


# ---------------------------------------------------------------------------
# lollipops (Fig. 2c-d, Extended Data Fig. 3)
# ---------------------------------------------------------------------------
def ac_size(ac):
    """Marker area (pt^2) from allele count, logarithmic."""
    return 3.5 + 6.5 * np.log10(np.clip(ac, 1, 1e4))


def lollipop(ax, d, gene, zone_labels):
    d = d.sort_values("mean_AC")
    size = ac_size(d.mean_AC.to_numpy())
    cls = np.where(d.y == 1, "P", np.where(d.y == 0, "B", "U"))
    x, y = d.prot_pos.to_numpy(), d[SCORE].to_numpy()
    xmax = x.max() * 1.02
    ax.axhline(0, color=C_INK, lw=0.35, zorder=1)

    # ClinVar class is carried by fill (grey / open / black), so that hue keeps the single meaning it
    # has in Fig. 1: vermilion = LoF-like range of the score, blue = opposite-direction range.
    u = cls == "U"
    ax.vlines(x[u], 0, y[u], color=C_STEM, lw=0.3, zorder=2)
    ax.scatter(x[u], y[u], s=size[u], color=C_UNLAB, lw=0, zorder=3, clip_on=False)
    for k, face, z in [("B", "white", 4), ("P", C_INK, 6)]:
        m = cls == k
        ax.vlines(x[m], 0, y[m], color=C_INK, lw=0.4, zorder=z)
        ax.scatter(x[m], y[m], s=size[m], facecolor=face, edgecolor=C_INK if k == "B" else "white",
                   lw=0.5 if k == "B" else 0.3, zorder=z + 1, clip_on=False)

    edge = blended_transform_factory(ax.transAxes, ax.transData)
    for lo, hi, c, lab in [(PLOF_LIKE, 1.0, C_LOF, "LoF-like"), (-1.0, GOF_LIKE, C_OPP, "Opposite")]:
        ax.plot([1.012, 1.012], [lo, hi], transform=edge, color=c, lw=1.5, solid_capstyle="butt", clip_on=False)
        ax.axhline(lo if c == C_LOF else hi, color=c, lw=0.35, dashes=(3, 2), zorder=1)
        if zone_labels:
            ax.text(1.035, (lo + hi) / 2, lab, transform=edge, rotation=270, ha="left", va="center",
                    fontsize=FS_ANNOT)

    for v, (dx, dy) in ANNOT[gene].items():
        r = d[d.protein_variant == v]
        if r.empty:
            print(f"  [warn] {gene} {v} not found")
            continue
        r = r.iloc[0]
        ax.annotate(v, (r.prot_pos, r[SCORE]), xytext=(dx, dy), textcoords="offset points", fontsize=FS_ANNOT,
                    va="center", ha="right" if dx < 0 else "center" if dx == 0 else "left", zorder=9,
                    arrowprops=dict(arrowstyle="-", color=C_INK, lw=0.35, shrinkA=1, shrinkB=2.5))
    ax.set_ylim(-1.08, 1.30)                        # headroom for the labels of variants at +1
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.spines["left"].set_bounds(-1, 1)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Amino-acid position")
    n = N_TRAITS[gene]
    g = ax.annotate(gene, (0, 1), xycoords="axes fraction", xytext=(0, 4), textcoords="offset points",
                    fontsize=FS_LABEL, fontstyle="italic", ha="left", va="bottom")
    ax.annotate(f"{n} trait{'s' if n > 1 else ''}", (1, 0), xycoords=g, xytext=(4, 0), textcoords="offset points",
                fontsize=FS_LABEL, ha="left", va="bottom")


def allele_count_key(fig, y=0.005):
    """One row under the panels: ClinVar class (fill) and allele count (marker area)."""
    dot = lambda **kw: Line2D([], [], ls="none", marker="o", **kw)
    ms = np.sqrt(ac_size(30)) * 1.0
    h = [dot(ms=ms, mfc=C_INK, mec="white", mew=0.3), dot(ms=ms, mfc="white", mec=C_INK, mew=0.5),
         dot(ms=ms, mfc=C_UNLAB, mec="none")]
    lab = ["ClinVar pathogenic or likely pathogenic", "ClinVar benign or likely benign", "No ClinVar assertion"]
    fig.legend(h, lab, loc="lower left", bbox_to_anchor=(0.065, y), ncol=3, columnspacing=1.6, handletextpad=0.3)
    h = [dot(ms=np.sqrt(ac_size(a)), mfc=C_UNLAB, mec="none") for a in AC_KEY]
    fig.legend(h, [f"{a:,}" for a in AC_KEY], loc="lower right", bbox_to_anchor=(0.965, y), ncol=len(AC_KEY),
               columnspacing=1.0, handletextpad=0.2, title="Allele count", title_fontsize=FS_ANNOT,
               alignment="left")


def lollipop_genes(fig, gs, df, genes, letters):
    """One lollipop per gene in the cells of gs (one row); prints the counts quoted in the legends."""
    for k, (gene, letter) in enumerate(zip(genes, letters)):
        ax = fig.add_subplot(gs[k])
        d = df[df.gene_symbol == gene]
        lollipop(ax, d, gene, zone_labels=True)
        if k == 0:
            ax.set_ylabel("Scallion score")
        panel_label(ax, letter, dx=-28 if k == 0 else -22)
        cv = d[d.y.notna()]
        print(f"{gene}: {len(d)} informative variants; ClinVar P/LP n={int(cv.y.sum())} median score "
              f"{cv[cv.y == 1][SCORE].median():.2f}; B/LB n={int((cv.y == 0).sum())} median "
              f"{cv[cv.y == 0][SCORE].median():.2f}; >0.5: {(d[SCORE] > .5).sum()}, <-0.25: {(d[SCORE] < GOF_LIKE).sum()}")


# ---------------------------------------------------------------------------
# Fig. 2
# ---------------------------------------------------------------------------
def fig2_clinvar_validation():
    """Fig. 2: Scallion against ClinVar; LDLR and MC4R along the protein. ClinVar is never an input to the score."""
    df = load_annotated()
    lab = labelled(df)
    hq = lab[lab.hq]
    print(f"labelled {len(lab):,} (P/LP {lab.y.sum():,}) in {lab.gene_symbol.nunique()} genes; "
          f"informative {len(hq):,} (P/LP {hq.y.sum():,}) in {hq.gene_symbol.nunique()} genes")

    use_style()
    fig = plt.figure(figsize=(WIDTH_2COL, FIG2_H))
    gs = fig.add_gridspec(1, 2, left=0.075, right=0.985, bottom=0.615, top=0.96, wspace=0.26, width_ratios=[1, 1.1])
    ax = fig.add_subplot(gs[0, 0])
    clinvar_violin_panel(ax, hq)
    panel_label(ax, "a")
    ax = fig.add_subplot(gs[0, 1])
    clinvar_share_panel(ax, hq)
    panel_label(ax, "b")

    gs = fig.add_gridspec(1, 2, left=0.065, right=0.965, bottom=0.15, top=0.45, wspace=0.17)
    lollipop_genes(fig, gs, df[df.hq & df.prot_pos.notna()], ["LDLR", "MC4R"], "cd")
    allele_count_key(fig)
    save_figure(fig, "fig2_clinvar_validation", FIG_DIR)

    # ---- numbers for the text -------------------------------------------------
    out = {}
    allhq = df[df.hq & df.AM.notna()]
    out["spearman_scallion_AM_hq"] = spearmanr(allhq[SCORE], allhq.AM).statistic
    # complementarity: scallion inside AlphaMissense strata
    for nm, d in [("AM_likely_benign", hq[hq.AM < AM_BENIGN]), ("AM_ambiguous", hq[(hq.AM >= AM_BENIGN) & (hq.AM <= AM_PATH)]),
                  ("AM_likely_pathogenic", hq[hq.AM > AM_PATH])]:
        if d.y.nunique() == 2:
            r = auc_gene_ci(d, SCORE)
            out[f"auroc_scallion_within_{nm}"] = {k: r[k] for k in ["auroc", "lo", "hi", "n", "n_path"]}
    miss = hq[(hq.y == 1) & (hq.AM < AM_BENIGN)]
    out["PLP_called_benign_by_AM"] = dict(n=len(miss), n_scallion_gt_05=int((miss[SCORE] > .5).sum()),
                                          n_scallion_opposite=int((miss[SCORE] < GOF_LIKE).sum()))
    ben = hq[(hq.y == 0) & (hq.AM > AM_PATH)]
    out["BLB_called_pathogenic_by_AM"] = dict(n=len(ben), n_scallion_lt_005=int((ben[SCORE] < .05).sum()))
    # allele count is a confounder (benign variants are commoner and so better measured):
    # AUROC of allele count alone, and scallion within allele-count strata
    out["auroc_minus_allele_count_alone"] = roc_auc_score(hq.y, -hq.mean_AC)
    for nm, d in [("AC1", hq[hq.mean_AC < 1.5]), ("AC2to5", hq[(hq.mean_AC >= 1.5) & (hq.mean_AC < 5.5)]),
                  ("AC6to10", hq[(hq.mean_AC >= 5.5) & (hq.mean_AC < 10.5)]), ("ACgt10", hq[hq.mean_AC >= 10.5])]:
        r = auc_gene_ci(d, SCORE)
        out[f"auroc_scallion_{nm}"] = {k: r[k] for k in ["auroc", "lo", "hi", "n", "n_path"]}
    hi_ = hq[hq[SCORE] > .5]
    out["labelled_gt_0.5"] = dict(n=len(hi_), n_path=int(hi_.y.sum()))
    # P/LP with an opposite-direction score: gain-of-function candidates
    opp = hq[(hq.y == 1) & (hq[SCORE] < GOF_LIKE)]
    out["PLP_opposite"] = dict(n=len(opp), by_gene=opp.gene_symbol.value_counts().to_dict())
    opp[["gene_symbol", "protein_variant", "markerID", SCORE, "mean_AC", "traits_used", "AM", "CLNSIG_mapped"]] \
        .sort_values(SCORE).to_csv(table_path("clinvar_pathogenic_opposite_direction.tsv"), sep="\t", index=False)
    write_json(out, "fig2_stats.json")


# ---------------------------------------------------------------------------
# Extended Data Fig. 2
# ---------------------------------------------------------------------------
def ext_fig2_clinvar_predictors():
    """Extended Data Fig. 2: Scallion against variant effect predictors on ClinVar; AlphaMissense class by
    Scallion interval; ClinVar within AlphaMissense classes."""
    df = load_annotated()
    lab = labelled(df)
    hq = lab[lab.hq]
    use_style()
    fig = plt.figure(figsize=(WIDTH_2COL, EXT2_H))
    gs = fig.add_gridspec(2, 2, left=0.075, right=0.985, bottom=0.075, top=0.95, wspace=0.26, hspace=0.4,
                          width_ratios=[1, 1.1], height_ratios=[1.45, 1])
    ax = fig.add_subplot(gs[0, 0])
    auroc_panel(ax, lab, hq)
    pos = ax.get_position()                           # room for the row labels
    ax.set_position([pos.x0 + 0.105, pos.y0, pos.width - 0.105, pos.height])
    panel_label(ax, "a", dx=-82)
    ax = fig.add_subplot(gs[0, 1])
    alphamissense_by_bin_panel(ax, df)
    panel_label(ax, "b")
    ax = fig.add_subplot(gs[1, 0])
    clinvar_by_am_class_panel(ax)
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.03, pos.y0, pos.width - 0.03, pos.height])
    panel_label(ax, "c")
    save_figure(fig, "extended_data_fig2_clinvar_predictors", FIG_DIR)


# ---------------------------------------------------------------------------
# Extended Data Fig. 3
# ---------------------------------------------------------------------------
def ext_fig3_example_genes():
    """Extended Data Fig. 3: the score along the protein for PCSK9 and CASR. Writes the labelled variants of
    the four lollipop genes (here and Fig. 2c-d)."""
    use_style()
    df = load_annotated()
    df = df[df.hq & df.prot_pos.notna()]
    fig = plt.figure(figsize=(WIDTH_2COL, EXT3_H))
    gs = fig.add_gridspec(1, 2, left=0.065, right=0.965, bottom=0.25, top=0.91, wspace=0.17)
    lollipop_genes(fig, gs, df, ["PCSK9", "CASR"], "ab")
    allele_count_key(fig)
    save_figure(fig, "extended_data_fig3_example_genes", FIG_DIR)
    rows = [df[(df.gene_symbol == gene) & df.protein_variant.isin(v)] for gene, v in ANNOT.items()]
    t = pd.concat(rows)[["gene_symbol", "protein_variant", "markerID", SCORE, "scallion_prob_lof_like_eb", "p_anti",
                         "p_partial_anti", "mean_AC", "traits_used", "lr_spread", "AM", "CLNSIG_mapped"]]
    t = t.sort_values(["gene_symbol", SCORE])
    t.to_csv(table_path("extended_data_fig1_labelled_variants.tsv"), sep="\t", index=False)
    print(t.round(3).to_string())


# ---------------------------------------------------------------------------
# Extended Data Fig. 4
# ---------------------------------------------------------------------------
def ext_fig4_per_gene():
    """Extended Data Fig. 4: share of LoF-like and opposite-direction missense variants gene by gene.
    Genes need MIN_HQ informative variants to enter panels a, c and d."""
    df = load_annotated()
    g = load_gene_summary()
    x = g[g.n_hq >= MIN_HQ].sort_values("frac_lof_like_hq", ascending=False).reset_index(drop=True)
    use_style()
    fig = plt.figure(figsize=(WIDTH_2COL, EXT4_H))
    gs = fig.add_gridspec(2, 2, left=0.065, right=0.895, bottom=0.075, top=0.90, wspace=0.36, hspace=0.42)

    # a. ranked per-gene share of LoF-like missense variants
    ax = fig.add_subplot(gs[0, 0])
    ax.fill_between(np.arange(len(x)) + 1, x.frac_lof_like_hq * 100, color=C_LOF, lw=0)
    ax.set_xlim(1, len(x))
    ax.set_ylim(0, 42)
    for i, name in enumerate(LABEL):
        r = x.index[x.gene_symbol == name][0]
        ax.annotate(name, (r + 1, x.frac_lof_like_hq[r] * 100), xytext=(75, 40.3 - 3.4 * i),
                    fontsize=FS_ANNOT, style="italic", va="center",
                    arrowprops=dict(arrowstyle="-", color=C_GREY, lw=0.4, shrinkA=1, shrinkB=0))
    ax.set_xticks([1, 100, 200, 300, 400, 500])
    ax.set_xlabel(f"Genes ranked by LoF-like share (n = {len(x)})")
    ax.set_ylabel("LoF-like missense variants (%)")
    panel_label(ax, "a")

    # b. composition for selected genes
    ax = fig.add_subplot(gs[0, 1])
    hq = df[df.hq]
    cuts = [-1.01, GOF_LIKE, 0.25, PLOF_LIKE, 1.01]
    names = ["opposite (< −0.25)", "no shared effect", "intermediate (0.25–0.5)", "LoF-like (> 0.5)"]
    shown = ["Opposite direction (< −0.25)", "No shared effect", "Intermediate (0.25–0.5)", "LoF-like (> 0.5)"]
    cols = [C_OPP, C_GREY_LIGHT, C_LOF_TINT, C_LOF]
    comp = (hq[hq.gene_symbol.isin(SHOW)].assign(c=lambda d: pd.cut(d[SCORE], cuts, labels=names))
            .groupby(["gene_symbol", "c"], observed=False).size().unstack())
    comp = comp.div(comp.sum(axis=1), axis=0).loc[SHOW[::-1]] * 100
    left = np.zeros(len(comp))
    for nm, lab, c in zip(names[::-1], shown[::-1], cols[::-1]):
        ax.barh(range(len(comp)), comp[nm], left=left, color=c, height=0.72, label=lab)
        left += comp[nm].to_numpy()
    nt = g.set_index("gene_symbol").loc[comp.index]
    ax.set_yticks(range(len(comp)), comp.index, style="italic")
    ax.tick_params(axis="y", length=0, pad=3)
    for i, (n, tr) in enumerate(zip(nt.n_hq, nt.n_traits)):
        ax.text(102, i, f"{int(n):,}; {int(tr)}", fontsize=FS_ANNOT, va="center", ha="left", clip_on=False)
    ax.text(102, len(comp) - 0.35, "Variants; traits", fontsize=FS_ANNOT, va="bottom", ha="left", clip_on=False)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(comp) - 0.4)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Informative missense variants (%)")
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.04), columnspacing=1.2, handleheight=0.8,
              borderaxespad=0)
    panel_label(ax, "b", dx=-40)
    comp.to_csv(table_path("fig3b_gene_composition.tsv"), sep="\t")

    # c. not a constraint proxy
    ax = fig.add_subplot(gs[1, 0])
    y = x.dropna(subset=["mis_z"])
    rho, p = spearmanr(y.mis_z, y.frac_lof_like_hq)
    ax.scatter(y.mis_z, y.frac_lof_like_hq * 100, s=5, color=C_INK, alpha=0.45, lw=0)
    ax.set_xlim(-6.5, 9)
    ax.set_ylim(-1, 42)
    ax.set_xlabel("gnomAD missense constraint (Z score)")
    ax.set_ylabel("LoF-like missense variants (%)")
    ax.text(0.98, 0.97, f"Spearman ρ = {rho:.2f}, P = {p:.2f}\nn = {len(y)} genes".replace("-", "−"),
            transform=ax.transAxes, fontsize=FS_ANNOT, ha="right", va="top", linespacing=1.3)
    panel_label(ax, "c")

    # d. opposite-direction variants per gene
    ax = fig.add_subplot(gs[1, 1])
    o = x.sort_values("n_opposite_hq", ascending=False).head(12).iloc[::-1]
    ax.barh(range(len(o)), o.n_opposite_hq, color=C_OPP, height=0.72)
    ax.set_yticks(range(len(o)), o.gene_symbol, style="italic")
    ax.tick_params(axis="y", length=0, pad=3)
    for i, (n, f) in enumerate(zip(o.n_opposite_hq, o.frac_opposite_hq)):
        ax.text(n + 1.2, i, f"{f * 100:.1f}%", fontsize=FS_ANNOT, va="center", ha="left")
    ax.set_xlim(0, 90)
    ax.set_ylim(-0.6, len(o) - 0.4)
    ax.set_xlabel("Opposite-direction variants (score < −0.25)")
    panel_label(ax, "d", dx=-40)

    save_figure(fig, "extended_data_fig4_per_gene", FIG_DIR)

    out = x[["gene_symbol", "n_variants", "n_hq", "n_traits", "top_trait", "frac_lof_like_hq", "n_lof_like_hq",
             "frac_opposite_hq", "n_opposite_hq", "mean_score_hq", "mis_z", "loeuf", "pLI"]]
    out.to_csv(table_path("fig3_gene_ranking.tsv"), sep="\t", index=False)
    stats = {"genes_ge50_informative": len(x), "median_frac_lof_like": x.frac_lof_like_hq.median(),
             "genes_zero_lof_like": int((x.frac_lof_like_hq == 0).sum()),
             "genes_ge10pct_lof_like": int((x.frac_lof_like_hq >= 0.10).sum()),
             "top10_share_of_lof_like_variants": x.n_lof_like_hq.head(10).sum() / g.n_lof_like_hq.sum()}
    for k in ["mis_z", "loeuf", "pLI", "n_traits", "n_hq"]:
        y = x.dropna(subset=[k])
        r = spearmanr(y[k], y.frac_lof_like_hq)
        stats[f"spearman_frac_lof_like_vs_{k}"] = dict(rho=r.statistic, p=r.pvalue, n=len(y))
    top = x.sort_values("n_opposite_hq", ascending=False).head(3)
    stats["opposite_top3_genes"] = dict(zip(top.gene_symbol, top.n_opposite_hq))
    stats["opposite_total"] = int(g.n_opposite_hq.sum())
    write_json(stats, "fig3_stats.json")


# ---------------------------------------------------------------------------
# numbers for the text
# ---------------------------------------------------------------------------
def _auc(y, s):
    """AUROC from ranks (ties count one half)."""
    n1 = y.sum()
    n0 = len(y) - n1
    return (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def within_gene_numbers(d, col, seed=0):
    """Within-gene AUROC (pair-weighted mean of per-gene AUROCs, as in auc_gene_ci), the genes
    behind it, and the within-minus-pooled difference with an interval from resampling genes."""
    d = d.dropna(subset=[col])
    parts = [(k, x.y.to_numpy().astype(int), x[col].to_numpy()) for k, x in d.groupby("gene_symbol")]
    w = np.array([y.sum() * (len(y) - y.sum()) for _, y, _ in parts], dtype=float)
    a = np.array([_auc(y, s) if wi > 0 else 0.0 for (_, y, s), wi in zip(parts, w)])
    y_all, s_all = d.y.to_numpy().astype(int), d[col].to_numpy()
    within, pooled = (a * w).sum() / w.sum(), _auc(y_all, s_all)
    top = np.argsort(-w)[:5]
    rng = np.random.default_rng(seed)
    diff = []
    for _ in range(N_BOOT_GENE):
        i = rng.integers(0, len(parts), len(parts))
        if w[i].sum() == 0:
            continue
        yb = np.concatenate([parts[j][1] for j in i])
        sb = np.concatenate([parts[j][2] for j in i])
        diff.append((a[i] * w[i]).sum() / w[i].sum() - _auc(yb, sb))
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return dict(n=len(d), n_genes=len(parts), n_genes_both_classes=int((w > 0).sum()),
                n_genes_benign_only=int(sum(y.sum() == 0 for _, y, _ in parts)),
                n_genes_pathogenic_only=int(sum(y.sum() == len(y) for _, y, _ in parts)),
                share_pairs_within_gene=float(w.sum() / (y_all.sum() * (len(y_all) - y_all.sum()))),
                top5_genes=[parts[j][0] for j in top], top5_share_of_within_pairs=float(w[top].sum() / w.sum()),
                pooled=float(pooled), within_gene=float(within), within_minus_pooled=float(within - pooled),
                diff_lo=float(lo), diff_hi=float(hi), n_boot=len(diff))


def text_numbers():
    """Numbers quoted in the Results of Fig. 2 and Extended Data Figs 2 and 4 that the figure functions do not write."""
    df = load_annotated()
    lab = df[df.y.notna()]
    hq = lab[lab.hq]
    p, b = hq.loc[hq.y == 1, SCORE], hq.loc[hq.y == 0, SCORE]
    out = {
        "clinvar_labelled": dict(n=len(lab), n_path=int(lab.y.sum()), n_genes=int(lab.gene_symbol.nunique())),
        "clinvar_labelled_informative": dict(n=len(hq), n_path=int(hq.y.sum()),
                                             n_genes=int(hq.gene_symbol.nunique())),
        "clinvar_labelled_strict": dict(n=int(lab.hq_strict.sum()), n_path=int(lab[lab.hq_strict].y.sum())),
        "informative_by_class": hq.CLNSIG_mapped.value_counts().to_dict(),
        "median_score_by_class": hq.groupby("CLNSIG_mapped")[SCORE].median().to_dict(),
        "review_status_informative": {str(int(k)): int(v) for k, v in
                                      hq.CLNREVSTAT_numeric.value_counts().items()},
        "PLP_informative": dict(n=len(p), n_gt_05=int((p > 0.5).sum()), n_lt_005=int((p < 0.05).sum()),
                                median=float(p.median())),
        "BLB_informative": dict(n=len(b), n_gt_05=int((b > 0.5).sum()), median=float(b.median())),
        "informative_with_AM": int((df.hq & df.AM.notna()).sum()),
    }
    # within-gene AUROC of Extended Data Fig. 2a: genes behind it and the difference from the pooled value (genes resampled)
    labi = lab.assign(y=lab.y.astype(int))
    hqi = labi[labi.hq]
    out["within_gene_auroc"] = {
        "scallion_all_classified": within_gene_numbers(labi, SCORE),
        "scallion_informative": within_gene_numbers(hqi, SCORE),
        "scallion_strict": within_gene_numbers(labi[labi.hq_strict], SCORE),
        **{nm: within_gene_numbers(hqi, col) for col, nm in
           [("AM", "AlphaMissense"), ("popEVE", "popEVE"), ("esm1b", "ESM-1b"), ("cadd", "CADD")]},
        "popEVE_on_variants_scored_by_all": within_gene_numbers(
            hqi.dropna(subset=["AM", "popEVE", "esm1b", "cadd"]), "popEVE"),
    }
    g = load_gene_summary()
    x = g[g.n_hq >= MIN_HQ]
    opp = x.sort_values("n_opposite_hq", ascending=False).head(4)
    out["per_gene"] = dict(
        n_genes=len(x), n_informative=int(x.n_hq.sum()),
        n_lof_like_in_genes=int(x.n_lof_like_hq.sum()), n_lof_like_all=int(g.n_lof_like_hq.sum()),
        n_opposite_in_genes=int(x.n_opposite_hq.sum()), n_opposite_all=int(g.n_opposite_hq.sum()),
        n_single_trait_genes=int((x.n_traits == 1).sum()), n_with_constraint=int(x.mis_z.notna().sum()),
        max_frac_lof_like=float(x.frac_lof_like_hq.max()),
        opposite_top4={r.gene_symbol: dict(n_opposite=int(r.n_opposite_hq), n_lof_like=int(r.n_lof_like_hq),
                                           n_informative=int(r.n_hq), n_traits=int(r.n_traits))
                       for r in opp.itertuples()},
        opposite_top4_total=int(opp.n_opposite_hq.sum()))
    write_json(out, "fig2_fig3_text_numbers.json")


FIGURES = {
    "fig1": fig1_scallion_score,
    "fig2": fig2_clinvar_validation,
    "ext_fig1": ext_fig1_score_properties,
    "ext_fig2": ext_fig2_clinvar_predictors,
    "ext_fig3": ext_fig3_example_genes,
    "ext_fig4": ext_fig4_per_gene,
    "text": text_numbers,
}


def main(args):
    for name in args.figures:
        print(f"== {name} ==")
        FIGURES[name]()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Figures and numbers of the Scallion section.")
    parser.add_argument("--figures", nargs="+", choices=list(FIGURES), default=list(FIGURES),
                        help="Which to build (default: all)")
    main(parser.parse_args())
