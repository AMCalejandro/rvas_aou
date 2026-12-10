import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator

from utils.io import open_file
from utils.plotting import (
    C_GREY,
    C_GREY_LIGHT,
    C_INK,
    FS_ANNOT,
    FS_LABEL,
    FS_PANEL,
    LW_AXIS,
    LW_DATA,
    LW_REF,
    MM,
    panel_label,
    save_figure,
    use_style,
)
from utils.resources import SCORE, get_scallionml_results_path, get_weighted_burden_model_selection_path
from utils.scallionml import PREDICTOR_NAMES as NAMES, SELECTABLE

FIG_DIR = get_scallionml_results_path("figures", "").rstrip("/")


def read_tsv(name, **kw):
    with open_file(get_scallionml_results_path("tables", name)) as f:
        return pd.read_csv(f, sep="\t", **kw)


def read_json(name):
    with open_file(get_scallionml_results_path("tables", name)) as f:
        return json.load(f)


def axes_mm(fig, x, y, w, h, page):
    """Axes placed in millimetres from the bottom-left corner of a page of size page = (width, height) mm."""
    W, H = page
    return fig.add_axes([x / W, y / H, w / W, h / H])


def fit_axis(ax, lo, hi, axis="x", frac=0.06, nbins=5, floor=None, ceil=None):
    """Limits from the data range lo..hi with a margin of frac of the range (cut at floor / ceil), and round ticks
    inside them."""
    d = (hi - lo) * frac or 0.05 * max(abs(hi), 1e-3)
    a, b = lo - d, hi + d
    a = a if floor is None else max(a, floor)
    b = b if ceil is None else min(b, ceil)
    ticks = [t for t in MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10]).tick_values(a, b)
             if a - 1e-9 * (b - a) <= t <= b + 1e-9 * (b - a)]
    (ax.set_xlim if axis == "x" else ax.set_ylim)(a, b)
    (ax.set_xticks if axis == "x" else ax.set_yticks)(ticks)
    return a, b


# ---------------------------------------------------------------------------
# shared: rows of scallionML, the 12-predictor model, the mean rank and the single predictors
# ---------------------------------------------------------------------------
ROWS_TOP = ["scallionML", "scallionML_no_clinvar_trained", "rank_mean"]
ROW_NAME = {"scallionML": "scallionML", "scallionML_no_clinvar_trained": "scallionML, 12 predictors",
            "rank_mean": "Mean rank, 16 predictors"}


def row_marker(model):
    if model == "scallionML":
        return dict(marker="o", mfc=C_INK, mec=C_INK)
    if model == "scallionML_no_clinvar_trained":
        return dict(marker="o", mfc="white", mec=C_INK)
    if model == "rank_mean":
        return dict(marker="D", mfc="white", mec=C_GREY)
    return dict(marker="o", mfc=C_GREY, mec=C_GREY)


def row_dots(ax, tab, order, col, lo, hi):
    """One row per model of order: point col, line from lo to hi; a rule under the three top rows."""
    t = tab.set_index("model").loc[order]
    for i, (m, r) in enumerate(t.iterrows()):
        k = row_marker(m)
        ax.plot([r[lo], r[hi]], [i, i], color=k["mec"], lw=LW_REF, solid_capstyle="butt", zorder=2)
        ax.plot(r[col], i, ls="none", ms=3.2 if k["marker"] == "o" else 2.8, mew=0.6, zorder=3, **k)
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_yticks(range(len(order)), [ROW_NAME.get(m, NAMES.get(m, m)) for m in order])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.axhline(len(ROWS_TOP) - 0.5, color=C_GREY_LIGHT, lw=LW_REF, zorder=1)


# ---------------------------------------------------------------------------
# Fig 3: design, cross-fitted gene-centred correlation, LoF-like share by percentile
# ---------------------------------------------------------------------------
FIG3 = (183, 116)


def box(ax, x, y, w, h, head, lines, fill="white"):
    ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=C_INK, lw=LW_AXIS))
    ax.text(x + 2, y + h - 2, head, fontsize=FS_LABEL, fontweight="bold", va="top", ha="left")
    if lines:
        ax.text(x + 2, y + h - 6.2, "\n".join(lines), fontsize=FS_ANNOT, va="top", ha="left", linespacing=1.3)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=LW_AXIS,
                                 color=C_INK, shrinkA=0, shrinkB=0))


def fig3_scallionml():
    st = read_json("overview_stats.json")
    rank = read_tsv("crossfit_ranking.tsv")
    byp = read_tsv("crossfit_by_percentile.tsv")
    W, H = FIG3
    fig = plt.figure(figsize=(W * MM, H * MM))

    # a. design: target, inputs, model, cross-fitting, output (counts are in the legend)
    ax = axes_mm(fig, 0, 88, W, 28, FIG3)
    ax.set_xlim(0, W); ax.set_ylim(0, 28); ax.axis("off")
    ax.text(3, 26, "a", fontsize=FS_PANEL, fontweight="bold", va="center", ha="left")
    box(ax, 8, 14, 52, 10.5, "Target: Scallion score", ["Genes with a pLoF association"])
    box(ax, 8, 1, 52, 10.5, f"Inputs: {st['n_predictors']} variant effect predictors", ["Higher = more damaging"])
    box(ax, 70, 9, 46, 12, "scallionML", ["Gradient-boosted trees,", "never decreasing as a predictor increases"],
        fill="#ececec")
    box(ax, 128, 9, 50, 12, "Output: predicted LoF-likeness", ["Every Genebass missense variant;", "burden weights (Fig. 4)"])
    arrow(ax, 60, 19.25, 70, 16.5); arrow(ax, 60, 6.25, 70, 13.5); arrow(ax, 116, 15, 128, 15)
    x0, w = 70, 46                                     # gene groups: each scored by the fits that left it out
    x = x0
    for k, n in enumerate(st["fold_genes"]):
        wk = w * n / st["train_genes"]
        ax.add_patch(Rectangle((x, 4.6), wk, 2.2, fc=C_INK if k == 0 else C_GREY_LIGHT, ec="white", lw=0.4))
        x += wk
    ax.text(x0, 3.8, f"{st['n_folds']} groups of genes, each scored by models", fontsize=FS_ANNOT, va="top", ha="left")
    ax.text(x0, 1.3, "fitted to the other four (b, c)", fontsize=FS_ANNOT, va="top", ha="left")

    # b. gene-centred correlation with the Scallion score, cross-fitted
    singles = rank[~rank.model.isin(ROWS_TOP)].sort_values(
        "rho_within", ascending=False).model.tolist()
    order = ROWS_TOP + singles
    ax = axes_mm(fig, 38, 12, 58, 66, FIG3)
    row_dots(ax, rank, order, "rho_within", "ci_low", "ci_high")
    fit_axis(ax, 0, rank.set_index("model").loc[order].ci_high.max(), nbins=6, floor=0)
    ax.set_xlabel("Gene-centred correlation\nwith the Scallion score")
    panel_label(ax, "b", dx=-100)

    # c. share of LoF-like variants by percentile of the prediction, cross-fitted, across all genes
    ax = axes_mm(fig, 120, 12, 58, 66, FIG3)
    g = byp[byp.percentile == "global"]
    bins = g[g.model == "scallionML"].bin.tolist()
    x = np.arange(len(bins))
    for m, c, dx, lab in (("AM", C_GREY, 0.08, "AlphaMissense"), ("scallionML", C_INK, -0.08, "scallionML")):
        t = g[g.model == m].set_index("bin").loc[bins]
        ax.errorbar(x + dx, t.pct_lof_like, yerr=[t.pct_lof_like - t.pct_ci_low, t.pct_ci_high - t.pct_lof_like],
                    color=c, lw=LW_DATA, elinewidth=LW_REF, marker="o", ms=3, mec="white", mew=0.4, capsize=0,
                    clip_on=False, label=lab)
    base = st["informative_lof_like_pct"]
    y0, y1 = fit_axis(ax, 0, g[g.model.isin(["AM", "scallionML"])].pct_ci_high.max(), axis="y", frac=0.15,
                     nbins=6, floor=0)
    ax.axhline(base, color=C_INK, lw=LW_REF, ls=(0, (3, 2)))
    ax.text(len(bins) - 0.65, base - 0.015 * (y1 - y0), "All informative variants", fontsize=FS_ANNOT, ha="right",
            va="top")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="upper left", handlelength=1.6)
    ax.set_xticks(x, bins, rotation=0)
    ax.set_xlim(-0.4, len(bins) - 0.6)
    ax.set_xlabel("Percentile of the cross-fitted\nprediction, all genes")
    ax.set_ylabel("LoF-like variants, Scallion score > 0.5 (%)")
    panel_label(ax, "c", dx=-26)

    save_figure(fig, "fig3_scallionml", FIG_DIR)


# ---------------------------------------------------------------------------
# Extended Data Fig 5: why the model is monotone
# ---------------------------------------------------------------------------
EXT5 = (183, 150)
GENE_FEATURE = "MisFit_S"                         # the predictor the unconstrained model reverses most


def ext_fig5_monotone():
    pw = read_tsv("monotone_predictor_within_between.tsv")
    gm = read_tsv("monotone_gene_means.tsv")
    pdp = read_tsv("monotone_partial_dependence.tsv")
    adj = read_tsv("monotone_constraint_adjustment.tsv").set_index("predictor")
    n_loeuf = read_json("monotone_constraint_stats.json")["genes_with_loeuf"]
    dec = read_tsv("monotone_decomposition.tsv")
    W, H = EXT5
    fig = plt.figure(figsize=(W * MM, H * MM))

    # a. each predictor: correlation with the Scallion score within genes and between genes
    ax = axes_mm(fig, 24, 12, 36, 130, EXT5)
    t = pw.sort_values("between", ascending=False).reset_index(drop=True)
    for i, r in t.iterrows():
        ax.plot([r.between_ci_low, r.between_ci_high], [i + 0.14, i + 0.14], color=C_GREY, lw=LW_REF,
                solid_capstyle="butt")
        ax.plot(r["between"], i + 0.14, "o", ms=3.2, mfc="white", mec=C_GREY, mew=0.6)
        ax.plot([r.within_ci_low, r.within_ci_high], [i - 0.14, i - 0.14], color=C_INK, lw=LW_REF,
                solid_capstyle="butt")
        ax.plot(r.within, i - 0.14, "o", ms=3.2, mfc=C_INK, mec=C_INK, mew=0.6)
    ax.plot([0, 0], [-0.6, len(t) - 0.4], color=C_INK, lw=LW_REF, ls=(0, (3, 2)))
    ax.set_yticks(range(len(t)), t.name)
    ax.set_ylim(len(t) - 0.4, -2.3)
    ax.set_xlim(-0.25, 0.27); ax.set_xticks([-0.2, -0.1, 0, 0.1, 0.2])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.plot([], [], "o", ms=3.2, mfc=C_INK, mec=C_INK, label="Within genes")
    ax.plot([], [], "o", ms=3.2, mfc="white", mec=C_GREY, mew=0.6, label="Between genes")
    ax.legend(loc="upper left", ncol=1, handletextpad=0.2, borderaxespad=0, labelspacing=0.3)
    fig.text((24 + 97) / 2 / W, 3.9 / H, "Spearman correlation with the Scallion score", ha="center", va="bottom",
             fontsize=plt.rcParams["axes.labelsize"])
    panel_label(ax, "a", dx=-62)

    # b. between genes, before and after adjustment for gene constraint (genes with a LOEUF value; rows of a)
    ax = axes_mm(fig, 65, 12, 32, 130, EXT5)
    for i, r in t.iterrows():
        q = adj.loc[r.predictor]
        ax.plot([q.between_ci_low, q.between_ci_high], [i + 0.14, i + 0.14], color=C_GREY, lw=LW_REF,
                solid_capstyle="butt")
        ax.plot(q["between"], i + 0.14, "o", ms=3.2, mfc="white", mec=C_GREY, mew=0.6)
        ax.plot([q.between_adj_loeuf_ci_low, q.between_adj_loeuf_ci_high], [i - 0.14, i - 0.14], color=C_INK,
                lw=LW_REF, solid_capstyle="butt")
        ax.plot(q.between_adj_loeuf, i - 0.14, "D", ms=2.8, mfc=C_INK, mec=C_INK, mew=0.6)
    ax.plot([0, 0], [-0.6, len(t) - 0.4], color=C_INK, lw=LW_REF, ls=(0, (3, 2)))
    ax.set_yticks([])
    ax.set_ylim(len(t) - 0.4, -2.3)
    ax.set_xlim(-0.23, 0.31); ax.set_xticks([-0.2, -0.1, 0, 0.1, 0.2, 0.3])
    ax.spines["left"].set_visible(False)
    ax.plot([], [], "o", ms=3.2, mfc="white", mec=C_GREY, mew=0.6, label=f"Between genes ({n_loeuf})")
    ax.plot([], [], "D", ms=2.8, mfc=C_INK, mec=C_INK, label="Adjusted for LOEUF")
    ax.legend(loc="upper left", ncol=1, handletextpad=0.2, borderaxespad=0, labelspacing=0.3)
    panel_label(ax, "b", dx=-3)

    # c. the gene-level relationship for one predictor: gene means, all genes
    ax = axes_mm(fig, 122, 104, 56, 38, EXT5)
    g = gm.dropna(subset=[GENE_FEATURE])
    ax.scatter(g[GENE_FEATURE], g[SCORE], s=np.clip(g.n_informative, 10, 1500) ** 0.5 * 0.45, c=C_GREY, alpha=0.55,
               lw=0, rasterized=False)
    q = pd.qcut(g[GENE_FEATURE], 8)
    med = g.groupby(q, observed=True).agg(x=(GENE_FEATURE, "median"), y=(SCORE, "median"))
    ax.plot(med.x, med.y, "-o", color=C_INK, ms=2.5, mec="white", mew=0.3)
    r = pw.set_index("predictor").loc[GENE_FEATURE]
    ax.text(0.97, 0.97, f"ρ = {r['between']:.2f}".replace("-", "−") + f"\n{len(g)} genes", transform=ax.transAxes,
            ha="right", va="top", fontsize=FS_ANNOT, linespacing=1.2)
    ax.set_ylim(-0.05, 0.42)
    assert g[GENE_FEATURE].min() > 0
    ax.set_xscale("log")
    ax.set_xlabel(f"Mean {NAMES[GENE_FEATURE]} of the gene")
    ax.set_ylabel("Mean Scallion score of the gene")
    panel_label(ax, "c", dx=-26)

    # d. partial dependence of the two models on that predictor
    ax = axes_mm(fig, 122, 58, 56, 33, EXT5)
    p = pdp[pdp.predictor == GENE_FEATURE]
    ax.plot(p.quantile_pct, p.free_xgb, color=C_GREY, ls=(0, (4, 1.5)))
    ax.plot(p.quantile_pct, p.scallionML, color=C_INK)
    lo, hi = min(p.free_xgb.min(), p.scallionML.min()), max(p.free_xgb.max(), p.scallionML.max())
    pad = 0.08 * (hi - lo)
    # labels where the two curves are furthest apart (unconstrained) and at the last point (monotone), each on the
    # side away from the other curve
    gap = (p.free_xgb - p.scallionML).to_numpy()
    j = int(np.argmax(np.abs(gap)))
    below, xj = gap[j] < 0, p.quantile_pct.iloc[j]
    ax.text(xj, p.free_xgb.iloc[j] + (-pad / 2 if below else pad / 2), "Unconstrained", fontsize=FS_ANNOT,
            ha="right" if xj > 67 else "left" if xj < 33 else "center", va="top" if below else "bottom")
    above = p.scallionML.iloc[-1] >= p.free_xgb.iloc[-1]
    ax.text(p.quantile_pct.iloc[-1], p.scallionML.iloc[-1] + (pad / 2 if above else -pad / 2), "Monotone",
            fontsize=FS_ANNOT, ha="right", va="bottom" if above else "top")
    ax.set_ylim(lo - 2 * pad, hi + 2 * pad)
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel(f"{NAMES[GENE_FEATURE]} (percentile)")
    ax.set_ylabel("Mean prediction")
    panel_label(ax, "d", dx=-26)

    # e. the two models on the three correlations, cross-fitted
    ax = axes_mm(fig, 150, 12, 28, 28, EXT5)
    comps = [("within", "Gene-centred"), ("between", "Between gene\nmeans"), ("pooled", "All variants")]
    d = dec[dec.set == "cross-fitted"].set_index(["component", "model"])
    for i, (comp, _) in enumerate(comps):
        for m, dy, k in (("scallionML", -0.15, dict(marker="o", mfc=C_INK, mec=C_INK, ms=3.2)),
                         ("free_xgb", 0.15, dict(marker="s", mfc="white", mec=C_GREY, ms=2.8))):
            r = d.loc[(comp, m)]
            ax.plot([r.ci_low, r.ci_high], [i + dy, i + dy], color=k["mec"], lw=LW_REF, solid_capstyle="butt")
            ax.plot(r.rho, i + dy, ls="none", mew=0.6, **k)
    ax.set_yticks(range(len(comps)), [c[1] for c in comps])
    ax.set_ylim(len(comps) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    v = d.loc[[(c, m) for c, _ in comps for m in ("scallionML", "free_xgb")]]
    fit_axis(ax, min(0, v.ci_low.min()), v.ci_high.max(), nbins=4)
    ax.set_xlabel("Spearman correlation,\ncross-fitted")
    ax.plot([], [], "o", ms=3.2, mfc=C_INK, mec=C_INK, label="Monotone")
    ax.plot([], [], "s", ms=2.8, mfc="white", mec=C_GREY, mew=0.6, label="Unconstrained")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.04), ncol=2, handletextpad=0.2, borderaxespad=0,
              columnspacing=0.8)
    panel_label(ax, "e", dx=-80, dy=12)

    save_figure(fig, "extended_data_fig5_monotone_constraint", FIG_DIR)


# ---------------------------------------------------------------------------
# Extended Data Fig 6 and Supplementary Fig 1: model comparison (stages 1 and 2), use of each predictor
# ---------------------------------------------------------------------------
ORDER = ["mono_hgb", "mono_lgbm", "mono_xgb", "mono_gam", "pos_linear", "rank_mean", "single:AM", "free_xgb"]
LABEL = {"mono_hgb": "Monotone trees, scikit-learn", "mono_lgbm": "Monotone trees, LightGBM",
         "mono_xgb": "Monotone trees, XGBoost", "mono_gam": "Monotone trees, additive",
         "pos_linear": "Non-negative linear", "rank_mean": "Mean rank, 16 predictors",
         "single:AM": "AlphaMissense alone", "free_xgb": "Unconstrained trees, XGBoost"}
BREAKS = [3.5, 4.5, 6.5]                          # between families
ORDER6, BREAKS6 = ORDER[:-1], BREAKS[:-1]         # Extended Data Fig 6: the unconstrained model is in ED Fig 5e


def selected_family(bm):
    """The tuned family selected in stage 2 (scallionML), from benchmark_models.tsv."""
    return bm.loc[bm.scallionML.astype(bool), "model"].iloc[0]


def model_marker(m, ml):
    if m == ml:
        return dict(marker="o", mfc=C_INK, mec=C_INK)
    if m.startswith("mono_") or m == "pos_linear":
        return dict(marker="o", mfc="white", mec=C_INK)
    if m == "free_xgb":
        return dict(marker="s", mfc="white", mec=C_GREY)
    return dict(marker="D", mfc="white", mec=C_GREY)


def model_frame(ax, ml, ref=None, labels=False, order=ORDER, breaks=BREAKS):
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.spines["left"].set_visible(False)
    if labels:
        ax.set_yticks(range(len(order)), [LABEL[m] + (" (scallionML)" if m == ml else "") for m in order])
        ax.tick_params(axis="y", length=0, pad=3)
        ax.get_yticklabels()[order.index(ml)].set_fontweight("bold")
    else:
        ax.set_yticks([])
    for b in breaks:
        ax.axhline(b, color=C_GREY_LIGHT, lw=LW_REF, zorder=1)
    if ref is not None:
        ax.plot([ref, ref], [-0.6, len(order) - 0.4], color=C_GREY, lw=LW_REF, ls=(0, (3, 2)), zorder=1)


def model_dots(ax, bm, sname, comp, labels=False, order=ORDER, breaks=BREAKS):
    ml = selected_family(bm)
    t = bm[(bm.set == sname) & (bm.component == comp)].set_index("model").loc[order]
    model_frame(ax, ml, ref=t.rho[ml], labels=labels, order=order, breaks=breaks)
    for i, (m, r) in enumerate(t.iterrows()):
        k = model_marker(m, ml)
        ax.plot([r.ci_low, r.ci_high], [i, i], color=k["mec"], lw=LW_REF, solid_capstyle="butt", zorder=2)
        ax.plot(r.rho, i, ls="none", ms=3.2 if k["marker"] == "o" else 2.8, mew=0.6, zorder=3, **k)
    return t


def permutation_order(perm):
    """Predictors by the decrease in gene-centred correlation when permuted (Extended Data Fig 6c)."""
    return perm.sort_values("drop_within", ascending=False).reset_index(drop=True)


def read_selection():
    """Stage 2 (weighted_burden/build_tables.py --model-selection): the table of the deciding rows, one per family,
    and, for each candidate family, its held-out squared ratio against AlphaMissense in every gene split."""
    with open_file(get_weighted_burden_model_selection_path("selection")) as f:
        sel = pd.read_csv(f, sep="\t")
    with open_file(get_weighted_burden_model_selection_path("heldout_splits"), "rb") as f:
        spl = pd.read_csv(f, sep="\t", compression="gzip")
    rule = sel.iloc[0]
    assert (sel[["kind", "stratum", "weight"]] == rule[["kind", "stratum", "weight"]]).all().all()
    spl = spl[(spl.kind == rule.kind) & (spl.stratum == rule.stratum) & (spl.weight == rule.weight)]
    return sel.set_index("model"), spl


def pct_text(share):
    """Share as a percentage, with no more decimals than needed (99.85, 0.15, 0)."""
    return f"{100 * share:.2f}".rstrip("0").rstrip(".")


EXT6 = (183, 82)


def ext_fig6_models_predictors():
    bm = read_tsv("benchmark_models.tsv")
    perm = permutation_order(read_tsv("importance_permutation.tsv"))
    sel, spl = read_selection()
    ml = selected_family(bm)
    assert sel.winner.astype(bool)[ml], f"stage 2 winner is not {ml}"
    W, H = EXT6
    fig = plt.figure(figsize=(W * MM, H * MM))
    y0, h = 13, 63

    # a. gene-centred correlation, cross-fitted (the folds of the Genebass cross-fit)
    ax = axes_mm(fig, 43, y0, 30, h, EXT6)
    t = model_dots(ax, bm, "cross-fitted", "within", labels=True, order=ORDER6, breaks=BREAKS6)
    fit_axis(ax, t.ci_low.min(), t.ci_high.max(), nbins=4)
    ax.set_xlabel("Gene-centred correlation\nwith the Scallion score")
    panel_label(ax, "a", dx=-120)

    # b. stage 2: each candidate family on the genes held out from the choice (median and 2.5th-97.5th percentiles
    # over the splits), and the share of the splits in which it was picked; rows of a
    ax = axes_mm(fig, 79, y0, 26, h, EXT6)
    model_frame(ax, ml, order=ORDER6, breaks=BREAKS6)
    fam = [m for m in ORDER6 if m in SELECTABLE]
    q = {m: np.percentile(spl[f"B_{m}_vs_AM"], [50, 2.5, 97.5]) for m in fam}
    for m in fam:
        i, k = ORDER6.index(m), model_marker(m, ml)
        ax.plot(q[m][1:], [i, i], color=k["mec"], lw=LW_REF, solid_capstyle="butt", zorder=2)
        ax.plot(q[m][0], i, ls="none", ms=3.2, mew=0.6, zorder=3, **k)
        ax.text(1.04, i, pct_text(sel.pick_share[m]), transform=ax.get_yaxis_transform(), fontsize=FS_ANNOT,
                ha="left", va="center", clip_on=False)
    ax.text(1.04, -0.6, "Picked (%)", transform=ax.get_yaxis_transform(), fontsize=FS_ANNOT, ha="left",
            va="bottom", clip_on=False)
    ax.plot([1, 1], [-0.6, len(ORDER6) - 0.4], color=C_INK, lw=LW_REF, ls=(0, (3, 2)), zorder=1)
    fit_axis(ax, min(1, min(v[1] for v in q.values())), max(v[2] for v in q.values()), nbins=4)
    ax.set_xlabel("Squared ratio of burden signal\nto AlphaMissense, held-out genes")
    panel_label(ax, "b", dx=-6)

    # c. permutation of one predictor, cross-fitted
    n = len(perm)
    ax = axes_mm(fig, 138, y0, 40, h, EXT6)
    for i, r in perm.iterrows():
        ax.plot([r.drop_within_low, r.drop_within_high], [i, i], color=C_INK, lw=LW_REF, solid_capstyle="butt")
        ax.plot(r.drop_within, i, "o", ms=3.2, mfc=C_INK, mec=C_INK, mew=0.6)
    ax.plot([0, 0], [-0.6, n - 0.4], color=C_INK, lw=LW_REF, ls=(0, (3, 2)))
    ax.set_yticks(range(n), perm.name)
    ax.set_ylim(n - 0.4, -0.6)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    hi = max(perm.drop_within_high.max(), 0.01)
    ax.set_xlim(-0.004, np.ceil(hi * 100 + 0.2) / 100)
    ax.set_xlabel("Decrease in gene-centred\ncorrelation, predictor permuted")
    panel_label(ax, "c", dx=-52)

    save_figure(fig, "extended_data_fig6_models_predictors", FIG_DIR)


SUPP1 = (90, 74)


def supp_fig1_settings():
    bm = read_tsv("benchmark_models.tsv")
    tr = read_tsv("benchmark_hyperparameter_trials.tsv")
    ml = selected_family(bm)
    W, H = SUPP1
    fig = plt.figure(figsize=(W * MM, H * MM))

    # the 12 settings of each tuned family, cross-fitted; symbol = its best setting (stage 1)
    ax = axes_mm(fig, 43, 14, 36, 56, SUPP1)
    model_frame(ax, ml, labels=True)
    within = bm[(bm.set == "cross-fitted") & (bm.component == "within")].set_index("model").rho
    for i, m in enumerate(ORDER):
        t = tr[tr.model == m]
        k = model_marker(m, ml)
        if len(t) > 1:
            ax.plot(t.rho_within, np.full(len(t), i), "|", ms=4.5, mew=0.5, color=C_GREY, zorder=2)
        ax.plot(within[m], i, ls="none", ms=3.2 if k["marker"] == "o" else 2.8, mew=0.6, zorder=3, **k)
    x = pd.concat([tr[tr.model.isin(ORDER)].rho_within, within[ORDER]])
    fit_axis(ax, x.min(), x.max(), nbins=4)
    ax.set_xlabel("Gene-centred correlation,\n12 settings per model")

    save_figure(fig, "supplementary_fig1_folds_settings", FIG_DIR)


# ---------------------------------------------------------------------------
# Supplementary Fig 2: refits without each predictor, partial dependence
# ---------------------------------------------------------------------------
SUPP2 = (183, 100)


def supp_fig2_refits_partial_dependence():
    perm = permutation_order(read_tsv("importance_permutation.tsv"))
    loo = read_tsv("importance_leave_one_out.tsv").set_index("predictor")
    pdp = read_tsv("monotone_partial_dependence.tsv")
    order = perm.predictor.tolist()
    n = len(order)
    W, H = SUPP2
    fig = plt.figure(figsize=(W * MM, H * MM))

    # a. model refitted without the predictor
    ax = axes_mm(fig, 22, 12, 40, 80, SUPP2)
    t = loo.loc[order]
    for i, (f, r) in enumerate(t.iterrows()):
        ax.plot([r.loss_within_low, r.loss_within_high], [i, i], color=C_INK, lw=LW_REF, solid_capstyle="butt")
        ax.plot(r.loss_within, i, "o", ms=3.2, mfc="white", mec=C_INK, mew=0.6)
    ax.plot([0, 0], [-0.6, n - 0.4], color=C_INK, lw=LW_REF, ls=(0, (3, 2)))
    ax.set_yticks(range(n), t.name)
    ax.set_ylim(n - 0.4, -0.6)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    m = max(abs(t.loss_within_low.min()), t.loss_within_high.max())
    m = np.ceil(m * 100 + 0.1) / 100
    ax.set_xlim(-m, m); ax.set_xticks([-m, -m / 2, 0, m / 2, m])
    ax.set_xlabel("Decrease in gene-centred\ncorrelation, predictor removed")
    panel_label(ax, "a", dx=-52)

    # b. mean prediction as each predictor goes from its 2nd to its 98th percentile, others unchanged
    gx, gy, gw, gh, sx, sy = 95, 12, 17.2, 15.6, 4.2, 5.87
    ymin, ymax = pdp.scallionML.min(), pdp.scallionML.max()
    pad = 0.06 * (ymax - ymin)
    yt = [v for v in MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]).tick_values(ymin - pad, ymax + pad)
          if ymin - pad <= v <= ymax + pad]
    for k, f in enumerate(order):
        row, col = divmod(k, 4)
        ax = axes_mm(fig, gx + col * (gw + sx), gy + (3 - row) * (gh + sy), gw, gh, SUPP2)
        p = pdp[pdp.predictor == f]
        ax.plot(p.quantile_pct, p.scallionML, color=C_INK)
        ax.set_xlim(0, 100); ax.set_ylim(ymin - pad, ymax + pad)
        ax.set_xticks([0, 50, 100], ["0", "50", "100"] if row == 3 else [])
        ax.set_yticks(yt, [f"{v:g}" for v in yt] if col == 0 else [])
        ax.text(0.04, 0.96, NAMES[f], transform=ax.transAxes, fontsize=FS_ANNOT, ha="left", va="top")
        if k == 0:
            panel_label(ax, "b", dx=-26)
    fig.text((gx + 2 * gw + 1.5 * sx) / W, 2.2 / H, "Percentile of the predictor", ha="center", va="bottom",
             fontsize=FS_LABEL)
    fig.text((gx - 11.5) / W, (gy + 2 * gh + 1.5 * sy) / H, "Mean prediction", rotation=90, ha="center",
             va="center", fontsize=FS_LABEL)

    save_figure(fig, "supplementary_fig2_refits_partial_dependence", FIG_DIR)


# ---------------------------------------------------------------------------
# Extended Data Fig 7: ClinVar in genes without a Scallion score
# ---------------------------------------------------------------------------
EXT7 = (100, 92)


def ext_fig7_clinvar_other_genes():
    cv = read_tsv("clinvar_unscored_genes.tsv")
    singles = cv[~cv.model.isin(ROWS_TOP)].sort_values("auroc", ascending=False).model.tolist()
    order = ROWS_TOP + singles
    W, H = EXT7
    fig = plt.figure(figsize=(W * MM, H * MM))

    # AUROC of pathogenic against benign, each predictor on the variants it scores
    ax = axes_mm(fig, 36, 14, 50, 66, EXT7)
    row_dots(ax, cv, order, "auroc", "ci_low", "ci_high")
    t = cv.set_index("model").loc[order]
    fit_axis(ax, t.ci_low.min(), t.ci_high.max(), nbins=4, ceil=1.0)
    ax.set_xlabel("ClinVar AUROC, pathogenic\nagainst benign missense variants")
    for i, m in enumerate(order):
        ax.text(1.10, i, f"{t.coverage_pct[m]:.0f}", fontsize=FS_ANNOT, ha="right", va="center", clip_on=False,
                transform=ax.get_yaxis_transform())
    ax.text(1.10, -1.3, "Variants\nscored (%)", fontsize=FS_ANNOT, ha="right", va="bottom", clip_on=False,
            linespacing=1.1, transform=ax.get_yaxis_transform())

    save_figure(fig, "extended_data_fig7_clinvar_other_genes", FIG_DIR)


FIGURES = {
    "fig3": fig3_scallionml,
    "ext_fig5": ext_fig5_monotone,
    "ext_fig6": ext_fig6_models_predictors,
    "ext_fig7": ext_fig7_clinvar_other_genes,
    "supp_fig1": supp_fig1_settings,
    "supp_fig2": supp_fig2_refits_partial_dependence,
}


def main(args):
    global FIG_DIR
    if args.fig_dir:
        FIG_DIR = args.fig_dir
    use_style()
    for name in args.figures:
        print(f"== {name} ==")
        FIGURES[name]()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Figures of the scallionML section.")
    parser.add_argument("--figures", nargs="+", choices=list(FIGURES), default=list(FIGURES),
                        help="Which to build (default: all)")
    parser.add_argument("--fig-dir", help="Write the figures to this folder instead of the bucket")
    main(parser.parse_args())
