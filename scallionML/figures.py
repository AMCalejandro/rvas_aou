import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle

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
from utils.resources import SCORE, get_scallionml_cv_path, get_scallionml_results_path
from utils.scallionml import ML_NAME, PREDICTOR_NAMES as NAMES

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


# ---------------------------------------------------------------------------
# Fig 4: design, cross-fitted ranking, ClinVar, LoF-like share by percentile
# ---------------------------------------------------------------------------
FIG4 = (183, 128)
ROWS_TOP = ["scallionML", "scallionML_no_clinvar_trained", "rank_mean"]
ROW_NAME = {"scallionML": "scallionML", "scallionML_no_clinvar_trained": "scallionML, 12 predictors",
            "rank_mean": "Mean rank, 16 predictors"}


def box(ax, x, y, w, h, head, lines, fill="white"):
    ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=C_INK, lw=LW_AXIS))
    ax.text(x + 2, y + h - 2, head, fontsize=FS_LABEL, fontweight="bold", va="top", ha="left")
    ax.text(x + 2, y + h - 6.2, "\n".join(lines), fontsize=FS_ANNOT, va="top", ha="left", linespacing=1.3)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=LW_AXIS,
                                 color=C_INK, shrinkA=0, shrinkB=0))


def fig4_marker(model):
    if model == "scallionML":
        return dict(marker="o", mfc=C_INK, mec=C_INK)
    if model == "scallionML_no_clinvar_trained":
        return dict(marker="o", mfc="white", mec=C_INK)
    if model == "rank_mean":
        return dict(marker="D", mfc="white", mec=C_GREY)
    return dict(marker="o", mfc=C_GREY, mec=C_GREY)


def fig4_dots(ax, tab, order, col, lo, hi):
    t = tab.set_index("model").loc[order]
    for i, (m, r) in enumerate(t.iterrows()):
        k = fig4_marker(m)
        ax.plot([r[lo], r[hi]], [i, i], color=k["mec"], lw=LW_REF, solid_capstyle="butt", zorder=2)
        ax.plot(r[col], i, ls="none", ms=3.2 if k["marker"] == "o" else 2.8, mew=0.6, zorder=3, **k)
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.axhline(len(ROWS_TOP) - 0.5, color=C_GREY_LIGHT, lw=LW_REF, zorder=1)


def fig4_overview():
    st = read_json("overview_stats.json")
    rank = read_tsv("crossfit_ranking.tsv")
    cv = read_tsv("clinvar_unscored_genes.tsv")
    byp = read_tsv("crossfit_by_percentile.tsv")
    W, H = FIG4
    fig = plt.figure(figsize=(W * MM, H * MM))

    # a. design: what is predicted, from what, with which constraint, and how it is evaluated
    ax = axes_mm(fig, 0, 92, W, 36, FIG4)
    ax.set_xlim(0, W); ax.set_ylim(0, 36); ax.axis("off")
    ax.text(3, 33.5, "a", fontsize=FS_PANEL, fontweight="bold", va="center", ha="left")
    preds = [NAMES[f] for f in ["AM", "esm1b", "ESM_1v", "EVE", "popEVE", "cpt", "gpn_msa", "MisFit_D", "MisFit_S",
                                "cadd", "phylop", "sift", "polyphen", "gmvp", "mcap", "mpc"]]
    box(ax, 6, 17.5, 56, 13.5, "Target: Scallion score",
        [f"{st['train_variants']:,} missense variants", f"{st['train_genes']} genes with a pLoF association"])
    box(ax, 6, 1.5, 56, 13.5, f"Inputs: {st['n_predictors']} variant effect predictors",
        [", ".join(preds[:5]) + ",", ", ".join(preds[5:11]) + ",", ", ".join(preds[11:])])
    box(ax, 70, 9, 46, 15, "scallionML",
        ["Mean of five gradient-boosted tree", "models, constrained never to decrease", "when a predictor increases"],
        fill="#ececec")
    box(ax, 127, 9, 50, 15, "Output: predicted LoF-likeness",
        [f"{st['genebass_missense_variants']:,} missense variants", f"{st['genebass_genes']:,} genes"])
    arrow(ax, 62, 24, 70, 19.5); arrow(ax, 62, 8.5, 70, 13.5); arrow(ax, 116, 16.5, 127, 16.5)
    x0, w = 70, 46                                     # gene folds: each scored by the fits that left it out
    x = x0
    for k, n in enumerate(st["fold_genes"]):
        wk = w * n / st["train_genes"]
        ax.add_patch(Rectangle((x, 3.2), wk, 2.2, fc=C_INK if k == 0 else C_GREY_LIGHT, ec="white", lw=0.4))
        x += wk
    ax.text(x0, 6.1, f"{st['n_folds']} folds of genes, each scored by", fontsize=FS_ANNOT, va="bottom", ha="left")
    ax.text(x0 + w, 2.5, "models fitted without it (b, d)", fontsize=FS_ANNOT, va="top", ha="right")
    ax.text(127 + 2, 6.1, f"ClinVar, {st['clinvar_genes']:,} genes without", fontsize=FS_ANNOT, va="bottom", ha="left")
    ax.text(127 + 2, 5.6, "a Scallion score (c)", fontsize=FS_ANNOT, va="top", ha="left")

    # b. within-gene rank correlation with the Scallion score, cross-fitted
    singles = rank[~rank.model.isin(ROWS_TOP + ["scallionML_single_fit"])].sort_values(
        "rho_within", ascending=False).model.tolist()
    order = ROWS_TOP + singles
    labels = [ROW_NAME.get(m, NAMES.get(m, m)) for m in order]
    ax = axes_mm(fig, 37, 10, 42, 72, FIG4)
    fig4_dots(ax, rank, order, "rho_within", "ci_low", "ci_high")
    ax.set_yticks(range(len(order)), labels)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlim(0, 0.25); ax.set_xticks([0, 0.1, 0.2])
    ax.set_xlabel("Within-gene Spearman correlation\nwith the Scallion score")
    panel_label(ax, "b", dx=-98)

    # c. ClinVar, genes without a Scallion score (same rows)
    ax = axes_mm(fig, 85, 10, 36, 72, FIG4)
    fig4_dots(ax, cv, order, "auroc", "ci_low", "ci_high")
    ax.set_yticks([])
    ax.set_xlim(0.83, 1.0); ax.set_xticks([0.85, 0.9, 0.95, 1.0], ["0.85", "0.90", "0.95", "1.00"])
    ax.set_xlabel("ClinVar AUROC, genes\nwithout a Scallion score")
    panel_label(ax, "c", dx=-6)

    # d. share of LoF-like variants by percentile of the prediction, cross-fitted
    ax = axes_mm(fig, 136, 10, 44, 72, FIG4)
    g = byp[byp.percentile == "global"]
    bins = g[g.model == "scallionML"].bin.tolist()
    x = np.arange(len(bins))
    for m, c, dx, lab in (("AM", C_GREY, 0.08, "AlphaMissense"), ("scallionML", C_INK, -0.08, "scallionML")):
        t = g[g.model == m].set_index("bin").loc[bins]
        ax.errorbar(x + dx, t.pct_lof_like, yerr=[t.pct_lof_like - t.pct_ci_low, t.pct_ci_high - t.pct_lof_like],
                    color=c, lw=LW_DATA, elinewidth=LW_REF, marker="o", ms=3, mec="white", mew=0.4, capsize=0,
                    clip_on=False, label=lab)
    base = st["informative_lof_like_pct"]
    ax.axhline(base, color=C_INK, lw=LW_REF, ls=(0, (3, 2)))
    ax.text(len(bins) - 0.65, base - 0.35, "All informative variants", fontsize=FS_ANNOT, ha="right", va="top")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="upper left", handlelength=1.6)
    ax.set_xticks(x, bins, rotation=0)
    ax.set_xlim(-0.4, len(bins) - 0.6)
    ax.set_ylim(0, 24); ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Percentile of the prediction,\ncross-fitted")
    ax.set_ylabel("LoF-like variants (Scallion score > 0.5) (%)")
    panel_label(ax, "d", dx=-24)

    save_figure(fig, "fig4_scallionml_overview", FIG_DIR)


# ---------------------------------------------------------------------------
# Extended Data Fig 2: why the model is monotone
# ---------------------------------------------------------------------------
EXT2 = (183, 122)
GENE_FEATURE = "MisFit_S"                         # the predictor the unconstrained model reverses most


def ext_fig2_monotone():
    pw = read_tsv("monotone_predictor_within_between.tsv")
    gm = read_tsv("monotone_gene_means.tsv")
    pdp = read_tsv("monotone_partial_dependence.tsv")
    dec = read_tsv("monotone_decomposition.tsv")
    adj = read_tsv("monotone_constraint_adjustment.tsv").set_index("predictor")
    n_loeuf = read_json("monotone_constraint_stats.json")["genes_with_loeuf"]
    W, H = EXT2
    fig = plt.figure(figsize=(W * MM, H * MM))

    # a. each predictor: correlation with the Scallion score within genes and between genes
    ax = axes_mm(fig, 24, 12, 36, 102, EXT2)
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
    ax = axes_mm(fig, 65, 12, 32, 102, EXT2)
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
    ax = axes_mm(fig, 114, 72, 27, 42, EXT2)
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
    panel_label(ax, "c", dx=-13)

    # d. partial dependence of the two models on that predictor
    ax = axes_mm(fig, 154, 72, 26, 42, EXT2)
    p = pdp[pdp.predictor == GENE_FEATURE]
    ax.plot(p.quantile_pct, p.free_xgb, color=C_GREY, ls=(0, (4, 1.5)))
    ax.plot(p.quantile_pct, p[ML_NAME], color=C_INK)
    ax.text(80, 0.0665, "Unconstrained", fontsize=FS_ANNOT, ha="right", va="top")
    ax.text(98, 0.0801, "Monotone", fontsize=FS_ANNOT, ha="right", va="bottom")
    ax.set_ylim(0.058, 0.088)
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel(f"{NAMES[GENE_FEATURE]} (percentile)")
    ax.set_ylabel("Mean prediction")
    panel_label(ax, "d", dx=-13)

    # e. what the unconstrained model gains: between genes, not within genes
    ax = axes_mm(fig, 132, 12, 48, 42, EXT2)
    for i, c in enumerate(("between", "within")):
        for m, dy, kw in (("free_xgb", -0.15, dict(mfc="white", mec=C_GREY)), (ML_NAME, 0.15, dict(mfc=C_INK, mec=C_INK))):
            r = dec[(dec.component == c) & (dec.model == m)].iloc[0]
            ax.plot([r.ci_low, r.ci_high], [i + dy, i + dy], color=kw["mec"], lw=LW_REF, solid_capstyle="butt")
            ax.plot(r.rho, i + dy, "o", ms=3.2, mew=0.6, **kw)
    ax.set_yticks([0, 1], ["Between genes", "Within genes"])
    n = int(dec.n_genes.iloc[0])
    ax.text(0.005, -0.75, f"Cross-fitted, {n} genes", fontsize=FS_ANNOT, ha="left", va="center", fontweight="bold")
    ax.set_ylim(1.6, -1.2)
    ax.set_xlim(0, 0.52); ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.plot([], [], "o", ms=3.2, mfc="white", mec=C_GREY, mew=0.6, label="Unconstrained")
    ax.plot([], [], "o", ms=3.2, mfc=C_INK, mec=C_INK, label="Monotone (scallionML)")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, columnspacing=1.2, handletextpad=0.2)
    ax.set_xlabel("Spearman correlation with the Scallion score")
    panel_label(ax, "e", dx=-31)

    save_figure(fig, "extended_data_fig2_monotone_constraint", FIG_DIR)


# ---------------------------------------------------------------------------
# Extended Data Fig 3: model comparison
# ---------------------------------------------------------------------------
EXT3 = (183, 78)
ORDER = [ML_NAME, "mono_hgb", "mono_lgbm", "mono_xgb", "mono_gam", "pos_linear", "rank_mean", "single:AM", "free_xgb"]
LABEL = {ML_NAME: "scallionML (mean of five fits)", "mono_hgb": "Monotone trees, one fit",
         "mono_lgbm": "Monotone trees, LightGBM", "mono_xgb": "Monotone trees, XGBoost",
         "mono_gam": "Monotone trees, additive", "pos_linear": "Non-negative linear",
         "rank_mean": "Mean rank, 16 predictors", "single:AM": "AlphaMissense alone",
         "free_xgb": "Unconstrained trees, XGBoost"}
BREAKS = [4.5, 5.5, 7.5]                          # between families


def ext3_marker(m):
    if m == ML_NAME:
        return dict(marker="o", mfc=C_INK, mec=C_INK)
    if m.startswith("mono_") or m == "pos_linear":
        return dict(marker="o", mfc="white", mec=C_INK)
    if m == "free_xgb":
        return dict(marker="s", mfc="white", mec=C_GREY)
    return dict(marker="D", mfc="white", mec=C_GREY)


def ext3_frame(ax, ref=None):
    ax.set_ylim(len(ORDER) - 0.4, -0.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    for b in BREAKS:
        ax.axhline(b, color=C_GREY_LIGHT, lw=LW_REF, zorder=1)
    if ref is not None:
        ax.plot([ref, ref], [-0.6, len(ORDER) - 0.4], color=C_GREY, lw=LW_REF, ls=(0, (3, 2)), zorder=1)


def ext3_dots(ax, bm, sname, comp):
    t = bm[(bm.set == sname) & (bm.component == comp)].set_index("model").loc[ORDER]
    ext3_frame(ax, ref=t.rho[ORDER[0]])
    for i, (m, r) in enumerate(t.iterrows()):
        k = ext3_marker(m)
        ax.plot([r.ci_low, r.ci_high], [i, i], color=k["mec"], lw=LW_REF, solid_capstyle="butt", zorder=2)
        ax.plot(r.rho, i, ls="none", ms=3.2 if k["marker"] == "o" else 2.8, mew=0.6, zorder=3, **k)
    return t


def ext_fig3_model_comparison():
    bm = read_tsv("benchmark_models.tsv")
    tr = read_tsv("benchmark_hyperparameter_trials.tsv")
    with open_file(get_scallionml_cv_path("fold_noise")) as f:
        fn = pd.read_csv(f, sep="\t")
    fn = fn[(fn.folds == "random") & ((fn.model != ML_NAME) | (fn.candidate == "scallionML"))]
    W, H = EXT3
    fig = plt.figure(figsize=(W * MM, H * MM))
    x0, w, gap, y0, h = 43, 30, 5.5, 13, 54

    # a. within genes, cross-fitted (the folds of the Genebass cross-fit)
    ax = axes_mm(fig, x0, y0, w, h, EXT3)
    ext3_dots(ax, bm, "cross-fitted", "within")
    ax.set_xlim(0.12, 0.25); ax.set_xticks([0.15, 0.20, 0.25], ["0.15", "0.20", "0.25"])
    ax.set_title("Within genes,\ncross-fitted", fontsize=FS_LABEL, pad=4)
    ax.set_yticks(range(len(ORDER)), [LABEL[m] for m in ORDER])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.get_yticklabels()[0].set_fontweight("bold")
    panel_label(ax, "a", dx=-112, dy=14)

    # b. within genes over random assignments of the genes to the folds: one tick per assignment, dot = mean
    ax = axes_mm(fig, x0 + (w + gap), y0, w, h, EXT3)
    ext3_frame(ax, ref=fn[fn.model == ML_NAME].rho_hq_within.mean())
    for i, m in enumerate(ORDER):
        t = fn[fn.model == m]
        if len(t) == 0:
            continue
        k = ext3_marker(m)
        ax.plot(t.rho_hq_within, np.full(len(t), i), "|", ms=4.5, mew=0.5, color=C_GREY, zorder=2)
        ax.plot(t.rho_hq_within.mean(), i, ls="none", ms=3.2 if k["marker"] == "o" else 2.8, mew=0.6, zorder=3, **k)
    ax.set_xlim(0.12, 0.25); ax.set_xticks([0.15, 0.20, 0.25], ["0.15", "0.20", "0.25"])
    ax.set_title(f"Within genes, {fn.assignment.nunique()}\nfold assignments", fontsize=FS_LABEL, pad=4)
    panel_label(ax, "b", dx=-6, dy=14)

    # c. between genes, cross-fitted
    ax = axes_mm(fig, x0 + 2 * (w + gap), y0, w, h, EXT3)
    ext3_dots(ax, bm, "cross-fitted", "between")
    ax.set_xlim(-0.05, 0.35); ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.set_title("Between genes,\ncross-fitted", fontsize=FS_LABEL, pad=4)
    panel_label(ax, "c", dx=-6, dy=14)
    fig.text((x0 + 1.5 * w + gap) / W, 2.2 / H, "Spearman correlation with the Scallion score", ha="center",
             va="bottom", fontsize=FS_LABEL)

    # d. the 12 settings of each tuned model (within-gene correlation, cross-fitted); dot = the setting used
    ax = axes_mm(fig, x0 + 3 * (w + gap), y0, w, h, EXT3)
    ext3_frame(ax)
    within = bm[(bm.set == "cross-fitted") & (bm.component == "within")].set_index("model").rho
    for i, m in enumerate(ORDER):
        t = tr[tr.model == m]
        k = ext3_marker(m)
        if len(t) > 1:
            ax.plot(t.rho_within, np.full(len(t), i), "|", ms=4.5, mew=0.5, color=C_GREY, zorder=2)
        ax.plot(within[m], i, ls="none", ms=3.2 if k["marker"] == "o" else 2.8, mew=0.6, zorder=3, **k)
    ax.set_xlim(0.12, 0.25); ax.set_xticks([0.15, 0.20, 0.25], ["0.15", "0.20", "0.25"])
    ax.set_title("Within genes,\n12 settings per model", fontsize=FS_LABEL, pad=4)
    ax.set_xlabel("Spearman correlation")
    panel_label(ax, "d", dx=-6, dy=14)

    save_figure(fig, "extended_data_fig3_model_comparison", FIG_DIR)


# ---------------------------------------------------------------------------
# Extended Data Fig 4: contribution of each predictor
# ---------------------------------------------------------------------------
EXT4 = (183, 100)


def ext_fig4_predictor_contribution():
    perm = read_tsv("importance_permutation.tsv")
    loo = read_tsv("importance_leave_one_out.tsv").set_index("predictor")
    seed = read_tsv("importance_seed.tsv")
    pdp = read_tsv("monotone_partial_dependence.tsv")
    perm = perm.sort_values("drop_within", ascending=False).reset_index(drop=True)
    order = perm.predictor.tolist()
    n = len(order)
    W, H = EXT4
    fig = plt.figure(figsize=(W * MM, H * MM))

    # a. permutation of one predictor, cross-fitted
    ax = axes_mm(fig, 20, 12, 30, 80, EXT4)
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
    ax.set_xlabel("Decrease in within-gene\ncorrelation, predictor permuted")
    panel_label(ax, "a", dx=-50)

    # b. model refitted without the predictor; band = the model (mean of five fits) refitted with other seeds
    ax = axes_mm(fig, 56, 12, 30, 80, EXT4)
    sd = seed[seed.kind == "mean_of_five"].within_minus_model
    lo, hi = -sd.max(), -sd.min()
    ax.axvspan(lo, hi, color=C_GREY_LIGHT, lw=0, zorder=0)
    t = loo.loc[order]
    for i, (f, r) in enumerate(t.iterrows()):
        ax.plot([r.loss_within_low, r.loss_within_high], [i, i], color=C_INK, lw=LW_REF, solid_capstyle="butt")
        ax.plot(r.loss_within, i, "o", ms=3.2, mfc="white", mec=C_INK, mew=0.6)
    ax.plot([0, 0], [-0.6, n - 0.4], color=C_INK, lw=LW_REF, ls=(0, (3, 2)))
    ax.set_yticks([])
    ax.set_ylim(n - 0.4, -0.6)
    ax.spines["left"].set_visible(False)
    m = max(abs(t.loss_within_low.min()), t.loss_within_high.max(), abs(lo), abs(hi))
    m = np.ceil(m * 100 + 0.1) / 100
    ax.set_xlim(-m, m)
    ax.set_xlabel("Decrease in within-gene\ncorrelation, predictor removed")
    panel_label(ax, "b", dx=-6)

    # c. mean prediction as each predictor goes from its 2nd to its 98th percentile, others unchanged
    gx, gy, gw, gh, sx, sy = 100, 12, 17.2, 15.6, 4.2, 5.87
    ymin, ymax = pdp[ML_NAME].min(), pdp[ML_NAME].max()
    pad = 0.06 * (ymax - ymin)
    for k, f in enumerate(order):
        row, col = divmod(k, 4)
        ax = axes_mm(fig, gx + col * (gw + sx), gy + (3 - row) * (gh + sy), gw, gh, EXT4)
        p = pdp[pdp.predictor == f]
        ax.plot(p.quantile_pct, p[ML_NAME], color=C_INK)
        ax.set_xlim(0, 100); ax.set_ylim(ymin - pad, ymax + pad)
        ax.set_xticks([0, 50, 100], ["0", "50", "100"] if row == 3 else [])
        yt = [v for v in (0.07, 0.08, 0.09) if ymin - pad <= v <= ymax + pad]
        ax.set_yticks(yt, [f"{v:.2f}" for v in yt] if col == 0 else [])
        ax.text(0.04, 0.96, NAMES[f], transform=ax.transAxes, fontsize=FS_ANNOT, ha="left", va="top")
        if k == 0:
            panel_label(ax, "c", dx=-26)
    fig.text((gx + 2 * gw + 1.5 * sx) / W, 2.2 / H, "Percentile of the predictor", ha="center", va="bottom",
             fontsize=FS_LABEL)
    fig.text((gx - 11.5) / W, (gy + 2 * gh + 1.5 * sy) / H, "Mean prediction", rotation=90, ha="center",
             va="center", fontsize=FS_LABEL)

    save_figure(fig, "extended_data_fig4_predictor_contribution", FIG_DIR)


FIGURES = {
    "fig4": fig4_overview,
    "ext_fig2": ext_fig2_monotone,
    "ext_fig3": ext_fig3_model_comparison,
    "ext_fig4": ext_fig4_predictor_contribution,
}


def main(args):
    use_style()
    for name in args.figures:
        print(f"== {name} ==")
        FIGURES[name]()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Figures of the scallionML section.")
    parser.add_argument("--figures", nargs="+", choices=list(FIGURES), default=list(FIGURES),
                        help="Which to build (default: all)")
    main(parser.parse_args())
