import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scallionML.figures import arrow, axes_mm, box
from utils.io import open_file
from utils.plotting import (
    C_GREY,
    C_GREY_LIGHT,
    C_INK,
    FS_ANNOT,
    FS_PANEL,
    LW_DATA,
    LW_REF,
    MM,
    panel_label,
    save_figure,
    use_style,
)
from utils.resources import get_scallionml_prediction_path, get_weighted_burden_results_path
from weighted_burden.build_tables import NAMES, SIG

FIG_DIR = get_weighted_burden_results_path("figures", "").rstrip("/")
W_MM = 183
CD_ROWS = ["rank_mean__pg", "scallionML__pg", "AM__gc", "rank_mean__gc", "scallionML__gc"]
LEVEL_ROWS = ["scallionML__gc", "rank_mean__gc", "AM__gc", "scallionML__pg", "rank_mean__pg", "AM__pg",
              "genebass_baseline", "shuf_pg", "syn"]
LEVEL_NAMES = {**NAMES, "syn": "Synonymous burden", "shuf_pg": "Shuffled percentile weights"}


def read_tsv(name):
    with open_file(get_weighted_burden_results_path("tables", name)) as f:
        return pd.read_csv(f, sep="\t")


def read_json(name):
    with open_file(get_weighted_burden_results_path("tables", name)) as f:
        return json.load(f)


def marker_kw(col):
    """Marker of a weight: the score sets the symbol, as in Fig 4."""
    if col.startswith("scallionML"):
        return dict(marker="o", mfc=C_INK, mec=C_INK)
    if col.startswith("rank_mean"):
        return dict(marker="D", mfc="white", mec=C_GREY)
    if col.startswith("AM"):
        return dict(marker="o", mfc=C_GREY, mec=C_GREY)
    if col == "syn":
        return dict(marker="x", mfc=C_GREY, mec=C_GREY)
    return dict(marker="s", mfc="white", mec=C_GREY)           # unweighted and shuffled weights


def forest(ax, rows, breaks=()):
    """rows: list of (column, value, lo, hi); lo/hi may be None. One row per line, first row on top."""
    for i, (c, v, lo, hi) in enumerate(rows):
        k = marker_kw(c)
        if lo is not None:
            ax.plot([lo, hi], [i, i], color=k["mec"], lw=LW_REF, solid_capstyle="butt", zorder=2)
        ax.plot(v, i, ls="none", ms=3.2 if k["marker"] == "o" else 2.8, mew=0.6, zorder=3, clip_on=False, **k)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    for b in breaks:
        ax.axhline(b - 0.5, color=C_GREY_LIGHT, lw=LW_REF, zorder=1)


def bold_scallionml(ax, rows):
    ax.set_yticks(range(len(rows)), [NAMES[c] for c in rows])
    for t, c in zip(ax.get_yticklabels(), rows):
        if c.startswith("scallionML"):
            t.set_fontweight("bold")


def pad_limits(ax, lo, hi, frac=0.06):
    d = (hi - lo) * frac
    ax.set_xlim(lo - d, hi + d)


# ---------------------------------------------------------------------------
# Fig 5: design (a), the calibrated weight (b), signal against AlphaMissense percentile weights in the reference
# genes (c) and the nominal genes (d), genes with a pLoF-supported association (e)
# ---------------------------------------------------------------------------
def fig5_weighted_burden():
    H = 88
    page = (W_MM, H)
    st = read_json("burden_stats.json")
    con = read_tsv("signal_contrasts.tsv")
    with open_file(get_scallionml_prediction_path("calibration_curves")) as f:
        cur = pd.read_csv(f, sep="\t")
    hits = read_tsv("threshold_quantitative_tail_hits.tsv")
    fig = plt.figure(figsize=(W_MM * MM, H * MM))

    ax = axes_mm(fig, 0, 55, 130, 33, page)
    ax.set_xlim(0, 130); ax.set_ylim(0, 33); ax.axis("off")
    ax.text(3, 30.5, "a", fontsize=FS_PANEL, fontweight="bold", va="center", ha="left")
    box(ax, 6, 14.5, 36, 13.5, "Score of a variant", ["AlphaMissense", "Mean rank, 16 predictors",
                                                      "scallionML, fitted without the gene"])
    box(ax, 47, 14.5, 38, 13.5, "Weight", ["Percentile: rank within the gene",
                                           "Calibrated: expected LoF-likeness", "at the exome-wide rank (b)"],
        fill="#ececec")
    box(ax, 90, 14.5, 38, 13.5, "Weighted missense burden",
        [f"{st['phenotypes']:,} quantitative traits", f"{st['genes_tested']:,} genes, UK Biobank"])
    arrow(ax, 42, 21.2, 47, 21.2); arrow(ax, 85, 21.2, 90, 21.2)
    ax.text(6, 10.3, "Burden z, signed by the direction of the pLoF burden effect of the gene on the trait",
            fontsize=FS_ANNOT, va="top", ha="left")
    ax.text(6, 6.6, f"{st['reference_genes']} genes with a pLoF association, {st['reference_pairs']:,} gene–trait "
            "pairs (c)", fontsize=FS_ANNOT, va="top", ha="left")
    ax.text(6, 2.9, f"{st['nominal_genes']:,} other genes with nominal pLoF evidence, {st['nominal_pairs']:,} "
            "pairs (d)", fontsize=FS_ANNOT, va="top", ha="left")

    ax = axes_mm(fig, 146, 65, 33, 19, page)
    for c, col, lab in (("AM", C_GREY, "AlphaMissense"), ("scallionML", C_INK, "scallionML")):
        for _, f in cur[cur.score == c].groupby("fold_left_out"):
            ax.plot(100 * f.gpct, f.delta_iso, color=col, lw=0.5, alpha=0.6)
        ax.plot([], [], color=col, lw=LW_DATA, label=lab)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="upper left", handlelength=1.4)
    ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100]); ax.set_ylim(0, 0.5); ax.set_yticks([0, 0.2, 0.4])
    ax.set_xlabel("Percentile of the score,\nall missense variants"); ax.set_ylabel("Calibrated weight")
    panel_label(ax, "b", dx=-26)

    for letter, stratum, x0, lim, ticks, sub in (
            ("c", "reference", 44, (-0.02, 0.27), [0, 0.1, 0.2], f"{st['reference_genes']} genes, pLoF association"),
            ("d", "nominal", 91, (-0.003, 0.04), [0, 0.01, 0.02, 0.03, 0.04],
             f"{st['nominal_genes']:,} genes, nominal pLoF evidence")):
        ax = axes_mm(fig, x0, 18, 41, 22, page)
        t = con[(con.stratum == stratum) & (con.genes == "all") & (con.b == "AM__pg")].drop_duplicates("a").set_index("a")
        forest(ax, [(c, t["diff"][c], t.ci_lo[c], t.ci_hi[c]) for c in CD_ROWS], breaks=[2])
        ax.axvline(0, color=C_INK, lw=LW_REF, ls=(0, (3, 2)), zorder=1)
        ax.set_xlim(*lim); ax.set_xticks(ticks)
        ax.set_xlabel(f"Signed burden signal, difference\nfrom AlphaMissense percentile\n({sub})")
        if letter == "c":
            bold_scallionml(ax, CD_ROWS)
            panel_label(ax, "c", dx=-112)
        else:
            ax.set_yticks([])
            panel_label(ax, "d", dx=-8)

    # e: genes outside the reference genes with a pLoF-supported association (missense P < 2.5e-6, pLoF P < 0.05,
    # same direction); AlphaMissense percentile weights are the dashed line, as in c and d
    h = hits[np.isclose(hits.threshold, SIG)].set_index("weight")
    ax = axes_mm(fig, 138, 18, 41, 22, page)
    forest(ax, [(c, h.sup05_genes[c], h.sup05_genes_lo[c], h.sup05_genes_hi[c]) for c in CD_ROWS], breaks=[2])
    ax.axvline(h.sup05_genes["AM__pg"], color=C_INK, lw=LW_REF, ls=(0, (3, 2)), zorder=1)
    ax.axvline(h.sup05_genes["genebass_baseline"], color=C_GREY, lw=LW_REF, ls=(0, (1, 2)), zorder=1)
    ax.text(h.sup05_genes["genebass_baseline"] + 2, 3.1, "Unweighted", fontsize=FS_ANNOT, color=C_GREY, va="center",
            ha="left", rotation=90)
    ax.set_yticks([])
    ax.set_xlim(40, 135); ax.set_xticks([50, 75, 100, 125])
    ax.set_xlabel("Genes with a pLoF-supported\nassociation, outside the\ngenes with a pLoF association")
    panel_label(ax, "e", dx=-8)
    save_figure(fig, "fig5_weighted_burden", FIG_DIR)


# ---------------------------------------------------------------------------
# Extended Data Fig 5: controls (a, levels in the nominal genes) and scallionML against AlphaMissense by stratum
# of the pLoF evidence, down to the negative control (b)
# ---------------------------------------------------------------------------
ED5_STRATA = [("reference", "< 2.5 × 10$^{-6}$\n(reference)"), ("nominal_2.5e-6_1e-4", "2.5 × 10$^{-6}$\nto 10$^{-4}$"),
              ("nominal_1e-4_1e-3", "10$^{-4}$\nto 10$^{-3}$"), ("weak_1e-3_0.05", "10$^{-3}$\nto 0.05"),
              ("negative_control_over_0.5", "> 0.5")]


def ext_fig5_controls():
    H = 62
    page = (W_MM, H)
    lev = read_tsv("signal_levels.tsv")
    con = read_tsv("signal_contrasts.tsv")
    st = read_json("burden_stats.json")
    fig = plt.figure(figsize=(W_MM * MM, H * MM))

    t = lev[(lev.stratum == "nominal") & (lev.genes == "all")].set_index("weight")
    ax = axes_mm(fig, 46, 14, 44, 42, page)
    forest(ax, [(c, t["mean"][c], t.ci_lo[c], t.ci_hi[c]) for c in LEVEL_ROWS], breaks=[3, 6])
    ax.axvline(0, color=C_INK, lw=LW_REF, ls=(0, (3, 2)), zorder=1)
    assert int(t.n_genes["AM__pg"]) == st["nominal_genes"]
    ax.set_xlabel(f"Signed burden signal,\n{st['nominal_genes']:,} genes with nominal pLoF evidence")
    ax.set_yticks(range(len(LEVEL_ROWS)), [LEVEL_NAMES[c] for c in LEVEL_ROWS])
    ax.set_xlim(-0.015, 0.25)
    panel_label(ax, "a", dx=-118)

    x = np.arange(len(ED5_STRATA))
    series = [("scallionML__pg", "AM__pg", "Percentile weights", dict(marker="o", mfc="white", mec=C_INK)),
              ("scallionML__gc", "AM__gc", "Calibrated weights", dict(marker="o", mfc=C_INK, mec=C_INK))]
    ax = axes_mm(fig, 114, 14, 65, 42, page)
    for j, (a, b, lab, k) in enumerate(series):
        t = con[(con.genes == "all") & (con.a == a) & (con.b == b)].drop_duplicates("stratum").set_index("stratum")
        for i, (s, _) in enumerate(ED5_STRATA):
            xx = i + (j - 0.5) * 0.24
            ax.plot([xx, xx], [t.ratio_sq_lo[s], t.ratio_sq_hi[s]], color=k["mec"], lw=LW_REF, zorder=2)
            ax.plot(xx, t.ratio_sq[s], ls="none", ms=3.2, mew=0.6, zorder=3, label=lab if i == 0 else None, **k)
    ax.axhline(1, color=C_INK, lw=LW_REF, ls=(0, (3, 2)), zorder=1)
    ax.set_xticks(x, [s[1] for s in ED5_STRATA]); ax.set_xlim(-0.6, len(ED5_STRATA) - 0.4)
    ax.set_ylim(0.9, 1.85); ax.set_yticks([1.0, 1.2, 1.4, 1.6, 1.8])
    ax.set_xlabel(r"$\it{P}$ value of the pLoF burden test of the gene–trait pair")
    ax.set_ylabel("Squared ratio of signed burden signal,\nscallionML to AlphaMissense")
    ax.legend(loc="upper left", handlelength=1.0)
    panel_label(ax, "b", dx=-42)
    save_figure(fig, "extended_data_fig5_burden_controls", FIG_DIR)


# ---------------------------------------------------------------------------
# Extended Data Fig 6: scallionML against AlphaMissense and the mean rank under nine weights (a, genes without a
# pLoF association; b, reference genes), and genes with a pLoF-supported association per score and weight (c)
# ---------------------------------------------------------------------------
ED6_KINDS = [("pg", "Percentile within the gene"), ("gr", "Rank across all variants"), ("gp2", "Rank, power 2"),
             ("gp4", "Rank, power 4"), ("gp8", "Rank, power 8"), ("cv", "ClinVar curve on the rank"),
             ("pp4", "Percentile within the gene, power 4"), ("pc", "Scallion curve on the percentile"),
             ("gc", "Calibrated on Scallion")]
ED6_N_FLAT = 3                                     # rows above the line: percentile, rank, rank squared
ED6_OFF = 0.17


def ext_fig6_steep_weights():
    H = 104
    page = (W_MM, H)
    con = read_tsv("steep_quantitative_signal_contrasts.tsv")
    hit = read_tsv("steep_quantitative_tail_hits.tsv")
    hit = hit[np.isclose(hit.threshold, SIG)].set_index("weight")
    con = con[con.genes == "all"]
    fig = plt.figure(figsize=(W_MM * MM, H * MM))
    y = np.arange(len(ED6_KINDS))
    comp = (("AM", "AlphaMissense", -ED6_OFF), ("rank_mean", "Mean rank", ED6_OFF))

    for letter, stratum, x0, xlim in (("a", "nominal", 54, (0.88, 1.56)), ("b", "reference", 100, (0.88, 1.56))):
        ax = axes_mm(fig, x0, 16, 40, 66, page)
        n = None
        for other, lab, off in comp:
            for i, (k, _) in enumerate(ED6_KINDS):
                r = con[(con.stratum == stratum) & (con.a == f"scallionML__{k}") & (con.b == f"{other}__{k}")]
                assert len(r) == 1, (stratum, k, other, len(r))
                r = r.iloc[0]; n = int(r.n_genes); kw = marker_kw(other)
                ax.plot([r.ratio_sq_lo, r.ratio_sq_hi], [i + off, i + off], color=kw["mec"], lw=LW_REF, zorder=2)
                ax.plot(r.ratio_sq, i + off, ls="none", ms=3.2 if kw["marker"] == "o" else 2.8, mew=0.6, zorder=3,
                        label=lab if i == 0 else None, **kw)
        ax.axvline(1, color=C_INK, lw=LW_REF, ls=(0, (3, 2)), zorder=1)
        ax.axhline(ED6_N_FLAT - 0.5, color=C_GREY_LIGHT, lw=LW_REF, zorder=1)
        ax.set_ylim(len(ED6_KINDS) - 0.4, -0.6); ax.set_xlim(*xlim); ax.set_xticks([1.0, 1.2, 1.4])
        ax.tick_params(axis="y", length=0, pad=3); ax.spines["left"].set_visible(False)
        what = "genes without a pLoF association" if stratum == "nominal" else "genes with a pLoF association"
        ax.set_xlabel(f"Squared ratio of signed burden signal,\nscallionML to the other score,\n{n:,} {what}")
        if letter == "a":
            ax.set_yticks(y, [k[1] for k in ED6_KINDS]); panel_label(ax, "a", dx=-136)
            ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), handlelength=1.0, title="scallionML against",
                      alignment="left", ncols=2, columnspacing=1.0)
        else:
            ax.set_yticks([]); panel_label(ax, "b", dx=-8)

    ax = axes_mm(fig, 146, 16, 33, 66, page)
    for score, off, lab in (("scallionML", -0.22, "scallionML"), ("rank_mean", 0.0, "Mean rank"),
                            ("AM", 0.22, "AlphaMissense")):
        kw = marker_kw(score)
        for i, (k, _) in enumerate(ED6_KINDS):
            r = hit.loc[f"{score}__{k}"]
            ax.plot([r.sup05_genes_lo, r.sup05_genes_hi], [i + off, i + off], color=kw["mec"], lw=LW_REF, zorder=2)
            ax.plot(r.sup05_genes, i + off, ls="none", ms=3.2 if kw["marker"] == "o" else 2.8, mew=0.6, zorder=3,
                    label=lab if i == 0 else None, **kw)
    u = hit.loc["genebass_baseline"]
    ax.axvline(u.sup05_genes, color=C_GREY, lw=LW_REF, ls=(0, (1, 2)), zorder=1)
    ax.text(u.sup05_genes + 2, 5.5, "Unweighted", fontsize=6, color=C_GREY, va="center", ha="left", rotation=90)
    ax.axhline(ED6_N_FLAT - 0.5, color=C_GREY_LIGHT, lw=LW_REF, zorder=1)
    ax.set_ylim(len(ED6_KINDS) - 0.4, -0.6); ax.set_yticks([]); ax.set_xlim(40, 140)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Genes with a pLoF-supported\nassociation")
    ax.legend(loc="lower left", handlelength=1.0, bbox_to_anchor=(0.12, 1.0))
    panel_label(ax, "c", dx=-8)
    save_figure(fig, "extended_data_fig6_steep_weights", FIG_DIR)


# ---------------------------------------------------------------------------
# Supplementary Fig 1: binary traits, levels with the controls (a, b) and differences from AlphaMissense
# percentile weights (c, d), in the reference genes and the nominal genes
# ---------------------------------------------------------------------------
def supp_fig1_binary_traits():
    H = 104
    page = (W_MM, H)
    lev = read_tsv("binary_signal_levels.tsv")
    con = read_tsv("binary_signal_contrasts.tsv")
    lev, con = lev[lev.genes == "all"], con[con.genes == "all"]
    fig = plt.figure(figsize=(W_MM * MM, H * MM))
    n = {s: int(lev[(lev.stratum == s) & (lev.weight == "AM__pg")].n_genes.iloc[0]) for s in ("reference", "nominal")}
    sub = {"reference": f"{n['reference']:,} genes with a pLoF association",
           "nominal": f"{n['nominal']:,} genes with nominal pLoF evidence"}

    for letter, stratum, x0 in (("a", "reference", 50), ("b", "nominal", 122)):
        t = lev[lev.stratum == stratum].set_index("weight")
        ax = axes_mm(fig, x0, 62, 58, 36, page)
        forest(ax, [(c, t["mean"][c], t.ci_lo[c], t.ci_hi[c]) for c in LEVEL_ROWS], breaks=[3, 6])
        ax.axvline(0, color=C_INK, lw=LW_REF, ls=(0, (3, 2)), zorder=1)
        pad_limits(ax, min(0, t.ci_lo[LEVEL_ROWS].min()), t.ci_hi[LEVEL_ROWS].max())
        ax.set_xlabel(f"Signed burden signal, binary traits\n({sub[stratum]})")
        if letter == "a":
            ax.set_yticks(range(len(LEVEL_ROWS)), [LEVEL_NAMES[c] for c in LEVEL_ROWS])
            panel_label(ax, "a", dx=-128)
        else:
            ax.set_yticks([])
            panel_label(ax, "b", dx=-8)

    for letter, stratum, x0 in (("c", "reference", 50), ("d", "nominal", 122)):
        t = con[(con.stratum == stratum) & (con.b == "AM__pg")].drop_duplicates("a").set_index("a")
        ax = axes_mm(fig, x0, 15, 58, 22, page)
        forest(ax, [(c, t["diff"][c], t.ci_lo[c], t.ci_hi[c]) for c in CD_ROWS], breaks=[2])
        ax.axvline(0, color=C_INK, lw=LW_REF, ls=(0, (3, 2)), zorder=1)
        pad_limits(ax, min(0, t.ci_lo[CD_ROWS].min()), t.ci_hi[CD_ROWS].max())
        ax.set_xlabel(f"Difference in signed burden signal from\nAlphaMissense percentile weights\n({sub[stratum]})")
        if letter == "c":
            bold_scallionml(ax, CD_ROWS)
            panel_label(ax, "c", dx=-128)
        else:
            ax.set_yticks([])
            panel_label(ax, "d", dx=-8)
    save_figure(fig, "supplementary_fig1_binary_traits", FIG_DIR)


FIGURES = {
    "fig5": fig5_weighted_burden,
    "ext_fig5": ext_fig5_controls,
    "ext_fig6": ext_fig6_steep_weights,
    "supp_fig1": supp_fig1_binary_traits,
}


def main(args):
    use_style()
    for name in args.figures:
        print(f"== {name} ==")
        FIGURES[name]()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Figures of the weighted burden section.")
    parser.add_argument("--figures", nargs="+", choices=list(FIGURES), default=list(FIGURES),
                        help="Which to build (default: all)")
    main(parser.parse_args())
