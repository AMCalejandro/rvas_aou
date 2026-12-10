import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scallionML.figures import arrow, axes_mm, box, fit_axis
from utils.io import open_file
from utils.plotting import (
    C_GREY,
    C_GREY_LIGHT,
    C_INK,
    FS_ANNOT,
    FS_LABEL,
    FS_PANEL,
    LW_DATA,
    LW_REF,
    MM,
    panel_label,
    save_figure,
    use_style,
)
from utils.resources import (
    get_scallionml_prediction_path,
    get_weighted_burden_model_selection_path,
    get_weighted_burden_results_path,
)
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
    """Marker of a weight: the score sets the symbol, as in Fig 3."""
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
# Fig 4: design and calibrated weight (a), signal against AlphaMissense percentile weights in the reference genes
# and the nominal genes (b), calibrated scallionML against AlphaMissense on genes that did not shape the model and
# against the AlphaMissense score itself as the weight (c), genes with a pLoF-supported association (d)
# ---------------------------------------------------------------------------
PT = 72 / 25.4                                     # points per millimetre
STEEP_KINDS = [("pg", "Percentile within the gene"), ("gr", "Rank across all variants"), ("gp2", "Rank, power 2"),
               ("gp4", "Rank, power 4"), ("gp8", "Rank, power 8"), ("cv", "ClinVar curve on the rank"),
               ("pp4", "Percentile within the gene, power 4"), ("pc", "Scallion curve on the percentile"),
               ("gc", "Calibrated weight")]
STEEP_N_FLAT = 3                                   # rows above the line: percentile, rank, rank squared
STEEP_OFF = 0.17


def steep_ratios(ax, con, stratum):
    """scallionML against AlphaMissense and the mean rank with the same weight, one row per weight."""
    n = None
    for other, lab, off in (("AM", "AlphaMissense", -STEEP_OFF), ("rank_mean", "Mean rank", STEEP_OFF)):
        for i, (k, _) in enumerate(STEEP_KINDS):
            r = con[(con.stratum == stratum) & (con.a == f"scallionML__{k}") & (con.b == f"{other}__{k}")]
            assert len(r) == 1, (stratum, k, other, len(r))
            r = r.iloc[0]; n = int(r.n_genes); kw = marker_kw(other)
            ax.plot([r.ratio_sq_lo, r.ratio_sq_hi], [i + off, i + off], color=kw["mec"], lw=LW_REF, zorder=2)
            ax.plot(r.ratio_sq, i + off, ls="none", ms=3.2 if kw["marker"] == "o" else 2.8, mew=0.6, zorder=3,
                    label=lab if i == 0 else None, **kw)
    ax.axvline(1, color=C_INK, lw=LW_REF, ls=(0, (3, 2)), zorder=1)
    ax.axhline(STEEP_N_FLAT - 0.5, color=C_GREY_LIGHT, lw=LW_REF, zorder=1)
    ax.set_ylim(len(STEEP_KINDS) - 0.4, -0.6)
    ax.set_yticks(range(len(STEEP_KINDS)), [k[1] for k in STEEP_KINDS])
    ax.tick_params(axis="y", length=0, pad=3); ax.spines["left"].set_visible(False)
    return n


def steep_limits(ax, con, stratum):
    """x limits of steep_ratios from the intervals drawn, 1 included."""
    pairs = {(f"scallionML__{k}", f"{o}__{k}") for o in ("AM", "rank_mean") for k, _ in STEEP_KINDS}
    r = con[(con.stratum == stratum) & pd.Series(list(zip(con.a, con.b)), index=con.index).isin(pairs)]
    fit_axis(ax, min(1, r.ratio_sq_lo.min()), r.ratio_sq_hi.max(), nbins=4)


def fig4_weighted_burden():
    H = 122
    dy = 20                                         # vertical offset of the panels, mm
    page = (W_MM, H)
    st = read_json("burden_stats.json")
    con = read_tsv("signal_contrasts.tsv")
    raw = read_tsv("raw_quantitative_signal_contrasts.tsv")
    with open_file(get_scallionml_prediction_path("calibration_curves")) as f:
        cur = pd.read_csv(f, sep="\t")
    hits = read_tsv("threshold_quantitative_tail_hits.tsv")
    with open_file(get_weighted_burden_model_selection_path("selection")) as f:
        sel = pd.read_csv(f, sep="\t")
    fig = plt.figure(figsize=(W_MM * MM, H * MM))

    # a: design (counts are in the legend) and the calibrated weight, one line per gene group left out
    ax = axes_mm(fig, 0, 106 - dy, 120, 36, page)
    ax.set_xlim(0, 120); ax.set_ylim(0, 36); ax.axis("off")
    ax.text(1, 33.5, "a", fontsize=FS_PANEL, fontweight="bold", va="center", ha="left")
    box(ax, 3, 8, 34, 21, "Score", ["AlphaMissense", "Mean rank, 16 predictors", "scallionML, fitted on",
                                    "other genes"])
    box(ax, 43, 8, 34, 21, "Weight", ["Percentile within the gene", "Calibrated: expected", "LoF-likeness (curve)"],
        fill="#ececec")
    box(ax, 83, 8, 34, 21, "Burden test", ["Missense burden z,", "signed by the pLoF", "burden effect on the trait"])
    arrow(ax, 37, 18.5, 43, 18.5); arrow(ax, 77, 18.5, 83, 18.5)

    ax = axes_mm(fig, 128, 114 - dy, 51, 25, page)
    for c, col, lab in (("AM", C_GREY, "AlphaMissense"), ("scallionML", C_INK, "scallionML")):
        for _, f in cur[cur.score == c].groupby("fold_left_out"):
            ax.plot(100 * f.gpct, f.delta_iso, color=col, lw=0.7, alpha=0.8)
        ax.plot([], [], color=col, lw=LW_DATA, label=lab)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="upper left", handlelength=1.4)
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_ylim(0, 0.5)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("Percentile of the score, all missense variants"); ax.set_ylabel("Calibrated weight")

    # b: difference from AlphaMissense percentile weights, reference genes (left) and nominal genes (right)
    for stratum, x0, sub in (
            ("reference", 40, f"{st['reference_genes']} genes,\npLoF association"),
            ("nominal", 117, f"{st['nominal_genes']:,} genes, nominal\npLoF evidence")):
        ax = axes_mm(fig, x0, 80 - dy, 62, 19, page)
        t = con[(con.stratum == stratum) & (con.genes == "all") & (con.b == "AM__pg")].drop_duplicates("a").set_index("a")
        forest(ax, [(c, t["diff"][c], t.ci_lo[c], t.ci_hi[c]) for c in CD_ROWS], breaks=[2])
        ax.axvline(0, color=C_INK, lw=LW_REF, ls=(0, (3, 2)), zorder=1)
        fit_axis(ax, min(0, t.ci_lo[CD_ROWS].min()), t.ci_hi[CD_ROWS].max(), nbins=5)
        ax.set_xlabel(sub, fontsize=FS_ANNOT)
        if stratum == "reference":
            bold_scallionml(ax, CD_ROWS)
            panel_label(ax, "b", dx=-40 * PT)
        else:
            ax.set_yticks([])
    fig.text(109.5 / W_MM, (67 - dy) / H, "Difference in signed burden signal\nfrom AlphaMissense percentile weights",
             fontsize=FS_LABEL, ha="center", va="top")

    # c: calibrated scallionML against calibrated AlphaMissense on genes that did not shape the model,
    # the held-out half of the choice of model (median and 2.5th-97.5th percentiles over the gene splits) and the
    # nominal genes never used to train the model (95% confidence interval); then against the AlphaMissense score
    # itself as the weight (nominal genes, 95% confidence interval)
    w = sel[sel.winner.astype(bool)].iloc[0]
    assert (w.kind, w.stratum, w.weight) == ("qt", "nominal", "gc"), (w.kind, w.stratum, w.weight)
    nt = con[(con.stratum == "nominal") & (con.genes == "never_trained") & (con.a == "scallionML__gc")
             & (con.b == "AM__gc")].drop_duplicates("a").iloc[0]
    rw = raw[(raw.stratum == "nominal") & (raw.genes == "all") & (raw.a == "scallionML__gc") & (raw.b == "AM__raw")]
    assert len(rw) == 1, len(rw)
    rw = rw.iloc[0]
    rows = [("scallionML__gc", w.heldout_vs_AM_med, w.heldout_vs_AM_lo, w.heldout_vs_AM_hi),
            ("scallionML__gc", nt.ratio_sq, nt.ratio_sq_lo, nt.ratio_sq_hi),
            ("scallionML__gc", rw.ratio_sq, rw.ratio_sq_lo, rw.ratio_sq_hi)]
    ax = axes_mm(fig, 40, 33 - dy, 50, 17, page)
    forest(ax, rows, breaks=[2])
    ax.axvline(1, color=C_INK, lw=LW_REF, ls=(0, (3, 2)), zorder=1)
    fit_axis(ax, min(1, min(r[2] for r in rows)), max(r[3] for r in rows), nbins=4)
    ax.set_yticks([0, 1, 2], ["Calibrated, held out from\nthe choice of model",
                              f"Calibrated, {int(nt.n_genes):,} genes\nnever used to train the model",
                              f"Score as the weight,\n{int(rw.n_genes):,} genes"], fontsize=FS_ANNOT)
    ax.set_xlabel("Squared ratio of signed burden signal,\ncalibrated scallionML to AlphaMissense")
    panel_label(ax, "c", dx=-40 * PT)

    # d: genes outside the reference genes with a pLoF-supported association (missense P < 2.5e-6, pLoF P < 0.05,
    # same direction); AlphaMissense percentile weights are the dashed line, as in b
    h = hits[np.isclose(hits.threshold, SIG)].set_index("weight")
    ax = axes_mm(fig, 127, 33 - dy, 52, 17, page)
    forest(ax, [(c, h.sup05_genes[c], h.sup05_genes_lo[c], h.sup05_genes_hi[c]) for c in CD_ROWS], breaks=[2])
    ax.axvline(h.sup05_genes["AM__pg"], color=C_INK, lw=LW_REF, ls=(0, (3, 2)), zorder=1)
    ax.axvline(h.sup05_genes["genebass_baseline"], color=C_GREY, lw=LW_REF, ls=(0, (1, 2)), zorder=1)
    ax.text(h.sup05_genes["genebass_baseline"] + 2, 2, "Unweighted", fontsize=FS_ANNOT, color=C_GREY, va="center",
            ha="left", rotation=90)
    bold_scallionml(ax, CD_ROWS)
    x = [h.sup05_genes_lo[CD_ROWS].min(), h.sup05_genes_hi[CD_ROWS].max(), h.sup05_genes["AM__pg"],
         h.sup05_genes["genebass_baseline"]]
    fit_axis(ax, min(x), max(x), nbins=5)
    ax.set_xlabel(f"Genes with a pLoF-supported association,\noutside the {st['reference_genes']} genes")
    panel_label(ax, "d", dx=-30 * PT)
    save_figure(fig, "fig4_weighted_burden", FIG_DIR)


# ---------------------------------------------------------------------------
# Extended Data Fig 8: controls (a, levels in the nominal genes) and scallionML against AlphaMissense by stratum
# of the pLoF evidence, down to the negative control (b)
# ---------------------------------------------------------------------------
ED8_STRATA = [("reference", "< 2.5 × 10$^{-6}$\n(reference)"), ("nominal_2.5e-6_1e-4", "2.5 × 10$^{-6}$\nto 10$^{-4}$"),
              ("nominal_1e-4_1e-3", "10$^{-4}$\nto 10$^{-3}$"), ("weak_1e-3_0.05", "10$^{-3}$\nto 0.05"),
              ("negative_control_over_0.5", "> 0.5")]


def ext_fig8_controls():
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
    fit_axis(ax, min(0, t.ci_lo[LEVEL_ROWS].min()), t.ci_hi[LEVEL_ROWS].max(), nbins=5)
    panel_label(ax, "a", dx=-118)

    x = np.arange(len(ED8_STRATA))
    series = [("scallionML__pg", "AM__pg", "Percentile weights", dict(marker="o", mfc="white", mec=C_INK)),
              ("scallionML__gc", "AM__gc", "Calibrated weights", dict(marker="o", mfc=C_INK, mec=C_INK))]
    ax = axes_mm(fig, 114, 14, 65, 42, page)
    y = []
    for j, (a, b, lab, k) in enumerate(series):
        t = con[(con.genes == "all") & (con.a == a) & (con.b == b)].drop_duplicates("stratum").set_index("stratum")
        y += [t.ratio_sq_lo[[s for s, _ in ED8_STRATA]].min(), t.ratio_sq_hi[[s for s, _ in ED8_STRATA]].max()]
        for i, (s, _) in enumerate(ED8_STRATA):
            xx = i + (j - 0.5) * 0.24
            ax.plot([xx, xx], [t.ratio_sq_lo[s], t.ratio_sq_hi[s]], color=k["mec"], lw=LW_REF, zorder=2)
            ax.plot(xx, t.ratio_sq[s], ls="none", ms=3.2, mew=0.6, zorder=3, label=lab if i == 0 else None, **k)
    ax.axhline(1, color=C_INK, lw=LW_REF, ls=(0, (3, 2)), zorder=1)
    ax.set_xticks(x, [s[1] for s in ED8_STRATA]); ax.set_xlim(-0.6, len(ED8_STRATA) - 0.4)
    fit_axis(ax, min([1] + y), max(y), axis="y", frac=0.05, nbins=5)
    ax.set_xlabel(r"$\it{P}$ value of the pLoF burden test of the gene–trait pair")
    ax.set_ylabel("Squared ratio of signed burden signal,\nscallionML to AlphaMissense")
    ax.legend(loc="upper left", handlelength=1.0)
    panel_label(ax, "b", dx=-42)
    save_figure(fig, "extended_data_fig8_burden_controls", FIG_DIR)


# ---------------------------------------------------------------------------
# Extended Data Fig 9: scallionML against AlphaMissense and the mean rank under the nine weights in the reference
# genes (a), and genes with a pLoF-supported association per score and weight (b)
# ---------------------------------------------------------------------------
def ext_fig9_steep_weights():
    H = 86
    page = (W_MM, H)
    con = read_tsv("steep_quantitative_signal_contrasts.tsv")
    hit = read_tsv("steep_quantitative_tail_hits.tsv")
    hit = hit[np.isclose(hit.threshold, SIG)].set_index("weight")
    con = con[con.genes == "all"]
    fig = plt.figure(figsize=(W_MM * MM, H * MM))

    ax = axes_mm(fig, 54, 16, 56, 62, page)
    n = steep_ratios(ax, con, "reference")
    steep_limits(ax, con, "reference")
    ax.set_xlabel(f"Squared ratio of signed burden signal,\nscallionML to the other score\n({n:,} genes with a pLoF "
                  "association)")
    ax.legend(loc="upper right", handlelength=1.0, title="scallionML against", alignment="left")
    panel_label(ax, "a", dx=-52 * PT)

    ax = axes_mm(fig, 130, 16, 49, 62, page)
    for score, off, lab in (("scallionML", -0.22, "scallionML"), ("rank_mean", 0.0, "Mean rank"),
                            ("AM", 0.22, "AlphaMissense")):
        kw = marker_kw(score)
        for i, (k, _) in enumerate(STEEP_KINDS):
            r = hit.loc[f"{score}__{k}"]
            ax.plot([r.sup05_genes_lo, r.sup05_genes_hi], [i + off, i + off], color=kw["mec"], lw=LW_REF, zorder=2)
            ax.plot(r.sup05_genes, i + off, ls="none", ms=3.2 if kw["marker"] == "o" else 2.8, mew=0.6, zorder=3,
                    label=lab if i == 0 else None, **kw)
    u = hit.loc["genebass_baseline"]
    ax.axvline(u.sup05_genes, color=C_GREY, lw=LW_REF, ls=(0, (1, 2)), zorder=1)
    ax.text(u.sup05_genes + 2, 5.5, "Unweighted", fontsize=FS_ANNOT, color=C_GREY, va="center", ha="left", rotation=90)
    ax.axhline(STEEP_N_FLAT - 0.5, color=C_GREY_LIGHT, lw=LW_REF, zorder=1)
    ax.set_ylim(len(STEEP_KINDS) - 0.4, -0.6); ax.set_yticks([])
    rows = [f"{s}__{k}" for s in ("scallionML", "rank_mean", "AM") for k, _ in STEEP_KINDS]
    fit_axis(ax, min(hit.sup05_genes_lo[rows].min(), u.sup05_genes), hit.sup05_genes_hi[rows].max(), nbins=5)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Genes with a pLoF-supported\nassociation")
    ax.legend(loc="lower left", handlelength=1.0, bbox_to_anchor=(0.0, 1.0), ncols=3, columnspacing=1.0)
    panel_label(ax, "b", dx=-8)
    save_figure(fig, "extended_data_fig9_steep_weights", FIG_DIR)


# ---------------------------------------------------------------------------
# Supplementary Fig 3: binary traits, levels with the controls (a, b) and differences from AlphaMissense
# percentile weights (c, d), in the reference genes and the nominal genes
# ---------------------------------------------------------------------------
def supp_fig3_binary_traits():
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
    save_figure(fig, "supplementary_fig3_binary_traits", FIG_DIR)


FIGURES = {
    "fig4": fig4_weighted_burden,
    "ext_fig8": ext_fig8_controls,
    "ext_fig9": ext_fig9_steep_weights,
    "supp_fig3": supp_fig3_binary_traits,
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
    parser = argparse.ArgumentParser(description="Figures of the weighted burden section.")
    parser.add_argument("--figures", nargs="+", choices=list(FIGURES), default=list(FIGURES),
                        help="Which to build (default: all)")
    parser.add_argument("--fig-dir", help="Write the figures to this folder instead of the bucket")
    main(parser.parse_args())
