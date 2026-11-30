import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
from matplotlib.transforms import blended_transform_factory
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

from utils.io import ensure_parent_dir, open_file
from utils.plotting import (
    FS_ANNOT,
    FS_LABEL,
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
    boot_ci,
    panel_label,
    save_figure,
    spread_labels,
    use_style,
    wilson,
)
from utils.resources import (
    CLASS_COLS,
    GOF_LIKE,
    PLOF_LIKE,
    SCORE,
    get_scallion_null_path,
    get_scallion_results_path,
)
from utils.scallion import DELTA, load_annotated, load_eb_prior, load_gene_summary

FIG_DIR = get_scallion_results_path("figures", "").rstrip("/")
FIG1_H, FIG2_H, FIG3_H, FIG4_H = 115 * MM, 132 * MM, 135 * MM, 132 * MM     # all double column (183 mm)
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")

# Fig. 1
CLASS_LAB = ["+1\nLoF-like", "+0.5\nPartial", "0\nNone", "−0.5\nPartial", "−1\nOpposite"]
CLASS_C = [C_LOF, C_LOF, C_GREY, C_OPP, C_OPP]      # hue = direction of effect; position gives the size

# Fig. 2
BINS = [-1.01, -0.25, -0.05, 0.05, 0.25, 0.5, 0.75, 1.01]
BIN_LAB = ["below\n−0.25", "−0.25\n−0.05", "−0.05\n0.05", "0.05\n0.25", "0.25\n0.5", "0.5\n0.75", "above\n0.75"]
# tick labels of the score intervals (BIN_LAB stays the key written to the tables)
BIN_SHOW = ["< −0.25", "−0.25 to\n−0.05", "−0.05 to\n0.05", "0.05 to\n0.25", "0.25 to\n0.5", "0.5 to\n0.75", "> 0.75"]
AM_PATH, AM_BENIGN = 0.564, 0.34                    # AlphaMissense class boundaries

# Fig. 3
MIN_HQ = 50                                         # informative variants a gene needs for the per-gene panels
SHOW = ["ALPL", "SLC22A12", "GCK", "GPT", "LDLR", "MC4R", "CASR", "BRCA2", "PCSK9", "APOB", "HNF1A", "HBB"]
LABEL = ["ALPL", "SLC22A12", "GCK", "MIP", "GPT", "GOT1", "MC4R", "LDLR"]   # the six highest shares, and two examples
C_LOF_TINT = "#eeb38a"                              # lighter vermilion: same direction, smaller score

# Extended Data Fig. 1
# gene -> {variant: offset of the label from its point (dx, dy in points)}; the label is right-aligned
# for dx < 0, centred for dx = 0 and left-aligned for dx > 0
ANNOT = {
    "PCSK9": {"R46L": (8, 10), "R237W": (4, 11), "S462P": (8, 10), "E498K": (6, 9), "N157K": (-6, 9),
              "E40K": (9, 0), "D129G": (-9, -4), "E197K": (9, -7), "D374Y": (9, -10)},
    "CASR": {"T151M": (9, -3), "H766Q": (9, 0), "N855S": (9, -3), "E297K": (5, 9), "R185Q": (-5, 9),
             "R680H": (8, 10)},
    "MC4R": {"H158R": (9, 0), "Y332C": (-9, 3), "G34A": (24, -1), "R165Q": (-5, 9), "C271Y": (5, 9),
             "S180P": (6, 9)},
    "LDLR": {"E101K": (-4, 9), "P685L": (5, 9), "C313Y": (0, 9), "S849L": (-9, -5), "C261Y": (9, -4)},
}
N_TRAITS = {"PCSK9": 8, "CASR": 1, "MC4R": 31, "LDLR": 21}          # traits the gene was scored on
C_STEM, C_UNLAB = "#d0d0d0", "#a6a6a6"             # variants without a ClinVar B/LB/LP/P assertion
AC_KEY = [1, 10, 100, 1000]

# numbers for the text
N_BOOT_GENE = 1000


def table_path(name):
    path = get_scallion_results_path("tables", name)
    ensure_parent_dir(path)
    return path


def write_json(obj, name):
    with open_file(table_path(name), "w") as f:
        json.dump(obj, f, indent=1, default=float)
    print(json.dumps(obj, indent=1, default=float))


# ---------------------------------------------------------------------------
# Fig. 1
# ---------------------------------------------------------------------------
def fig1_score_distribution():
    """Fig. 1: distribution, class composition, what makes a variant informative, shuffled-trait null."""
    use_style()
    df = load_annotated()
    hq = df[df.hq]
    fig = plt.figure(figsize=(WIDTH_2COL, FIG1_H))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], left=0.070, right=0.985, bottom=0.085, top=0.955,
                          wspace=0.24, hspace=0.42)
    stats = {}

    # a. distribution. Grey = all variants; a hue only on the two tails the text is about.
    ax = fig.add_subplot(gs[0, 0])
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
    ax.annotate("Prior mean", xy=(pm, 9e4), xytext=(pm, 3.2e5), ha="center", va="center", fontsize=FS_ANNOT,
                arrowprops=dict(arrowstyle="-", lw=LW_REF, color=C_INK, shrinkA=4, shrinkB=0))
    ax.text((PLOF_LIKE + 1) / 2, 3.5e3, f"LoF-like\nscore > {PLOF_LIKE:g}\nn = {len(lof):,}",
            ha="center", va="bottom", fontsize=FS_ANNOT, linespacing=1.15)
    ax.text((GOF_LIKE - 1) / 2, 3.5e2, f"Opposite direction\nscore < {GOF_LIKE:g}\nn = {len(opp):,}".replace("-", "−"),
            ha="center", va="bottom", fontsize=FS_ANNOT, linespacing=1.15)
    ax.legend(loc="upper left", handleheight=0.8)
    ax.set_xlabel("Scallion score (posterior mean of δ)")
    ax.set_ylabel("Missense variants")
    panel_label(ax, "a")

    # b. class composition (posterior mass summed over informative variants).
    # Points, not bars: on a logarithmic axis a bar's length has no meaning.
    ax = fig.add_subplot(gs[0, 1])
    mass = hq[CLASS_COLS].mean().to_numpy() * 100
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
    ax.set_xlabel("Effect class δ (missense effect relative to pLoF effect)")
    ax.set_ylabel("Posterior mass (%)")
    panel_label(ax, "b")
    stats["class_mass_hq_pct"] = dict(zip(CLASS_COLS, mass.round(2)))

    # c. what makes a variant informative
    ax = fig.add_subplot(gs[1, 0])
    ac_bins = [0, 1.5, 2.5, 5.5, 10.5, 1e9]
    ac_lab = ["1", "2", "3–5", "6–10", ">10"]
    tr_bins, tr_lab = [0, 1, 3, 10, 1e9], ["1 trait", "2–3 traits", "4–10 traits", ">10 traits"]
    df["ac_bin"] = pd.cut(df.mean_AC, ac_bins, labels=ac_lab)
    df["tr_bin"] = pd.cut(df.traits_used, tr_bins, labels=tr_lab)
    tab = df.groupby(["tr_bin", "ac_bin"], observed=True).hq.agg(["mean", "size"])
    ends = []
    for c, t in zip(C_SEQ4, tr_lab):
        y = tab.loc[t, "mean"].to_numpy() * 100
        ax.plot(range(5), y, "-o", color=c, ms=3, mec="white", mew=0.4, clip_on=False)
        ends.append(y[-1])
    for t, y in zip(tr_lab, spread_labels(ends, min_gap=6.5)):
        ax.text(4.15, y, t, fontsize=FS_ANNOT, va="center", ha="left")
    ax.set_xticks(range(5), ac_lab)
    ax.set_xlim(-0.25, 5.0)
    ax.spines["bottom"].set_bounds(-0.25, 4.25)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Allele count in UK Biobank", x=2.25 / 5.25)       # centred on the data, not the labels
    ax.set_ylabel("Informative variants (%)")
    panel_label(ax, "c")
    tab.reset_index().to_csv(table_path("fig1c_informative_by_ac_traits.tsv"), sep="\t", index=False)

    # d. observed vs shuffled-trait null, all multi-trait genes (tables of scallion/shuffled_null.py:
    #    derangements of the reference pLoF effects across the traits of a gene, production likelihood)
    ax = fig.add_subplot(gs[1, 1])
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
    n_null_genes, n_null_variants = int(by.n_genes.iloc[0]), int(by.n_variants.iloc[0])
    ax.text(0.62, 3.0, "Observed", fontsize=FS_ANNOT, ha="left", va="bottom")
    ax.text(0.44, 0.95, "pLoF effects shuffled\nacross traits", fontsize=FS_ANNOT, ha="right", va="top",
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
    panel_label(ax, "d")
    stats["null_genes"], stats["null_variants"] = n_null_genes, n_null_variants

    save_figure(fig, "fig1_score_distribution", FIG_DIR)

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
# Fig. 2
# ---------------------------------------------------------------------------
def within_gene_auc(d, col):
    """Mean of per-gene AUROCs, weighted by the number of P/LP x B/LB pairs."""
    num = den = 0.0
    for _, g in d.groupby("gene_symbol"):
        n1, n0 = g.y.sum(), (1 - g.y).sum()
        if n1 >= 1 and n0 >= 1:
            num += roc_auc_score(g.y, g[col]) * n1 * n0
            den += n1 * n0
    return num / den


def auc_ci(d, col, fn=None):
    d = d.dropna(subset=[col])
    y, s = d.y.to_numpy(), d[col].to_numpy()
    est = roc_auc_score(y, s)
    lo, hi = boot_ci(lambda i: roc_auc_score(y[i], s[i]), len(d), n_boot=500)
    return est, lo, hi, len(d), int(y.sum())


def fig2_clinvar_validation():
    """Fig. 2: Scallion against ClinVar and AlphaMissense. ClinVar is never an input to the score."""
    df = load_annotated()
    lab = df[df.y.notna()].copy()
    lab["y"] = lab.y.astype(int)
    hq = lab[lab.hq]
    print(f"labelled {len(lab):,} (P/LP {lab.y.sum():,}) in {lab.gene_symbol.nunique()} genes; "
          f"informative {len(hq):,} (P/LP {hq.y.sum():,}) in {hq.gene_symbol.nunique()} genes")

    use_style()
    fig = plt.figure(figsize=(WIDTH_2COL, FIG2_H))
    gs = fig.add_gridspec(2, 2, left=0.075, right=0.985, bottom=0.105, top=0.955, wspace=0.26, hspace=0.50,
                          width_ratios=[1, 1.1])
    # hue = direction of effect only: the opposite-direction interval is blue, the two LoF-like
    # intervals (score > 0.5) are vermilion, every other interval is grey
    bin_c = [C_OPP, C_GREY, C_GREY, C_GREY, C_GREY, C_LOF, C_LOF]

    def share_bars(ax, frac, lo, hi, n, ymax):
        x = np.arange(len(frac))
        ax.bar(x, frac * 100, color=bin_c, width=0.72)
        ax.errorbar(x, frac * 100, yerr=[(frac - lo) * 100, (hi - frac) * 100], fmt="none", ecolor=C_INK,
                    elinewidth=LW_REF, capsize=1.5, capthick=LW_REF)
        for i, (k, h) in enumerate(zip(n, hi)):
            ax.text(i, h * 100 + ymax * 0.02, f"{int(k):,}", ha="center", va="bottom", fontsize=FS_ANNOT)
        ax.set_xticks(x, BIN_SHOW)
        ax.tick_params(axis="x", length=0, pad=3)
        ax.set_xlim(-0.6, len(frac) - 0.4)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("Scallion score")

    # a. score by ClinVar class (grey ramp: the classes are ordered, not directions of effect)
    ax = fig.add_subplot(gs[0, 0])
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
    panel_label(ax, "a")

    # b. P/LP share by score interval
    ax = fig.add_subplot(gs[0, 1])
    hq = hq.assign(bin=pd.cut(hq[SCORE], BINS, labels=BIN_LAB))
    t = hq.groupby("bin", observed=False).y.agg(["sum", "size"])
    t["frac"] = t["sum"] / t["size"]
    ci = np.array([wilson(k, n) for k, n in zip(t["sum"], t["size"])])
    share_bars(ax, t.frac.to_numpy(), ci[:, 0], ci[:, 1], t["size"], 100)
    base = hq.y.mean() * 100
    ax.axhline(base, color=C_INK, lw=LW_REF, ls=(0, (1, 2)), zorder=0)
    ax.text(-0.5, 98, f"Dotted line, all classified variants ({base:.0f}%)", fontsize=FS_ANNOT, ha="left", va="top")
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Pathogenic or likely pathogenic (%)")
    panel_label(ax, "b")
    t.assign(ci_lo=ci[:, 0], ci_hi=ci[:, 1]).to_csv(table_path("fig2b_clinvar_by_score_bin.tsv"), sep="\t")

    # c. AUROC, Scallion and reference predictors. Points with intervals: the axis does not start at zero.
    ax = fig.add_subplot(gs[1, 0])
    rows = []
    for name, d in [("all scored", lab), ("informative", hq), ("strict (spread ≥ 2)", lab[lab.hq_strict])]:
        est, lo, hi, n, npos = auc_ci(d, SCORE)
        rows.append(dict(score="scallion", subset=name, auroc=est, lo=lo, hi=hi, n=n, n_path=npos,
                         within_gene=within_gene_auc(d, SCORE)))
    for col, nm in [("AM", "AlphaMissense"), ("popEVE", "popEVE"), ("esm1b", "ESM-1b"), ("cadd", "CADD")]:
        d = hq.dropna(subset=[col])
        est, lo, hi, n, npos = auc_ci(d, col)
        rows.append(dict(score=nm, subset="informative", auroc=est, lo=lo, hi=hi, n=n, n_path=npos,
                         within_gene=within_gene_auc(d, col)))
    res = pd.DataFrame(rows)
    res.to_csv(table_path("fig2c_auroc.tsv"), sep="\t", index=False)
    print(res.round(3).to_string())
    sub = {"all scored": "all classified", "informative": "informative",
           "strict (spread ≥ 2)": "Δ log-likelihood ≥ 2"}
    names = [f"Scallion, {sub[s]}" if sc == "scallion" else sc for sc, s in zip(res.score, res.subset)]
    names = [f"{nm}\nn = {n:,}" for nm, n in zip(names, res.n)]
    yy = np.array([7.4, 6.4, 5.4, 3.6, 2.6, 1.6, 0.6])        # gap between Scallion and the predictors
    cc = [C_INK] * 3 + [C_GREY] * (len(res) - 3)
    for y, c, r in zip(yy, cc, res.itertuples()):
        ax.errorbar(r.auroc, y + 0.14, xerr=[[r.auroc - r.lo], [r.hi - r.auroc]], fmt="o", color=c, ms=3.2,
                    elinewidth=LW_DATA, capsize=0)
        ax.plot(r.within_gene, y - 0.2, "D", color="white", mec=c, mew=0.7, ms=3)
    ax.plot([], [], "o", color=C_INK, ms=3.2, label="All genes pooled")
    ax.plot([], [], "D", color="white", mec=C_INK, mew=0.7, ms=3, label="Within gene")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=1.2, borderaxespad=0.1)
    ax.set_yticks(yy, names)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_ylim(0, 8)
    ax.set_xlim(0.75, 1.0)
    ax.set_xticks([0.75, 0.8, 0.85, 0.9, 0.95, 1.0])
    ax.set_xlabel("AUROC")
    pos = ax.get_position()                           # room for the row labels
    ax.set_position([pos.x0 + 0.105, pos.y0, pos.width - 0.105, pos.height])
    panel_label(ax, "c", dx=-82)

    # d. AlphaMissense by Scallion interval, every informative variant (no ClinVar)
    ax = fig.add_subplot(gs[1, 1])
    allhq = df[df.hq & df.AM.notna()].copy()
    allhq["bin"] = pd.cut(allhq[SCORE], BINS, labels=BIN_LAB)
    a = allhq.groupby("bin", observed=False).AM.agg(
        n="size", median="median", frac_path=lambda s: (s > AM_PATH).mean())
    ci = np.array([wilson(f * n, n) for f, n in zip(a.frac_path, a.n)])
    share_bars(ax, a.frac_path.to_numpy(), ci[:, 0], ci[:, 1], a.n, 60)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("AlphaMissense likely pathogenic (%)")
    panel_label(ax, "d")
    a.to_csv(table_path("fig2d_alphamissense_by_score_bin.tsv"), sep="\t")

    save_figure(fig, "fig2_clinvar_validation", FIG_DIR)

    # ---- numbers for the text -------------------------------------------------
    out = {}
    out["spearman_scallion_AM_hq"] = spearmanr(allhq[SCORE], allhq.AM).statistic
    # complementarity: scallion inside AlphaMissense strata
    for nm, d in [("AM_likely_benign", hq[hq.AM < AM_BENIGN]), ("AM_ambiguous", hq[(hq.AM >= AM_BENIGN) & (hq.AM <= AM_PATH)]),
                  ("AM_likely_pathogenic", hq[hq.AM > AM_PATH])]:
        if d.y.nunique() == 2:
            est, lo, hi, n, npos = auc_ci(d, SCORE)
            out[f"auroc_scallion_within_{nm}"] = dict(auroc=est, lo=lo, hi=hi, n=n, n_path=npos)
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
        est, lo, hi, n, npos = auc_ci(d, SCORE)
        out[f"auroc_scallion_{nm}"] = dict(auroc=est, lo=lo, hi=hi, n=n, n_path=npos)
    hi_ = hq[hq[SCORE] > .5]
    out["labelled_gt_0.5"] = dict(n=len(hi_), n_path=int(hi_.y.sum()))
    # P/LP with an opposite-direction score: gain-of-function candidates
    opp = hq[(hq.y == 1) & (hq[SCORE] < GOF_LIKE)]
    out["PLP_opposite"] = dict(n=len(opp), by_gene=opp.gene_symbol.value_counts().to_dict())
    opp[["gene_symbol", "protein_variant", "markerID", SCORE, "mean_AC", "traits_used", "AM", "CLNSIG_mapped"]] \
        .sort_values(SCORE).to_csv(table_path("clinvar_pathogenic_opposite_direction.tsv"), sep="\t", index=False)
    write_json(out, "fig2_stats.json")


# ---------------------------------------------------------------------------
# Fig. 3
# ---------------------------------------------------------------------------
def fig3_per_gene():
    """Fig. 3: share of LoF-like and opposite-direction missense variants gene by gene.
    Genes need MIN_HQ informative variants to enter the per-gene panels."""
    df = load_annotated()
    g = load_gene_summary()
    x = g[g.n_hq >= MIN_HQ].sort_values("frac_lof_like_hq", ascending=False).reset_index(drop=True)
    use_style()
    fig = plt.figure(figsize=(WIDTH_2COL, FIG3_H))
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

    save_figure(fig, "fig3_per_gene", FIG_DIR)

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
# Extended Data Fig. 1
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


def allele_count_key(fig):
    """One row under the panels: ClinVar class (fill) and allele count (marker area)."""
    dot = lambda **kw: Line2D([], [], ls="none", marker="o", **kw)
    ms = np.sqrt(ac_size(30)) * 1.0
    h = [dot(ms=ms, mfc=C_INK, mec="white", mew=0.3), dot(ms=ms, mfc="white", mec=C_INK, mew=0.5),
         dot(ms=ms, mfc=C_UNLAB, mec="none")]
    lab = ["ClinVar pathogenic or likely pathogenic", "ClinVar benign or likely benign", "No ClinVar assertion"]
    fig.legend(h, lab, loc="lower left", bbox_to_anchor=(0.065, 0.005), ncol=3, columnspacing=1.6, handletextpad=0.3)
    h = [dot(ms=np.sqrt(ac_size(a)), mfc=C_UNLAB, mec="none") for a in AC_KEY]
    fig.legend(h, [f"{a:,}" for a in AC_KEY], loc="lower right", bbox_to_anchor=(0.965, 0.005), ncol=len(AC_KEY),
               columnspacing=1.0, handletextpad=0.2, title="Allele count", title_fontsize=FS_ANNOT,
               alignment="left")


def ext_fig1_example_genes():
    """Extended Data Fig. 1: the score along the protein for four genes, with known variants labelled."""
    use_style()
    df = load_annotated()
    df = df[df.hq & df.prot_pos.notna()]
    fig = plt.figure(figsize=(WIDTH_2COL, FIG4_H))
    gs = fig.add_gridspec(2, 2, left=0.065, right=0.965, bottom=0.125, top=0.955, wspace=0.17, hspace=0.36)
    rows = []
    for k, (gene, letter) in enumerate(zip(ANNOT, "abcd")):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        d = df[df.gene_symbol == gene]
        lollipop(ax, d, gene, zone_labels=True)
        if k % 2 == 0:
            ax.set_ylabel("Scallion score")
        panel_label(ax, letter, dx=-28 if k % 2 == 0 else -22)
        lab = d[d.protein_variant.isin(ANNOT[gene])]
        rows.append(lab[["gene_symbol", "protein_variant", "markerID", SCORE, "scallion_prob_lof_like_eb", "p_anti",
                         "p_partial_anti", "mean_AC", "traits_used", "lr_spread", "AM", "CLNSIG_mapped"]])
        cv = d[d.y.notna()]
        print(f"{gene}: {len(d)} informative variants; ClinVar P/LP n={int(cv.y.sum())} median score "
              f"{cv[cv.y == 1][SCORE].median():.2f}; B/LB n={int((cv.y == 0).sum())} median {cv[cv.y == 0][SCORE].median():.2f}; "
              f">0.5: {(d[SCORE] > .5).sum()}, <-0.25: {(d[SCORE] < GOF_LIKE).sum()}")
    allele_count_key(fig)
    save_figure(fig, "extended_data_fig1_example_genes", FIG_DIR)
    t = pd.concat(rows).sort_values(["gene_symbol", SCORE])
    t.to_csv(table_path("extended_data_fig1_labelled_variants.tsv"), sep="\t", index=False)
    print(t.round(3).to_string())


# ---------------------------------------------------------------------------
# numbers for the text
# ---------------------------------------------------------------------------
def _auc(y, s):
    """AUROC from ranks (ties count one half)."""
    n1 = y.sum()
    n0 = len(y) - n1
    return (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def within_gene_numbers(d, col, seed=0):
    """Within-gene AUROC (pair-weighted mean of per-gene AUROCs, as in fig2_clinvar_validation), the genes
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
    """Numbers quoted in the Fig. 2 and Fig. 3 Results that the figure functions do not write."""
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
    # within-gene AUROC of Fig. 2c: genes behind it and the difference from the pooled value (genes resampled)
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
    "fig1": fig1_score_distribution,
    "fig2": fig2_clinvar_validation,
    "fig3": fig3_per_gene,
    "ext_fig1": ext_fig1_example_genes,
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
