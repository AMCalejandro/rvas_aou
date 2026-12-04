import argparse
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from scipy.stats import beta

from scallionML.figures import arrow, axes_mm, box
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
from utils.resources import (
    get_axaou_report_path,
    get_axaou_results_path,
    get_curated_path,
)

FPR = 1e-4                                          # matched rate of null associations
PLOF_SUPPORT_P = 0.05                               # pLoF test in the direction of the missense test below this
N_FLEXRV_SETS = 192                                 # largest number of weight sets of FlexRV (saige-slim FlexRV.R)
SCOPES = ['META', 'EUR', 'AFR', 'AMR', 'EAS', 'SAS', 'MID']
FIG_DIR = get_axaou_results_path("figures", "").rstrip("/")


# ---------------------------------------------------------------------------
# input / output
# ---------------------------------------------------------------------------
def report_path(phenotype_set, name):
    return get_axaou_report_path(phenotype_set, name)


def table_path(phenotype_set, name):
    return get_axaou_results_path("tables", f"{phenotype_set}/{name}")


def read_tsv(path, **kw):
    with open_file(path) as f:
        return pd.read_csv(f, sep="\t", **kw)


def read_parquet(path, **kw):
    with open_file(path, "rb") as f:
        return pd.read_parquet(f, **kw)


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------
def qq_xy(p, n_points=400):
    """Thinned QQ coordinates (expected, observed -log10 p)."""
    p = np.sort(np.asarray(p, float)[~np.isnan(p)])
    n = len(p)
    idx = np.unique(np.round(np.logspace(0, np.log10(n), n_points)).astype(int)) - 1
    return -np.log10((idx + 0.5) / n), -np.log10(np.clip(p[idx], 1e-300, 1)), n


def nl(p):
    return -np.log10(np.clip(p, 1e-300, None))


def p_label(t):
    """Tick label of a P value threshold: 0.05, 10^-3, 2.5 x 10^-6."""
    e = int(np.floor(np.log10(t) + 1e-9))
    m = t / 10 ** e
    if np.isclose(m, 1):
        return f'10$^{{{e}}}$'
    return f'{t:g}' if t >= 0.01 else f'{m:g} ×\n10$^{{{e}}}$'


def n_null_phenotypes():
    """Number of simulated null phenotypes (external/axaou/null_phenotypes.txt)."""
    with open(get_curated_path("axaou_null_phenotypes")) as f:
        return sum(1 for line in f if line.strip())


def trait_categories():
    """Category of each phenotype (surveys merged) and the number of phenotypes per category."""
    P = read_tsv(get_curated_path("axaou_phenotypes")).set_index('phenotype')
    cat = P.category.replace({'pfhh_survey': 'survey', 'mhwb_survey': 'survey'})
    return P, cat, cat.value_counts()


def sml_summary():
    return read_tsv(table_path("s300", "scallionml_compare/summary.tsv")).set_index(['root', 'arm'])


@lru_cache(maxsize=None)
def sml_fpr_hits(arm, scope='META'):
    """Candidates of one arm with the matched-FPR hit flag (threshold per trait type from the report)."""
    d = report_path("s300", f"scallionml/{arm}/{scope}_calibrated")
    c = read_parquet(f'{d}/candidates_weighted.parquet')
    f = read_tsv(f'{d}/c_matched_fpr.tsv')
    f = f[(f.method == 'weighted') & np.isclose(f.fpr, FPR)].set_index('trait_type').threshold
    c['hit'] = c.p_comb_cct < c.kind.map(f).astype(float)
    c['sup'] = c.hit & (c.p_plof_dir < PLOF_SUPPORT_P)
    return c


def sml_pairs():
    """META candidates of the two arms merged on gene x phenotype."""
    keep = ['pheno', 'gene_id', 'symbol', 'kind', 'p_comb_cct', 'p_mis_cct', 'p_plof_cct', 'p_plof_dir', 'hit', 'sup']
    m = sml_fpr_hits('AM_PCT')[keep].merge(sml_fpr_hits('SML_PCT')[keep], on=['pheno', 'gene_id'], how='outer',
                                           suffixes=('_a', '_s'))
    for c in ('hit_a', 'hit_s', 'sup_a', 'sup_s'):
        m[c] = m[c].astype('boolean').fillna(False).astype(bool)
    return m


# ---------------------------------------------------------------------------
# figures: AlphaMissense against scallionML percentile under FlexRV (S300). Colours of Fig 4 (AlphaMissense grey,
# scallionML black, production open grey)
# ---------------------------------------------------------------------------
W_MM = 183
P_ARMS = [('AM_PCT', 'AlphaMissense', C_GREY), ('SML_PCT', 'scallionML', C_INK)]
SCOPE_NAMES = {'META': 'Meta-analysis', 'EUR': 'EUR', 'AFR': 'AFR', 'AMR': 'AMR', 'EAS': 'EAS', 'SAS': 'SAS',
               'MID': 'MID'}
P_CATS = [('lab_measurement', 'Lab measurements'), ('physical_measurement', 'Physical measurements'),
          ('mcc2_phecodex', 'PhecodeX diseases'), ('r_drug', 'Drug classes'), ('survey', 'Survey items')]
REL_LIM = (-30, 60)                                 # % difference, scallionML against AlphaMissense


def production_fpr_hits(scope='META'):
    """Production burden (all MAF tiers) with the matched-FPR hit flag at its own thresholds, from the report of the
    AlphaMissense arm (the production tables of the two arms are the same)."""
    d = report_path("s300", f"scallionml/AM_PCT/{scope}_calibrated")
    c = read_parquet(f'{d}/candidates_production.parquet', columns=['pheno', 'gene_id', 'kind', 'p_comb_cct', 'p_plof_dir'])
    f = read_tsv(f'{d}/c_matched_fpr.tsv')
    f = f[(f.method == 'production') & np.isclose(f.fpr, FPR)].set_index('trait_type').threshold
    c['hit'] = c.p_comb_cct < c.kind.map(f).astype(float)
    c['sup'] = c.hit & (c.p_plof_dir < PLOF_SUPPORT_P)
    return c


def null_p(arm, method, column):
    d = report_path("s300", f"scallionml/{arm}/META_calibrated")
    return read_parquet(f'{d}/gene_table_null_{method}.parquet', columns=[column])[column].dropna().to_numpy()


def bar_counts(ax, x, y, wd, fc, ec, lab=None, pad=25):
    """Bars with their counts above."""
    ax.bar(x, y, wd, color=fc, edgecolor=ec, lw=LW_AXIS if ec != fc else 0, label=lab)
    for xi, yi in zip(x, y):
        ax.text(xi, yi + pad, f'{yi:,}', ha='center', va='bottom', fontsize=FS_ANNOT)


def rel_rows(ax, rows, header, show_labels, split=True):
    """One row per group: % difference of scallionML from AlphaMissense (line from zero, black when scallionML is
    ahead, grey when AlphaMissense is), with the two counts written to the right of the axes.
    rows: list of (label, AlphaMissense count, scallionML count)."""
    for i, (_, a, s) in enumerate(rows):
        if a > 0:
            r = 100 * (s / a - 1)
            col = C_INK if s > a else C_GREY
            ax.plot([0, r], [i, i], color=col, lw=LW_DATA, solid_capstyle='butt', zorder=2)
            ax.plot(r, i, 'o', ms=3.2, mfc=col, mec=col, mew=0.6, zorder=3, clip_on=False)
        else:
            ax.text(0.03, i, 'none', transform=ax.get_yaxis_transform(), fontsize=FS_ANNOT, color=C_GREY,
                    va='center', ha='left')
        if a > 0 or s > 0:
            ax.text(1.04, i, f'{a:,} → {s:,}', transform=ax.get_yaxis_transform(), fontsize=FS_ANNOT, va='center',
                    ha='left')
    ax.axvline(0, color=C_INK, lw=LW_REF, zorder=1)
    if split:                                       # the meta-analysis above the groups
        ax.axhline(0.5, color=C_GREY_LIGHT, lw=LW_REF, zorder=1)
    ax.set_xlim(*REL_LIM)
    ax.set_xticks([-25, 0, 25, 50], ['−25', '0', '+25', '+50'])
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.tick_params(axis='y', length=0, pad=3)
    ax.spines['left'].set_visible(False)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows] if show_labels else [])
    ax.text(0.5, 1.03, header, transform=ax.transAxes, fontsize=FS_ANNOT, ha='center', va='bottom')


def fig5_all_of_us():
    """Fig 5: design (a), null calibration in the meta-analysis (b), meta-analysis at the matched null rate (c), per
    ancestry group (d) and per trait type (e)."""
    H = 146
    page = (W_MM, H)
    S = sml_summary()
    fig = plt.figure(figsize=(W_MM * MM, H * MM))

    # a: design
    ax = axes_mm(fig, 0, 113, W_MM, 31, page)
    ax.set_xlim(0, W_MM); ax.set_ylim(0, 31); ax.axis('off')
    ax.text(1, 30, 'a', fontsize=FS_PANEL, fontweight='bold', va='center', ha='left')
    ax.text(5, 27, 'Score of a missense variant', fontsize=FS_LABEL, fontweight='bold', va='center', ha='left')
    for y0, lab, col in ((15.5, 'AlphaMissense percentile', C_GREY), (6, 'scallionML percentile', C_INK)):
        ax.add_patch(Rectangle((5, y0), 33, 8, fc='white', ec=C_INK, lw=LW_AXIS))
        ax.add_patch(Rectangle((7, y0 + 2.9), 2.2, 2.2, fc=col, ec=col, lw=0))
        ax.text(10.5, y0 + 5.5, lab, fontsize=FS_ANNOT, va='center', ha='left')
        ax.text(10.5, y0 + 2.4, 'within the gene', fontsize=FS_ANNOT, va='center', ha='left')
    ax.text(5, 2.6, 'pLoF variants: score 1. The runs differ only here', fontsize=FS_ANNOT, va='center', ha='left')
    steps = [('FlexRV', [f'Up to {N_FLEXRV_SETS} weight sets:', 'transforms of the score', '× frequency weights'], 45),
             ('Meta-analysis', ['of each weight set across', 'six genetic similarity', 'groups'], 80),
             ('Cauchy combination', ['of the burden P values', 'of the weight sets, per', 'gene and phenotype'], 115),
             ('Null calibration', [f'on {n_null_phenotypes()} null phenotypes;', 'associations at a matched', 'rate of null associations'], 150)]
    for head, lines, x0 in steps:
        box(ax, x0, 6, 31, 18, head, lines, fill='#ececec' if head == 'FlexRV' else 'white')
    arrow(ax, 38, 15, 45, 15)
    for x0 in (76, 111, 146):
        arrow(ax, x0, 15, x0 + 4, 15)

    # b: null QQ in the meta-analysis, calibrated P of both arms and production as reported
    ax = axes_mm(fig, 13, 69, 42, 35, page)
    oe = {}
    series = [(null_p(arm, 'weighted', 'p_comb_cct'), lab, col, '-') for arm, lab, col in P_ARMS]
    series.append((null_p('AM_PCT', 'production', 'p_comb_cct'), 'All by All burden', C_GREY, (0, (1.2, 1.2))))
    n = len(series[0][0])
    k = np.unique(np.round(np.logspace(0, np.log10(n), 200)).astype(int))
    xb = -np.log10((k - 0.5) / n)
    ax.fill_between(xb, -np.log10(beta.ppf(0.975, k, n - k + 1)), -np.log10(beta.ppf(0.025, k, n - k + 1)),
                    color=C_GREY_LIGHT, lw=0, zorder=0)
    ax.plot([0, 6], [0, 6], color=C_INK, lw=LW_REF, zorder=1)
    for p, lab, col, ls in series:
        x, y, _ = qq_xy(p)
        oe[lab] = (p < FPR).sum() / (len(p) * FPR)
        ax.plot(x, y, color=col, ls=ls, lw=LW_DATA, label=f'{lab}, {oe[lab]:.2f}', zorder=3 if col == C_INK else 2)
    ax.set_xlim(0, 6); ax.set_ylim(0, 8); ax.set_xticks(range(7))           # the All by All burden leaves the top
    ax.set_xlabel('Expected −log$_{10}$ $\\it{P}$'); ax.set_ylabel('Observed −log$_{10}$ $\\it{P}$')
    ax.legend(loc='upper left', handlelength=1.6, title=f'Observed / expected\nat $\\it{{P}}$ < {p_label(FPR)}',
              alignment='left', title_fontsize=FS_ANNOT)
    panel_label(ax, 'b', dx=-34)
    print('null QQ: n per arm', {lab: len(p) for p, lab, _, _ in series}, 'o/e 1e-4', {k_: round(v, 2) for k_, v in oe.items()})

    # c: the meta-analysis at the matched rate of null associations and at the same threshold in both runs
    ax = axes_mm(fig, 79, 69, 100, 35, page)
    prod = production_fpr_hits('META')
    pv = [int(prod.hit.sum()), int(prod.loc[prod.sup, 'gene_id'].nunique())]
    wd = 0.27
    for i, (arm, lab, col) in enumerate(P_ARMS):
        r = S.loc[('META', arm)]
        c = sml_fpr_hits(arm)
        same = (c.p_comb_cct < FPR) & ~c.kind.str.startswith('null')       # calibrated P below 1e-4 in both runs
        y = [int(r.fpr_hits), int(same.sum()), int(r.plof_sup_genes),
             int(c.loc[same & (c.p_plof_dir < PLOF_SUPPORT_P), 'gene_id'].nunique())]
        bar_counts(ax, np.arange(4) + (i - 1) * wd, y, wd * 0.92, col, col, lab)
        print(lab, 'matched associations, same-threshold associations, matched genes, same-threshold genes', y)
    bar_counts(ax, np.array([0, 2]) + wd, pv, wd * 0.92, 'white', C_GREY, 'All by All burden')
    ax.set_xticks(range(4), [])
    ax.tick_params(axis='x', length=0)
    for x0, lines in ((0, ('Associations,', 'matched null rate')), (1, ('Associations,', 'same threshold')),
                      (2, ('pLoF-supported', 'genes, matched', 'null rate')),
                      (3, ('pLoF-supported', 'genes, same', 'threshold'))):
        for k_, t in enumerate(lines):
            dy = -2.5 - 7.5 * k_
            ax.annotate(t, (x0, 0), xytext=(0, dy), textcoords='offset points', ha='center', va='top',
                        fontsize=FS_LABEL, annotation_clip=False)
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylim(0, 2400); ax.set_yticks([0, 500, 1000, 1500, 2000])
    ax.set_ylabel('Count, meta-analysis')
    ax.legend(loc='upper right', handlelength=1.0)
    panel_label(ax, 'c', dx=-32)
    print('META All by All burden at matched rate: associations, pLoF-supported genes', pv)

    # d: per group, hits and pLoF-supported genes; e: per group, hits by trait type
    cols = [('fpr_hits', 'Associations,\nmatched null rate', 'd'),
            ('plof_sup_genes', 'pLoF-supported\ngenes', None),
            ('fpr_hits_quant', 'Associations,\nquantitative traits', 'e'),
            ('fpr_hits_binar', 'Associations,\nbinary traits', None)]
    for j, (c, header, letter) in enumerate(cols):
        ax = axes_mm(fig, 22 + j * 41, 12, 22, 38, page)
        rows = [(SCOPE_NAMES[s], int(S.loc[(s, 'AM_PCT'), c]), int(S.loc[(s, 'SML_PCT'), c])) for s in SCOPES]
        rel_rows(ax, rows, header, show_labels=j == 0)
        if letter:
            panel_label(ax, letter, dx=-62 if j == 0 else -12, dy=14)
        print(c, rows)
    fig.text(22 / W_MM, 3 / H, 'Difference, scallionML from AlphaMissense (%); counts: AlphaMissense → scallionML',
             fontsize=FS_LABEL, ha='left', va='bottom')
    save_figure(fig, "fig5_all_of_us", FIG_DIR)


def overlap_rows(ax, rows, show_labels):
    """100% stacked bars: AlphaMissense only, both, scallionML only, counts written in the segments.
    rows: list of (label, AlphaMissense only, both, scallionML only)."""
    for i, (_, ao, bo, so) in enumerate(rows):
        tot = ao + bo + so
        if tot == 0:
            ax.text(0.01, i, 'none', fontsize=FS_ANNOT, color=C_GREY, va='center', ha='left')
            continue
        left = 0
        for v, fc, tc in ((ao, C_GREY, C_INK), (bo, C_GREY_LIGHT, C_INK), (so, C_INK, 'white')):
            ax.barh(i, v / tot, left=left, height=0.7, color=fc, lw=0)
            ax.text(left + v / tot / 2, i, f'{v:,}', fontsize=FS_ANNOT, color=tc, ha='center', va='center')
            left += v / tot
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1], ['0', '50', '100'])
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.tick_params(axis='y', length=0, pad=3)
    ax.spines['left'].set_visible(False)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows] if show_labels else [])


def ext_fig10_all_of_us_pairs():
    """Extended Data Fig 10: overlap of the matched-rate hits (a) and of the pLoF-supported genes (b) per group,
    missense P of the meta-analysis hits under the two scores (c), known pLoF pairs found by the missense test (d),
    and the meta-analysis by trait category (e)."""
    H = 160
    page = (W_MM, H)
    O = read_tsv(table_path("s300", "scallionml_compare/overlap_fpr1e-4.tsv")).set_index('root')
    fig = plt.figure(figsize=(W_MM * MM, H * MM))

    # a, b: overlap per group
    for j, (letter, cols, xlab) in enumerate(
            (('a', ('AM_only', 'both', 'SML_only'), 'Associations at the matched null rate (%)'),
             ('b', ('plof_genes_AM_only', 'plof_genes_both', 'plof_genes_SML_only'), 'pLoF-supported genes (%)'))):
        ax = axes_mm(fig, 22 + j * 82, 118, 62, 30, page)
        rows = [(SCOPE_NAMES[s], *(int(O.loc[s, c]) for c in cols)) for s in SCOPES]
        overlap_rows(ax, rows, show_labels=j == 0)
        ax.set_xlabel(xlab)
        panel_label(ax, letter, dx=-62 if j == 0 else -12)
        print(letter, rows)
    fig.legend(handles=[Patch(color=C_GREY, label='AlphaMissense only'), Patch(color=C_GREY_LIGHT, label='Both'),
                        Patch(color=C_INK, label='scallionML only')],
               loc='lower center', bbox_to_anchor=(0.5, 153 / H), ncols=3, handlelength=1.0, columnspacing=1.5)

    # c: missense P of the union of the meta-analysis hits; pairs absent from one arm's table (combined P >= 1e-3)
    # sit in the n/a strip, P below 1e-20 at the edge
    CAP, NA = 20, -1.6
    m = sml_pairs()
    u = m[m.hit_a | m.hit_s].copy()
    ax = axes_mm(fig, 16, 62, 38, 38, page)
    grp = [('Both', u.hit_a & u.hit_s, C_GREY_LIGHT, 'o', 1), ('AlphaMissense only', u.hit_a & ~u.hit_s, C_GREY, 'o', 2),
           ('scallionML only', ~u.hit_a & u.hit_s, C_INK, 'o', 3)]
    rng = np.random.default_rng(1)

    def coord(p):
        x = np.minimum(nl(p), CAP)
        return np.where(np.isnan(p), NA + rng.uniform(-0.35, 0.35, len(p)), x)

    for nm, sel, col, mk, z in grp:
        d = u[sel]
        ax.scatter(coord(d.p_mis_cct_a.to_numpy()), coord(d.p_mis_cct_s.to_numpy()), s=3, color=col, marker=mk, lw=0,
                   alpha=0.9, zorder=z, label=f'{nm} ({int(sel.sum()):,})', clip_on=False)
    ax.plot([0, CAP], [0, CAP], color=C_INK, lw=LW_REF, zorder=4)
    for f in (ax.axvline, ax.axhline):
        f(-0.6, color=C_GREY_LIGHT, lw=LW_REF, zorder=0)
    ticks = [NA, 0, 5, 10, 15, 20]
    tl = ['n/a', '0', '5', '10', '15', '≥ 20']
    ax.set_xticks(ticks, tl); ax.set_yticks(ticks, tl)
    ax.set_xlim(NA - 0.6, CAP + 0.5); ax.set_ylim(NA - 0.6, CAP + 0.5)
    ax.set_xlabel('Missense −log$_{10}$ $\\it{P}$, AlphaMissense'); ax.set_ylabel('Missense −log$_{10}$ $\\it{P}$, scallionML')
    ax.legend(loc='upper left', handletextpad=0.1, markerscale=1.8, borderaxespad=0.0)
    v = u.dropna(subset=['p_mis_cct_a', 'p_mis_cct_s'])
    share = (v.p_mis_cct_s < v.p_mis_cct_a).mean()
    ax.text(1.0, 0.11, f'scallionML smaller $\\it{{P}}$:\n{share:.0%} of {len(v):,} pairs', transform=ax.transAxes,
            fontsize=FS_ANNOT, ha='right', va='bottom')
    panel_label(ax, 'c', dx=-30)
    print('union', len(u), 'both P', len(v), 'SML smaller', round(share, 4), 'absent AM', int(u.p_mis_cct_a.isna().sum()),
          'absent SML', int(u.p_mis_cct_s.isna().sum()), 'capped', int((nl(v.p_mis_cct_a) > CAP).sum()),
          int((nl(v.p_mis_cct_s) > CAP).sum()))

    # d: share of known pLoF pairs (production pLoF P < 2.5e-6) with a missense P below the threshold, same direction
    ax = axes_mm(fig, 78, 62, 50, 38, page)
    n_ref, thr = None, None
    for arm, meth, lab, kw in (('SML_PCT', 'weighted', 'scallionML', dict(marker='o', mfc=C_INK, mec=C_INK, color=C_INK)),
                               ('AM_PCT', 'weighted', 'AlphaMissense', dict(marker='o', mfc=C_GREY, mec=C_GREY, color=C_GREY)),
                               ('AM_PCT', 'production', 'All by All burden',
                                dict(marker='s', mfc='white', mec=C_GREY, color=C_GREY, ls=(0, (1.2, 1.2))))):
        k = read_tsv(report_path("s300", f"scallionml/{arm}/META_calibrated/k_lof_agreement.tsv"))
        k = k[(k.scope == 'all_reference') & (k.method == meth)].sort_values('threshold', ascending=False)
        n_ref, thr = int(k.n_ref.iloc[0]), k.threshold.to_numpy()
        ax.plot(np.arange(len(k)), 100 * k.share_same, ms=3, mew=0.6, lw=LW_DATA, label=lab, **kw)
        print('known pLoF pairs', lab, dict(zip(k.threshold, k.same)))
    ax.set_xticks(np.arange(len(thr)), [p_label(t) for t in thr])
    ax.set_xlim(-0.4, len(thr) - 0.6)
    ax.set_ylim(0, 70); ax.set_yticks([0, 20, 40, 60])
    ax.set_xlabel('Missense $\\it{P}$ threshold')
    ax.set_ylabel(f'Known pLoF pairs below\nthe threshold (%, of {n_ref})')
    ax.legend(loc='upper right', handlelength=1.8)
    panel_label(ax, 'd', dx=-30)

    # e: meta-analysis by trait category
    _, cat, n_ph = trait_categories()
    cv, sv = {}, {}
    for arm, *_ in P_ARMS:
        c = sml_fpr_hits(arm)
        c = c[~c.kind.str.startswith('null')].assign(cat=lambda d: d.pheno.map(cat))
        cv[arm] = [int((c.hit & (c.cat == k_)).sum()) for k_, _ in P_CATS]
        sv[arm] = [int(c.loc[c.sup & (c.cat == k_), 'gene_id'].nunique()) for k_, _ in P_CATS]
    names = [f'{lab} ({n_ph[k_]})' for k_, lab in P_CATS]
    for j, (vals, header) in enumerate(((cv, 'Associations,\nmatched null rate'),
                                        (sv, 'pLoF-supported\ngenes'))):
        ax = axes_mm(fig, 36 + j * 50, 10, 22, 26, page)
        rel_rows(ax, [(nm, a, s) for nm, a, s in zip(names, vals['AM_PCT'], vals['SML_PCT'])], header,
                 show_labels=j == 0, split=False)
        if j == 0:
            panel_label(ax, 'e', dx=-98, dy=14)
    fig.text(36 / W_MM, 1.5 / H, 'Difference, scallionML from AlphaMissense (%); counts: AlphaMissense → scallionML',
             fontsize=FS_LABEL, ha='left', va='bottom')
    print('category hits', cv, 'pLoF genes', sv)
    save_figure(fig, "extended_data_fig10_all_of_us_pairs", FIG_DIR)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
FIGURES = {
    "fig5": fig5_all_of_us,
    "ext_fig10": ext_fig10_all_of_us_pairs,
}


def main(args):
    use_style()
    for name in args.figures:
        print(f"== {name} ==")
        FIGURES[name]()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Figures of the All of Us section.")
    parser.add_argument("--figures", nargs="+", choices=list(FIGURES), default=list(FIGURES),
                        help="Which to build (default: all)")
    main(parser.parse_args())
