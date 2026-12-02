import argparse
import json

import fsspec
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy import special
from scipy.stats import chi2, norm

from scallionML.predict import gene_aliases
from utils.io import open_file
from utils.resources import (
    get_scallionml_prediction_path,
    get_weighted_burden_results_path,
    get_weighted_burden_run_path,
)
from utils.scallionml import load_training_table

SIG, N_BOOT = 2.5e-6, 2000
SEED_MAIN = 20261119              # quantitative tables of the main weights
SEED_EVAL = 20261124              # binary tables of the main weights, threshold masks, steep weights
E_MIN = 5.0                       # binary: expected case alleles for a pair (or a mask) to be tested
CHI2_MED = chi2.ppf(0.5, 1)
QT_KEY = ["phenocode", "coding", "pheno_sex", "modifier"]
BIN_KEY = ["trait_type", "phenocode", "pheno_sex", "coding", "modifier"]
KIND_NAME = {"qt": "quantitative", "bin": "binary"}
STRATA = {  # name: (lo, hi, reference pairs?, only genes without a reference pair?)
    "reference": (0, SIG, True, False),
    "nominal": (SIG, 1e-3, False, True),
    "nominal_2.5e-6_1e-4": (SIG, 1e-4, False, True),
    "nominal_1e-4_1e-3": (1e-4, 1e-3, False, True),
    "weak_1e-3_0.05": (1e-3, 0.05, False, True),
    "negative_control_over_0.5": (np.nextafter(0.5, 1), np.inf, False, True),
}

# ---- weights
SCORES = {"scallionML": "scallionML", "AM": "AlphaMissense", "rank_mean": "Mean rank"}
MASKS = {f"{s}{x:02d}": f"top {x}% {d}" for s, d in (("pt", "within the gene"), ("gt", "exome-wide")) for x in (5, 10, 15)}
STEEP = {"gr": "exome-wide rank", "gp2": "exome-wide rank, power 2", "gp4": "exome-wide rank, power 4",
         "gp8": "exome-wide rank, power 8", "cv": "ClinVar curve on the exome-wide rank",
         "pc": "Scallion curve on the within-gene percentile", "pp4": "within-gene percentile, power 4"}
FAMILIES = {"threshold": MASKS, "steep": STEEP}
PG_SHUF = [f"perm__pg__s{i}" for i in range(1, 6)]
SML_GC_SHUF = [f"scallionML__gc__perm{i}" for i in range(1, 4)]
AM_GC_SHUF = [f"AM__gc__perm{i}" for i in range(1, 4)]
NAMES = {
    "AM__pg": "AlphaMissense, percentile", "scallionML__pg": "scallionML, percentile",
    "rank_mean__pg": "Mean rank, percentile", "AM__gc": "AlphaMissense, calibrated",
    "scallionML__gc": "scallionML, calibrated", "rank_mean__gc": "Mean rank, calibrated",
    "genebass_baseline": "Unweighted", "shuf_pg": "Shuffled percentile",
    "shuf_sml_gc": "Shuffled calibrated (scallionML)", "shuf_AM_gc": "Shuffled calibrated (AlphaMissense)",
    "AM_noimp__pg": "AlphaMissense, percentile, not imputed", "AM_noimp__gc": "AlphaMissense, calibrated, not imputed",
    "scallionML_s0__pg": "scallionML, one fit, percentile", "scallionML_s0__gc": "scallionML, one fit, calibrated",
    "production__pg": "scallionML, production model (in sample for training genes), percentile",
    "production__gc": "scallionML, production model (in sample for training genes), calibrated",
    "syn": "Synonymous burden (control)",
    **{f"{c}__{k}": f"{n}, {d}" for c, n in SCORES.items() for k, d in {**MASKS, **STEEP}.items()},
}

# quantitative traits, main weights
QT_COMMON = (["AM__pg", "scallionML__pg", "rank_mean__pg", "AM__gc", "scallionML__gc", "genebass_baseline"]
             + PG_SHUF + SML_GC_SHUF + AM_GC_SHUF)      # a test is used when every one of these has a z
QT_SINGLE = ["AM__pg", "scallionML__pg", "rank_mean__pg", "AM__gc", "scallionML__gc", "rank_mean__gc",
             "genebass_baseline", "AM_noimp__pg", "AM_noimp__gc"]
QT_VERSIONS = ["scallionML_s0__pg", "scallionML_s0__gc", "production__pg", "production__gc"]
QT_SHUF = {"shuf_pg": PG_SHUF, "shuf_sml_gc": SML_GC_SHUF, "shuf_AM_gc": AM_GC_SHUF}
QT_CONTRASTS = [(c, "AM__pg") for c in ["scallionML__pg", "rank_mean__pg", "AM__gc", "scallionML__gc",
                                        "rank_mean__gc", "genebass_baseline", "shuf_pg", "AM_noimp__pg"]] + [
    ("AM__gc", "AM_noimp__gc"), ("scallionML__pg", "AM_noimp__pg"), ("scallionML__gc", "AM_noimp__gc"),
    ("rank_mean__gc", "AM__gc"), ("rank_mean__pg", "genebass_baseline"),
    ("scallionML__pg", "rank_mean__pg"), ("scallionML__gc", "AM__gc"), ("scallionML__gc", "rank_mean__gc"),
    ("scallionML__gc", "scallionML__pg"), ("AM__gc", "AM__pg"), ("rank_mean__gc", "rank_mean__pg"),
    ("scallionML__pg", "genebass_baseline"), ("AM__pg", "genebass_baseline"),
    ("scallionML__pg", "shuf_pg"), ("scallionML__gc", "shuf_sml_gc"), ("AM__gc", "shuf_AM_gc"),
    ("genebass_baseline", "shuf_pg")]
QT_VERSION_CONTRASTS = [
    ("scallionML__pg", "scallionML_s0__pg"), ("scallionML__gc", "scallionML_s0__gc"),
    ("production__pg", "scallionML__pg"), ("production__gc", "scallionML__gc"),
    ("scallionML_s0__pg", "AM__pg"), ("scallionML_s0__gc", "AM__gc"), ("scallionML_s0__gc", "AM__pg"),
    ("scallionML_s0__pg", "rank_mean__pg"), ("scallionML_s0__gc", "rank_mean__gc"),
    ("scallionML_s0__pg", "AM_noimp__pg"), ("scallionML_s0__gc", "AM_noimp__gc"),
    ("production__pg", "AM__pg"), ("production__gc", "AM__gc"), ("production__gc", "AM__pg")]
QT_HIT_PAIRS = [("scallionML__pg", "AM__pg"), ("scallionML__gc", "AM__pg"), ("scallionML__gc", "AM__gc"),
                ("scallionML__gc", "rank_mean__gc"), ("AM__gc", "AM__pg"), ("AM__pg", "genebass_baseline"),
                ("AM__pg", "AM_noimp__pg"), ("AM__gc", "AM_noimp__gc"), ("rank_mean__gc", "AM__gc")]
THRESH = (1e-4, SIG)

BIN_WEIGHTS = ["scallionML__pg", "scallionML__gc", "scallionML_s0__pg", "scallionML_s0__gc", "rank_mean__pg",
               "rank_mean__gc", "AM__pg", "AM__gc", "AM_noimp__pg", "AM_noimp__gc", "production__pg", "production__gc",
               "perm__pg__s1", "perm__pg__s2", "scallionML__gc__perm1", "AM__gc__perm1", "genebass_baseline"]
BIN_SINGLE = ["AM__pg", "scallionML__pg", "rank_mean__pg", "AM__gc", "scallionML__gc", "rank_mean__gc",
              "genebass_baseline", "AM_noimp__pg", "AM_noimp__gc", "scallionML_s0__pg", "scallionML_s0__gc",
              "production__pg", "production__gc"]
BIN_CONTRASTS = [(c, "AM__pg") for c in ["scallionML__pg", "rank_mean__pg", "AM__gc", "scallionML__gc",
                                         "rank_mean__gc", "genebass_baseline", "shuf_pg"]] + [
    ("scallionML__pg", "rank_mean__pg"), ("scallionML__gc", "AM__gc"), ("scallionML__gc", "rank_mean__gc"),
    ("scallionML__gc", "scallionML__pg"), ("AM__gc", "AM__pg"), ("rank_mean__gc", "rank_mean__pg"),
    ("scallionML__pg", "genebass_baseline"), ("AM__pg", "genebass_baseline"), ("rank_mean__pg", "genebass_baseline"),
    ("scallionML__pg", "shuf_pg"), ("scallionML__gc", "shuf_sml_gc"), ("AM__gc", "shuf_AM_gc"),
    ("genebass_baseline", "shuf_pg"),
    ("AM__pg", "AM_noimp__pg"), ("AM__gc", "AM_noimp__gc"), ("scallionML__pg", "AM_noimp__pg"),
    ("scallionML__gc", "AM_noimp__gc"), ("scallionML__pg", "scallionML_s0__pg"), ("scallionML__gc", "scallionML_s0__gc"),
    ("scallionML_s0__pg", "AM__pg"), ("scallionML_s0__gc", "AM__gc"), ("production__pg", "scallionML__pg"),
    ("production__gc", "scallionML__gc"), ("production__pg", "AM__pg"), ("production__gc", "AM__gc")]
BIN_HIT_COLS = ["AM__pg", "scallionML__pg", "rank_mean__pg", "AM__gc", "scallionML__gc", "rank_mean__gc",
                "genebass_baseline", "AM_noimp__pg", "AM_noimp__gc", "scallionML_s0__gc", "production__gc"]
BIN_HIT_PAIRS = [("scallionML__pg", "AM__pg"), ("scallionML__gc", "AM__pg"), ("scallionML__gc", "AM__gc"),
                 ("scallionML__gc", "rank_mean__gc"), ("AM__gc", "AM__pg"), ("AM__pg", "genebass_baseline"),
                 ("AM__pg", "AM_noimp__pg"), ("rank_mean__gc", "AM__gc")]

# threshold masks and steep weights: reference weights, held on the same tests
FAMILY_REF = ["scallionML__pg", "scallionML__gc", "AM__pg", "AM__gc", "rank_mean__pg", "rank_mean__gc",
              "genebass_baseline", "AM_noimp__pg"]
JOINT_ORDER = ["pg", "gr", "gp2", "gp4", "gp8", "cv", "pp4", "pc", "gc"]   # nine weights, flat to steep
JOINT_POWERS = {"gr": 0.0, "gp2": 1.0, "gp4": 2.0, "gp8": 3.0}            # log2 of the power of the rank
JOINT_COMPARATORS = ["rank_mean", "AM"]
pd.set_option("display.width", 260)
pd.set_option("display.max_rows", 900)


def write_table(df, name):
    with open_file(get_weighted_burden_results_path("tables", name), "w") as f:
        df.to_csv(f, sep="\t", index=False)
    print(f"-> {name}: {len(df)} rows", flush=True)


def write_json(obj, name):
    with open_file(get_weighted_burden_results_path("tables", name), "w") as f:
        json.dump(obj, f, indent=1)
    print(f"-> {name}", flush=True)


# ---------------------------------------------------------------------------
# loaders: the burden tables, keyed by integer codes of genes and traits
# ---------------------------------------------------------------------------
def dataset(path):
    fs, p = fsspec.core.url_to_fs(path)
    return ds.dataset(p, filesystem=fs, format="parquet")


def batches(path, columns, flt=None):
    for b in dataset(path).scanner(columns=columns, filter=flt, batch_size=500_000).to_batches():
        if b.num_rows:
            yield b.to_pandas()


def key_of(d, cols):
    """Trait key, built column-wise (missing -> empty string)."""
    out = None
    for c in cols:
        x = d[c].astype(object).where(d[c].notna(), "").astype(str)
        x = x.where(~x.isin(["None", "nan", "<NA>"]), "")
        out = x if out is None else out + "|" + x
    return out.to_numpy()


class Coder:
    """String -> integer code, in order of first appearance."""
    def __init__(self):
        self.d = {}

    def encode(self, arr, add=True):
        if add:
            for u in pd.unique(arr):
                if u not in self.d:
                    self.d[u] = len(self.d)
        return pd.Series(arr, dtype=object).map(self.d).fillna(-1).to_numpy(dtype=np.int64)

    def names(self):
        return np.array(list(self.d), dtype=object)


def z_from(p, beta):
    p, beta = np.asarray(p, float), np.asarray(beta, float)
    z = np.sqrt(chi2.isf(np.clip(p, 1e-320, 1), 1))
    z[p == 0] = 37.5                    # P == 0 in the Genebass export; only the sign is used
    return np.sign(beta) * z


def gamma3_p(T, M1, M2, M3, pi, ac_sum):
    """Two-sided P of T = sum w a under a ~ Binomial(AC, pi): gamma distribution matched on three moments; the
    lower tail is floored at the probability of no case allele."""
    k1, k2, k3 = pi * M1, pi * (1 - pi) * M2, pi * (1 - pi) * (1 - 2 * pi) * M3
    shape = 4 * k2 ** 3 / k3 ** 2
    scale = k3 / (2 * k2)
    x = (T - (k1 - shape * scale)) / scale
    upper = special.gammaincc(shape, np.maximum(x, 0))
    lower = np.maximum(special.gammainc(shape, np.maximum(x, 0)), (1 - pi) ** ac_sum)
    return np.minimum(1.0, 2 * np.minimum(upper, lower))


def load_qt(cols, test=False):
    """z of the given weights for every quantitative test; custom phenotypes dropped."""
    path = get_weighted_burden_run_path("qt_burden", test)
    gc_, pc_, parts, n_custom, n_rows = Coder(), Coder(), [], 0, 0
    for d in batches(path, ["gene"] + QT_KEY + [f"z_{c}" for c in cols]):
        n_rows += len(d)
        custom = ((d.modifier.astype(str) == "custom") | d.phenocode.astype(str).str.endswith("custom")).to_numpy()
        n_custom += int(custom.sum())
        d = d[~custom & d.gene.notna().to_numpy()]
        parts.append((gc_.encode(d.gene.to_numpy()), pc_.encode(key_of(d, QT_KEY)),
                      d[[f"z_{c}" for c in cols]].to_numpy(dtype=np.float32)))
    g, p, Z = (np.concatenate([x[i] for x in parts]) for i in range(3))
    print(f"qt_burden.parquet: {n_rows:,} rows, {len(cols)} weights read; custom phenotypes dropped: {n_custom:,} "
          f"rows -> {len(g):,} tests, {len(gc_.d)} genes, {len(pc_.d)} traits", flush=True)
    return g, p, Z, gc_, pc_


def load_bin(cols, masks=(), test=False):
    """z of the given weights for every binary test with at least E_MIN expected case alleles: P from the count
    sums (gamma3_p), signed by T - pi M1. A mask is tested only with E_MIN expected case alleles of its own."""
    path = get_weighted_burden_run_path("bin_sums", test)
    with open_file(get_weighted_burden_run_path("bin_phenos", test)) as f:
        ph = pd.read_csv(f, sep="\t", dtype={c: str for c in BIN_KEY})
    ph["pheno"] = key_of(ph, BIN_KEY)
    assert ph.pheno.is_unique
    print(f"  traits {len(ph)}; cases: median {ph.n_cases.median():.0f}, >= 2,000 in {(ph.n_cases >= 2000).sum()}; "
          f"rounding error of the recovered case counts: mean {ph.a_err_mean.mean():.4f}, max {ph.a_err_max.max():.3f}")
    gc_, pc_ = Coder(), Coder()
    pc_.encode(ph.pheno.to_numpy())
    pi_by = (ph.n_cases / (ph.n_cases + ph.n_controls)).to_numpy(float)
    parts, n_rows = [], 0
    read = ["gene"] + BIN_KEY + [f"{k}_{c}" for c in cols for k in ("T", "M1", "M2", "M3")]
    if "M1_genebass_baseline" not in read:
        read.append("M1_genebass_baseline")
    for d in batches(path, read):
        n_rows += len(d)
        d = d[d.gene.notna().to_numpy()]
        p = pc_.encode(key_of(d, BIN_KEY), add=False)
        assert (p >= 0).all(), "trait missing from the phenotype table"
        pi, acs = pi_by[p], d.M1_genebass_baseline.to_numpy(float)
        keep = pi * acs >= E_MIN - 1e-3                 # the full export is already filtered; the test export is not
        d, p, pi, acs = d[keep], p[keep], pi[keep], acs[keep]
        Z = np.full((len(d), len(cols)), np.nan, dtype=np.float32)
        for j, c in enumerate(cols):
            T, M1, M2, M3 = (d[f"{k}_{c}"].to_numpy(float) for k in ("T", "M1", "M2", "M3"))
            ok = np.isfinite(T) & (M2 > 0) & (M3 > 0)
            n_all = acs
            if c in masks:
                ok &= pi * M1 >= E_MIN - 1e-3
                n_all = M1
            pv = gamma3_p(T[ok], M1[ok], M2[ok], M3[ok], pi[ok], n_all[ok])
            Z[ok, j] = np.sign(T[ok] - pi[ok] * M1[ok]) * norm.isf(np.clip(pv, 1e-300, 1) / 2)
        parts.append((gc_.encode(d.gene.to_numpy()), p, Z))
    g, p, Z = (np.concatenate([x[i] for x in parts]) for i in range(3))
    print(f"bin_sums.parquet: {n_rows:,} rows, {len(cols)} weights read; pairs with at least {E_MIN:.0f} expected case "
          f"alleles: {len(g):,}, {len(gc_.d)} genes, {len(np.unique(p))} traits", flush=True)
    return g, p, Z, gc_, pc_


def join_gene(kind, g, p, gc_, pc_, test=False):
    """Genebass pLoF and synonymous burden results per test (gene symbol x trait), through a dense table; a symbol x
    trait with more than one row is dropped."""
    path = get_weighted_burden_run_path(f"{kind}_genebass_gene", test)
    key = QT_KEY if kind == "qt" else BIN_KEY
    shape = (len(gc_.d), len(pc_.d))
    out = {}
    for ann, pre in (("pLoF", "plof"), ("synonymous", "syn")):
        P, B = np.full(shape, np.nan), np.full(shape, np.nan)
        cnt = np.zeros(shape, dtype=np.int16)
        n = 0
        for d in batches(path, ["gene_symbol"] + key + ["Pvalue_Burden", "BETA_Burden"], ds.field("annotation") == ann):
            d = d[d.gene_symbol.notna().to_numpy()]
            gi = gc_.encode(d.gene_symbol.to_numpy(), add=False)
            pj = pc_.encode(key_of(d, key), add=False)
            ok = (gi >= 0) & (pj >= 0)
            n += int(ok.sum())
            P[gi[ok], pj[ok]] = d.Pvalue_Burden.to_numpy(float)[ok]
            B[gi[ok], pj[ok]] = d.BETA_Burden.to_numpy(float)[ok]
            np.add.at(cnt, (gi[ok], pj[ok]), 1)
        dup = cnt > 1
        P[dup], B[dup] = np.nan, np.nan
        out[f"{pre}_p"], out[f"{pre}_beta"] = P[g, p], B[g, p]
        out[f"{pre}_z"] = z_from(out[f"{pre}_p"], out[f"{pre}_beta"])
        print(f"  {ann}: {n:,} rows for tested genes and traits ({int(cnt[dup].sum()):,} ambiguous symbol x trait rows "
              f"dropped); tests with a result {np.isfinite(out[f'{pre}_p']).sum():,} of {len(g):,}", flush=True)
        del P, B, cnt
    return out


def training_genes():
    """The Scallion genes scallionML was trained on, with the earlier symbols three of them carry in Genebass."""
    train = set(load_training_table(columns=["gene_symbol"]).gene_symbol)
    return train | {old for old, new in gene_aliases().items() if new in train}


def boot_w(n, rng):
    return rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT).astype(float) / n


def per_gene(code, ng, val, mask):
    """Per-gene mean of val over the rows in mask; NaN for a gene without a row."""
    n = np.bincount(code[mask], minlength=ng)
    s = np.bincount(code[mask], weights=val[mask], minlength=ng)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def contrast_row(xa, xb, wt):
    ba, bb = wt @ xa, wt @ xb
    d, r2 = ba - bb, (ba / bb) ** 2
    return {"mean_a": xa.mean(), "mean_b": xb.mean(), "diff": xa.mean() - xb.mean(),
            "ci_lo": np.percentile(d, 2.5), "ci_hi": np.percentile(d, 97.5),
            "ratio_sq": (xa.mean() / xb.mean()) ** 2, "ratio_sq_lo": np.percentile(r2, 2.5),
            "ratio_sq_hi": np.percentile(r2, 97.5)}


# ---------------------------------------------------------------------------
# quantitative traits, main weights (Fig 5, Extended Data Fig 5, model versions)
# ---------------------------------------------------------------------------
def qt_main_signal(code, ng, is_train, Zc, gb, refgene, ref, common):
    """Signed burden signal per stratum, gene set and weight; contrasts between weights."""
    sign = np.sign(gb["plof_beta"])
    p = gb["plof_p"]
    base = common & np.isfinite(p) & (sign != 0)
    cols = QT_SINGLE + QT_VERSIONS + [c for v in QT_SHUF.values() for c in v]

    def lam_of(z):
        return np.median(z[np.isfinite(z) & ~refgene] ** 2) / CHI2_MED
    lam = {c: lam_of(Zc[c]) for c in cols}
    lam["syn"] = lam_of(gb["syn_z"])
    v = {c: Zc[c] / np.sqrt(lam[c]) * sign for c in cols}
    v["syn"] = gb["syn_z"] / np.sqrt(lam["syn"]) * sign
    rng = np.random.default_rng(SEED_MAIN)
    levels, cons = [], []
    for sname, (lo, hi, is_ref, nonref) in STRATA.items():
        m = base & (ref if is_ref else (p >= lo) & (p < hi))
        if nonref:
            m &= ~refgene
        per = {c: per_gene(code, ng, v[c], m & np.isfinite(v[c])) for c in QT_SINGLE + QT_VERSIONS + ["syn"]}
        for k, cs in QT_SHUF.items():
            per[k] = np.mean([per_gene(code, ng, v[c], m) for c in cs], axis=0)
        n_pairs = np.bincount(code[m], minlength=ng)
        for split, gm in (("all", np.ones(ng, bool)), ("never_trained", ~is_train), ("training", is_train)):
            for c, x in per.items():
                g = gm & np.isfinite(x)
                if g.sum() < 5:
                    continue
                b = boot_w(int(g.sum()), rng) @ x[g]
                levels.append({"stratum": sname, "genes": split, "weight": c, "name": NAMES[c], "n_genes": int(g.sum()),
                               "n_pairs": int(n_pairs[g].sum()), "mean": x[g].mean(),
                               "ci_lo": np.percentile(b, 2.5), "ci_hi": np.percentile(b, 97.5),
                               "share_genes_positive": (x[g] > 0).mean()})
            for a, b_ in QT_CONTRASTS + QT_VERSION_CONTRASTS:
                g = gm & np.isfinite(per[a]) & np.isfinite(per[b_])
                if g.sum() < 5:
                    continue
                xa, xb = per[a][g], per[b_][g]
                cons.append({"stratum": sname, "genes": split, "a": a, "b": b_, "n_genes": int(g.sum()),
                             **contrast_row(xa, xb, boot_w(int(g.sum()), rng)),
                             "a_higher_genes": int((xa > xb).sum()), "b_higher_genes": int((xa < xb).sum())})
    return pd.DataFrame(levels), pd.DataFrame(cons), lam, base


def qt_main_tail_hits(gene, Zc, gb, refgene):
    """Associations outside the reference genes at fixed P (two-sided, from z, not divided by lambda) and the
    share whose direction agrees with the pLoF burden effect, among those with a pLoF result."""
    rng = np.random.default_rng(SEED_MAIN + 1)
    outside = ~refgene
    pbeta = gb["plof_beta"]
    has = np.isfinite(gb["plof_z"]) & (np.sign(pbeta) != 0)
    rows = []

    def sums(c, m):
        mm = m & has
        return pd.DataFrame({"gene": gene[mm], "n": 1.0,
                             "agree": (np.sign(Zc[c][mm]) == np.sign(pbeta[mm])).astype(float)}).groupby("gene").sum()

    def share(g):
        w = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=N_BOOT).astype(float)
        b = (w @ g.agree.to_numpy()) / np.maximum(w @ g.n.to_numpy(), 1)
        return g.agree.sum() / g.n.sum(), *np.percentile(b, [2.5, 97.5])

    def diff(ga, gb_):
        j = ga.join(gb_, how="outer", lsuffix="_a", rsuffix="_b").fillna(0)
        w = rng.multinomial(len(j), np.full(len(j), 1 / len(j)), size=N_BOOT).astype(float)
        b = (w @ j.agree_a.to_numpy()) / np.maximum(w @ j.n_a.to_numpy(), 1) \
            - (w @ j.agree_b.to_numpy()) / np.maximum(w @ j.n_b.to_numpy(), 1)
        return j.agree_a.sum() / j.n_a.sum() - j.agree_b.sum() / j.n_b.sum(), *np.percentile(b, [2.5, 97.5])

    for t in THRESH:
        hit, gs = {}, {}
        for c in QT_SINGLE + PG_SHUF:
            pv = 2 * norm.sf(np.abs(Zc[c]))
            hit[c] = outside & np.isfinite(pv) & (pv < t)
        sets = {c: (c, hit[c]) for c in QT_SINGLE}
        sets["scallionML__gc: not an AM__pg hit"] = ("scallionML__gc", hit["scallionML__gc"] & ~hit["AM__pg"])
        sets["scallionML__gc: also an AM__pg hit"] = ("scallionML__gc", hit["scallionML__gc"] & hit["AM__pg"])
        sets["AM__pg: not a scallionML__gc hit"] = ("AM__pg", hit["AM__pg"] & ~hit["scallionML__gc"])
        for label, (c, m) in sets.items():
            g = gs[label] = sums(c, m)
            est, lo, hi = share(g)
            rows.append({"threshold": t, "hits_of": label, "name": NAMES.get(label, label), "hits": int(m.sum()),
                         "hit_genes": int(pd.Series(gene[m]).nunique()), "expected_null": outside.sum() * t,
                         "hits_with_plof": int(g.n.sum()), "agree": est, "agree_lo": lo, "agree_hi": hi})
        g = pd.concat([sums(c, hit[c]) for c in PG_SHUF]).groupby(level=0).sum()
        est, lo, hi = share(g)
        rows.append({"threshold": t, "hits_of": "shuf_pg", "name": NAMES["shuf_pg"] + " (mean of 5)",
                     "hits": np.mean([hit[c].sum() for c in PG_SHUF]), "expected_null": outside.sum() * t,
                     "hits_with_plof": g.n.sum() / len(PG_SHUF), "agree": est, "agree_lo": lo, "agree_hi": hi})
        for a, b in QT_HIT_PAIRS + [("scallionML__gc: not an AM__pg hit", "AM__pg")]:
            est, lo, hi = diff(gs[a], gs[b])
            rows.append({"threshold": t, "hits_of": f"DIFFERENCE in agreement: {a} minus {b}", "agree": est,
                         "agree_lo": lo, "agree_hi": hi})
        # difference in the number of associations and of genes with one, resampling the genes outside the reference
        code, _ = pd.factorize(gene[outside])
        ng = code.max() + 1
        w = rng.multinomial(ng, np.full(ng, 1 / ng), size=N_BOOT).astype(float)
        for a, b in QT_HIT_PAIRS:
            da = np.bincount(code, weights=hit[a][outside].astype(float), minlength=ng)
            db = np.bincount(code, weights=hit[b][outside].astype(float), minlength=ng)
            for what, d in (("hits", da - db), ("hit_genes", (da > 0).astype(float) - (db > 0))):
                bt = w @ d
                rows.append({"threshold": t, "hits_of": f"DIFFERENCE in {what}: {a} minus {b}", what: d.sum(),
                             "diff_lo": np.percentile(bt, 2.5), "diff_hi": np.percentile(bt, 97.5)})
    return pd.DataFrame(rows)


def qt_version_hits(gene, Zc, refgene):
    """Associations outside the reference genes for the model versions: counts, genes, overlap with scallionML."""
    outside = ~refgene
    rows = []
    for t in THRESH:
        hit = {}
        for c in ["scallionML__pg", "scallionML__gc", "AM__pg", "AM__gc"] + QT_VERSIONS:
            pv = 2 * norm.sf(np.abs(Zc[c]))
            hit[c] = outside & np.isfinite(pv) & (pv < t)
        for c in hit:
            ref = "scallionML__gc" if c.endswith("__gc") else "scallionML__pg"
            ga, gb_ = set(gene[hit[c]]), set(gene[hit[ref]])
            rows.append({"threshold": t, "weight": c, "name": NAMES[c], "hits": int(hit[c].sum()),
                         "hit_genes": len(ga), "compared_with": ref,
                         "hits_jaccard": (hit[c] & hit[ref]).sum() / max((hit[c] | hit[ref]).sum(), 1),
                         "hit_genes_jaccard": len(ga & gb_) / max(len(ga | gb_), 1)})
    return pd.DataFrame(rows)


def qt_main_tables(test):
    need = sorted(set(QT_COMMON) | set(QT_SINGLE) | set(QT_VERSIONS))
    code, pcode, Z, gc_, pc_ = load_qt(need, test)
    gb = join_gene("qt", code, pcode, gc_, pc_, test)
    Zc = {c: Z[:, j].astype(float) for j, c in enumerate(need)}
    del Z
    genes = gc_.names()
    ng, gene = len(genes), genes[code]
    train = training_genes()
    is_train = np.isin(genes, list(train))
    ref = gb["plof_p"] < SIG
    is_refgene = np.zeros(ng, bool)
    is_refgene[np.unique(code[ref])] = True
    refgene = is_refgene[code]
    refg = set(genes[is_refgene])
    common = np.all([np.isfinite(Zc[c]) for c in QT_COMMON], axis=0)
    print(f"tests {len(code):,}, genes {ng}, traits {len(pc_.d)}; reference {int(ref.sum())} pairs in {len(refg)} genes "
          f"({len(refg & train)} training); tests with a finite z in every column and a pLoF result: "
          f"{int((common & np.isfinite(gb['plof_p'])).sum()):,}", flush=True)

    levels, cons, lam, base = qt_main_signal(code, ng, is_train, Zc, gb, refgene, ref, common)
    hits = qt_main_tail_hits(gene, Zc, gb, refgene)
    isv = lambda x: x.isin(QT_VERSIONS)
    write_table(levels[isv(levels.weight)], "model_versions_levels.tsv")
    write_table(cons[isv(cons.a) | isv(cons.b)], "model_versions_contrasts.tsv")
    vh = qt_version_hits(gene, Zc, refgene)
    write_table(vh, "model_versions_hits.tsv")
    write_table(levels[~isv(levels.weight)], "signal_levels.tsv")
    write_table(cons[~(isv(cons.a) | isv(cons.b))], "signal_contrasts.tsv")
    write_table(hits, "tail_hits.tsv")

    with open_file(get_scallionml_prediction_path("calibration_curves")) as f:
        cur = pd.read_csv(f, sep="\t")
    cur = cur[cur.score.isin(SCORES)]
    p = gb["plof_p"]
    nom = base & ~refgene & (p >= SIG) & (p < 1e-3)
    nomg = set(gene[nom])
    pred = pd.read_csv(get_scallionml_prediction_path("genebass_predictions"), sep="\t",
                       usecols=["gene", "scallionML_crossfit"])
    with open_file(get_scallionml_prediction_path("imputation_summary")) as f:
        imp = pd.read_csv(f, sep="\t").set_index("weight").loc["AM__pg"]
    stats = {
        "tests": int(len(code)), "genes_tested": int(ng), "phenotypes": int(len(pc_.d)),
        "tests_with_plof_result": int(np.isfinite(p).sum()),
        "tests_used_for_signal": int(base.sum()),
        "tests_outside_reference_genes": int((~refgene).sum()),
        "reference_pairs": int(ref.sum()), "reference_genes": len(refg),
        "reference_genes_in_training": len(refg & train),
        "reference_pairs_used": int((base & ref).sum()),
        "nominal_pairs": int(nom.sum()), "nominal_genes": len(nomg),
        "nominal_genes_never_trained": len(nomg - train), "nominal_genes_in_training": len(nomg & train),
        "training_genes": len(train),
        "lambda_outside_reference_genes": {c: float(lam[c]) for c in QT_SINGLE + ["syn"]},
        "lambda_model_versions": {c: float(lam[c]) for c in QT_VERSIONS},
        "lambda_shuffled_percentile_range": [float(min(lam[c] for c in PG_SHUF)), float(max(lam[c] for c in PG_SHUF))],
        "weight_table_variants": int(len(pred)), "weight_table_genes": int(pred.gene.nunique()),
        "variants_without_alphamissense_pct": float(imp.pct_missing),
        "variants_without_alphamissense": int(imp.variants_missing),
        "genes_with_a_variant_without_alphamissense": int(imp.genes_with_a_missing_weight),
        "alphamissense_weights_imputed": int(imp.variants_imputed),
        "alphamissense_weights_still_missing": int(imp.variants_still_missing),
        "genes_without_any_alphamissense_weight": int(imp.genes_without_any_weight),
        "variants_without_scallionML_pct": float(100 * pred.scallionML_crossfit.isna().mean()),
        "calibration_curve_fold0": {c: {f"{g:.3f}": float(d) for g, d in zip(x.gpct, x.delta_iso)}
                                    for c, x in cur[cur.fold_left_out == 0].groupby("score")},
        "n_boot": N_BOOT,
    }
    write_json(stats, "burden_stats.json")
    print(levels[(levels.genes == "all") & ~isv(levels.weight)].round(4).to_string(index=False))
    print(cons[cons.stratum.isin(["reference", "nominal"]) & (cons.genes == "all")].round(4).to_string(index=False))
    print(hits.round(4).to_string(index=False))
    print(vh.round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in stats.items() if k != "calibration_curve_fold0"}, indent=1))


# ---------------------------------------------------------------------------
# binary traits, main weights (Supplementary Fig 1)
# ---------------------------------------------------------------------------
def bin_main_tables(test):
    code, pcode, Z, gc_, pc_ = load_bin(BIN_WEIGHTS, test=test)
    gb = join_gene("bin", code, pcode, gc_, pc_, test)
    wi = {c: j for j, c in enumerate(BIN_WEIGHTS)}
    genes = gc_.names()
    ng = len(genes)
    train = training_genes()
    shuf = {"shuf_pg": [c for c in BIN_WEIGHTS if c.startswith("perm__pg__")],
            "shuf_sml_gc": [c for c in BIN_WEIGHTS if c.startswith("scallionML__gc__perm")],
            "shuf_AM_gc": [c for c in BIN_WEIGHTS if c.startswith("AM__gc__perm")]}
    allc = BIN_SINGLE + [c for v in shuf.values() for c in v]
    common = np.ones(len(code), bool)
    for c in allc:
        common &= np.isfinite(Z[:, wi[c]])
    p = gb["plof_p"]
    has_p = np.isfinite(p)
    ref = has_p & (p < SIG)
    is_refgene = np.zeros(ng, bool)
    is_refgene[np.unique(code[ref])] = True
    refgenes = set(genes[is_refgene])
    refgene = is_refgene[code]
    print(f"tests {len(code):,}; with a finite z for every weight {common.sum():,}; and a pLoF result "
          f"{(common & has_p).sum():,}\nreference: {ref.sum():,} pairs in {len(refgenes)} genes "
          f"({len(refgenes & train)} training)", flush=True)

    is_train = np.isin(genes, list(train))
    sign = np.sign(gb["plof_beta"])
    sign[~np.isfinite(sign)] = 0
    base = common & has_p & (sign != 0)
    lam, v = {}, {}
    for c in allc + ["syn"]:
        z = gb["syn_z"] if c == "syn" else Z[:, wi[c]].astype(float)
        m = common & ~refgene & np.isfinite(z)
        lam[c] = float(np.median(z[m] ** 2) / CHI2_MED)
        v[c] = (z / np.sqrt(lam[c]) * sign).astype(np.float32)

    rng = np.random.default_rng(SEED_EVAL)
    levels, cons = [], []
    for sname, (lo, hi, is_ref, nonref) in STRATA.items():
        m = base & (ref if is_ref else (p >= lo) & (p < hi))
        if nonref:
            m &= ~refgene
        per = {c: per_gene(code, ng, v[c], m & np.isfinite(v[c])) for c in BIN_SINGLE + ["syn"]}
        for k, cs in shuf.items():
            per[k] = np.mean([per_gene(code, ng, v[c], m) for c in cs], axis=0)
        n_pairs = np.bincount(code[m], minlength=ng)
        for split, gm in (("all", np.ones(ng, bool)), ("never_trained", ~is_train), ("training", is_train)):
            for c, x in per.items():
                g = gm & np.isfinite(x)
                if g.sum() < 5:
                    continue
                b = boot_w(int(g.sum()), rng) @ x[g]
                levels.append({"stratum": sname, "genes": split, "weight": c, "name": NAMES[c], "n_genes": int(g.sum()),
                               "n_pairs": int(n_pairs[g].sum()), "mean": x[g].mean(), "ci_lo": np.percentile(b, 2.5),
                               "ci_hi": np.percentile(b, 97.5)})
            for ca, cb in BIN_CONTRASTS:
                g = gm & np.isfinite(per[ca]) & np.isfinite(per[cb])
                if g.sum() < 5:
                    continue
                cons.append({"stratum": sname, "genes": split, "a": ca, "b": cb, "n_genes": int(g.sum()),
                             **contrast_row(per[ca][g], per[cb][g], boot_w(int(g.sum()), rng))})
    levels, cons = pd.DataFrame(levels), pd.DataFrame(cons)
    write_table(levels, "binary_signal_levels.tsv")
    write_table(cons, "binary_signal_contrasts.tsv")

    # ---- associations outside the reference genes
    rng = np.random.default_rng(SEED_EVAL + 1)
    outside = ~refgene
    has = np.isfinite(gb["plof_z"]) & (sign != 0)
    ocode, ogenes = pd.factorize(code[outside])
    wb = rng.multinomial(len(ogenes), np.full(len(ogenes), 1 / len(ogenes)), size=N_BOOT).astype(float)
    rows = []
    for t in THRESH:
        hit, cnt, cnta, cntp = {}, {}, {}, {}
        for c in BIN_HIT_COLS:
            z = Z[:, wi[c]].astype(float)
            pv = 2 * norm.sf(np.abs(z))
            hit[c] = outside & np.isfinite(pv) & (pv < t)
            agree = hit[c] & has & (np.sign(z) == sign)
            cnt[c] = np.bincount(ocode, weights=hit[c][outside].astype(float), minlength=len(ogenes))
            cntp[c] = np.bincount(ocode, weights=(hit[c] & has)[outside].astype(float), minlength=len(ogenes))
            cnta[c] = np.bincount(ocode, weights=agree[outside].astype(float), minlength=len(ogenes))
            bs = (wb @ cnta[c]) / np.maximum(wb @ cntp[c], 1)
            rows.append({"threshold": t, "row": c, "name": NAMES[c], "hits": int(hit[c].sum()),
                         "hit_genes": int((cnt[c] > 0).sum()), "expected_null": outside.sum() * t,
                         "hits_with_plof": int(cntp[c].sum()), "agree": cnta[c].sum() / max(cntp[c].sum(), 1),
                         "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
        only = hit["scallionML__gc"] & ~hit["AM__pg"]
        z = Z[:, wi["scallionML__gc"]].astype(float)
        rows.append({"threshold": t, "row": "scallionML__gc: not an AM__pg hit", "hits": int(only.sum()),
                     "hit_genes": int(np.unique(code[only]).size), "hits_with_plof": int((only & has).sum()),
                     "agree": (only & has & (np.sign(z) == sign)).sum() / max((only & has).sum(), 1)})
        for ca, cb in BIN_HIT_PAIRS:
            for what, fa, fb in (("hits", cnt[ca], cnt[cb]),
                                 ("hit_genes", (cnt[ca] > 0).astype(float), (cnt[cb] > 0).astype(float))):
                bs = wb @ (fa - fb)
                rows.append({"threshold": t, "row": f"DIFFERENCE in {what}: {ca} minus {cb}", "diff": (fa - fb).sum(),
                             "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
            bs = (wb @ cnta[ca]) / np.maximum(wb @ cntp[ca], 1) - (wb @ cnta[cb]) / np.maximum(wb @ cntp[cb], 1)
            rows.append({"threshold": t, "row": f"DIFFERENCE in agreement: {ca} minus {cb}",
                         "diff": cnta[ca].sum() / max(cntp[ca].sum(), 1) - cnta[cb].sum() / max(cntp[cb].sum(), 1),
                         "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
    hits = pd.DataFrame(rows)
    write_table(hits, "binary_tail_hits.tsv")
    st = {"kind": "bin", "tests": int(len(code)), "genes_tested": int(np.unique(code).size),
          "traits": int(np.unique(pcode).size), "tests_with_plof_result": int(has_p.sum()),
          "tests_used_for_signal": int(base.sum()), "tests_outside_reference_genes": int(outside.sum()),
          "reference_pairs": int(ref.sum()), "reference_pairs_used": int((ref & base).sum()),
          "reference_genes": len(refgenes), "reference_genes_in_training": len(refgenes & train),
          "training_genes": len(train), "lambda": lam, "n_boot": N_BOOT}
    write_json(st, "binary_stats.json")
    print(levels[levels.genes == "all"].drop(columns=["genes", "name"]).round(4).to_string(index=False))
    print(hits.drop(columns=["name"]).round(4).to_string(index=False))


# ---------------------------------------------------------------------------
# threshold masks and steep weights (Fig 5e, Extended Data Fig 6, Supplementary Tables)
# ---------------------------------------------------------------------------
def max_t(D, obs):
    """D: resamples x K, obs: K. Joint 95% limits and single-step adjusted P from the maximum |t|."""
    se = D.std(0, ddof=1)
    mx = (np.abs(D - obs) / se).max(1)
    c = np.quantile(mx, 0.95)
    p_adj = np.array([(1 + (mx >= abs(o) / s).sum()) / (len(mx) + 1) for o, s in zip(obs, se)])
    return obs - c * se, obs + c * se, p_adj, se, c


def joint_rows(sname, split, n_genes, X, B, rows, trend, keep):
    """scallionML against each comparator over the nine weights: per-weight and joint (max-|t|) intervals of the
    difference and of the squared ratio; trend over the powers of the exome-wide rank."""
    for cmp in JOINT_COMPARATORS:
        ca, cb = [f"scallionML__{k}" for k in JOINT_ORDER], [f"{cmp}__{k}" for k in JOINT_ORDER]
        obs_a, obs_b = np.array([X[c].mean() for c in ca]), np.array([X[c].mean() for c in cb])
        Ba, Bb = np.column_stack([B[c] for c in ca]), np.column_stack([B[c] for c in cb])
        d_obs, D = obs_a - obs_b, Ba - Bb
        with np.errstate(invalid="ignore", divide="ignore"):
            l_obs, L = 2 * np.log(obs_a / obs_b), 2 * np.log(Ba / Bb)        # log of the squared ratio
        jl, jh, pj, se, crit = max_t(D, d_obs)
        ok = np.isfinite(L).all() and np.isfinite(l_obs).all()
        rl, rh = (max_t(L, l_obs)[:2] if ok else (np.full(len(JOINT_ORDER), np.nan),) * 2)
        for j, k in enumerate(JOINT_ORDER):
            rows.append({"stratum": sname, "genes": split, "comparator": cmp, "weight": k, "n_genes": n_genes,
                         "diff": d_obs[j], "se": se[j], "ci_lo": np.percentile(D[:, j], 2.5),
                         "ci_hi": np.percentile(D[:, j], 97.5), "joint9_lo": jl[j], "joint9_hi": jh[j],
                         "joint9_p": pj[j], "joint9_crit": crit, "ratio_sq": np.exp(l_obs[j]),
                         "ratio_sq_lo": np.exp(np.percentile(L[:, j], 2.5)) if ok else np.nan,
                         "ratio_sq_hi": np.exp(np.percentile(L[:, j], 97.5)) if ok else np.nan,
                         "ratio_sq_joint9_lo": np.exp(rl[j]), "ratio_sq_joint9_hi": np.exp(rh[j])})
        if split == "all" and sname in ("nominal", "reference"):
            keep[(sname, cmp)] = (D, d_obs, L, l_obs)
        idx = [JOINT_ORDER.index(k) for k in JOINT_POWERS]
        x = np.array(list(JOINT_POWERS.values()))
        xc = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
        for name, o, S in (("diff", d_obs, D), ("log_ratio_sq", l_obs, L)):
            for stat, wv in (("slope_per_doubling_of_the_power", xc), ("power8_minus_power1", np.array([-1.0, 0, 0, 1]))):
                est, dr = float(o[idx] @ wv), S[:, idx] @ wv
                pv = 2 * min((1 + (dr <= 0).sum()), (1 + (dr >= 0).sum())) / (len(dr) + 1)
                trend.append({"stratum": sname, "genes": split, "comparator": cmp, "measure": name, "statistic": stat,
                              "estimate": est, "ci_lo": np.percentile(dr, 2.5), "ci_hi": np.percentile(dr, 97.5),
                              "p_two_sided": min(pv, 1.0)})


def joint18(out, keep):
    """Joint intervals over nine weights x (nominal, reference), all genes; the two strata resample independently."""
    for cmp in JOINT_COMPARATORS:
        Dn, dn, Ln, ln = keep[("nominal", cmp)]
        Dr, dr_, Lr, lr = keep[("reference", cmp)]
        for tag, D, o, tr in (("joint18", np.hstack([Dn, Dr]), np.concatenate([dn, dr_]), lambda x: x),
                              ("ratio_sq_joint18", np.hstack([Ln, Lr]), np.concatenate([ln, lr]), np.exp)):
            lo_, hi_, pj, _, crit = max_t(D, o)
            for i, (sname, k) in enumerate([(s, k) for s in ("nominal", "reference") for k in JOINT_ORDER]):
                sel = (out.stratum == sname) & (out.genes == "all") & (out.comparator == cmp) & (out.weight == k)
                out.loc[sel, f"{tag}_lo"], out.loc[sel, f"{tag}_hi"] = tr(lo_[i]), tr(hi_[i])
                if tag == "joint18":
                    out.loc[sel, "joint18_p"], out.loc[sel, "joint18_crit"] = pj[i], crit
    return out


def family_tables(family, kind, test):
    """Signal, contrasts and associations of the threshold masks or the steep weights, with the reference weights
    on the same tests (those with a z for every reference weight). A mask without a variant for a pair has no z:
    signal 0, no association. pLoF support of an association: sup05 (sup001) = pLoF burden P < 0.05 (1e-3) in the
    same direction. Steep weights, quantitative: also the joint intervals over the nine weights and the trend."""
    kinds = FAMILIES[family]
    masks = [f"{c}__{k}" for k in kinds for c in SCORES]
    cols = FAMILY_REF + masks
    if kind == "qt":
        code, pcode, Z, gc_, pc_ = load_qt(cols, test)
    else:
        code, pcode, Z, gc_, pc_ = load_bin(cols, masks=masks if family == "threshold" else (), test=test)
    gb = join_gene(kind, code, pcode, gc_, pc_, test)
    wi = {c: j for j, c in enumerate(cols)}
    genes = gc_.names()
    ng = len(genes)
    train = training_genes()
    common = np.ones(len(code), bool)
    for c in FAMILY_REF:
        common &= np.isfinite(Z[:, wi[c]])
    p = gb["plof_p"]
    has_p = np.isfinite(p)
    ref = has_p & (p < SIG)
    is_refgene = np.zeros(ng, bool)
    is_refgene[np.unique(code[ref])] = True
    refgene = is_refgene[code]
    print(f"tests {len(code):,}; with a finite z for every reference weight {common.sum():,}; and a pLoF result "
          f"{(common & has_p).sum():,}\nreference: {ref.sum():,} pairs in {int(is_refgene.sum())} genes "
          f"({len(set(genes[is_refgene]) & train)} training)", flush=True)

    is_train = np.isin(genes, list(train))
    sign = np.sign(gb["plof_beta"])
    sign[~np.isfinite(sign)] = 0
    base = common & has_p & (sign != 0)
    lam, v, fin = {}, {}, {}
    for c in cols:
        z = Z[:, wi[c]].astype(float)
        fin[c] = np.isfinite(z)
        lam[c] = float(np.median(z[common & ~refgene & fin[c]] ** 2) / CHI2_MED)
        v[c] = np.where(fin[c], z / np.sqrt(lam[c]) * sign, 0.0).astype(np.float32)
    print("lambda outside the reference genes:", {k: round(x, 3) for k, x in lam.items()}, flush=True)

    contrasts = ([("scallionML__pg", "AM__pg"), ("scallionML__gc", "AM__gc"), ("scallionML__pg", "rank_mean__pg"),
                  ("scallionML__gc", "rank_mean__gc"), ("scallionML__gc", "scallionML__pg"), ("AM__gc", "AM__pg"),
                  ("scallionML__gc", "AM__pg"), ("AM__pg", "genebass_baseline")]
                 + [(f"scallionML__{k}", f"AM__{k}") for k in kinds]
                 + [(f"scallionML__{k}", f"rank_mean__{k}") for k in kinds]
                 + [(f"rank_mean__{k}", f"AM__{k}") for k in kinds]
                 + [(f"{c}__{k}", f"{c}__{t}") for c in SCORES for k in kinds for t in ("pg", "gc")]
                 + [(f"scallionML__{k}", f"AM__{t}") for k in kinds for t in ("pg", "gc")]
                 + [(f"{c}__{k}", "genebass_baseline") for c in SCORES for k in kinds])
    joint = family == "steep" and kind == "qt"
    rng = np.random.default_rng(SEED_EVAL)
    levels, cons, jrows, trend, keep = [], [], [], [], {}
    for sname, (lo, hi, is_ref, nonref) in STRATA.items():
        m = base & (ref if is_ref else (p >= lo) & (p < hi))
        if nonref:
            m &= ~refgene
        per = {c: per_gene(code, ng, v[c], m) for c in cols}
        n_pairs = np.bincount(code[m], minlength=ng)
        for split, gm in (("all", np.ones(ng, bool)), ("never_trained", ~is_train)):
            g = gm & (n_pairs > 0)              # the same genes for every weight: a missing z counts as 0
            if g.sum() < 5:
                continue
            wt = boot_w(int(g.sum()), rng)      # one set of resamples per stratum, shared by all weights
            X = {c: per[c][g] for c in cols}
            B = {c: wt @ X[c] for c in cols}
            mm = m & gm[code]
            for c in cols:
                levels.append({"stratum": sname, "genes": split, "weight": c, "name": NAMES[c], "n_genes": int(g.sum()),
                               "n_pairs": int(n_pairs[g].sum()), "pairs_tested": float(fin[c][mm].mean()),
                               "mean": X[c].mean(), "ci_lo": np.percentile(B[c], 2.5), "ci_hi": np.percentile(B[c], 97.5)})
            for ca, cb in contrasts:
                xa, xb, ba, bb = X[ca], X[cb], B[ca], B[cb]
                d, r2 = ba - bb, (ba / bb) ** 2
                cons.append({"stratum": sname, "genes": split, "a": ca, "b": cb, "n_genes": int(g.sum()),
                             "mean_a": xa.mean(), "mean_b": xb.mean(), "diff": xa.mean() - xb.mean(),
                             "ci_lo": np.percentile(d, 2.5), "ci_hi": np.percentile(d, 97.5),
                             "ratio_sq": (xa.mean() / xb.mean()) ** 2, "ratio_sq_lo": np.percentile(r2, 2.5),
                             "ratio_sq_hi": np.percentile(r2, 97.5)})
            if joint:
                joint_rows(sname, split, int(g.sum()), X, B, jrows, trend, keep)
        print(f"  stratum {sname} done", flush=True)
    prefix = f"{family}_{KIND_NAME[kind]}"
    write_table(pd.DataFrame(levels), f"{prefix}_signal_levels.tsv")
    write_table(pd.DataFrame(cons), f"{prefix}_signal_contrasts.tsv")
    if joint:
        write_table(joint18(pd.DataFrame(jrows), keep), f"{prefix}_joint_contrasts.tsv")
        write_table(pd.DataFrame(trend), f"{prefix}_trend.tsv")

    # ---- associations outside the reference genes, and their pLoF support
    rng = np.random.default_rng(SEED_EVAL + 1)
    outside = common & ~refgene
    has = np.isfinite(gb["plof_z"]) & (sign != 0)
    ocode, ogenes = pd.factorize(code[outside])
    no = len(ogenes)
    wb = rng.multinomial(no, np.full(no, 1 / no), size=N_BOOT).astype(float)
    cnt_of = lambda mask: np.bincount(ocode, weights=mask[outside].astype(float), minlength=no)
    pct = lambda x: (np.percentile(x, 2.5), np.percentile(x, 97.5))
    hit_pairs = ([("scallionML__pg", "AM__pg"), ("scallionML__gc", "AM__gc"), ("scallionML__gc", "AM__pg"),
                  ("scallionML__gc", "rank_mean__gc"), ("scallionML__pg", "rank_mean__pg"), ("AM__pg", "genebass_baseline")]
                 + [(f"scallionML__{k}", f"AM__{k}") for k in kinds] + [(f"scallionML__{k}", f"rank_mean__{k}") for k in kinds]
                 + [(f"{c}__{k}", f"{c}__pg") for c in SCORES for k in kinds]
                 + [(f"scallionML__{k}", "AM__pg") for k in kinds] + [(f"scallionML__{k}", "AM__gc") for k in kinds])
    rows, diffs = [], []
    for t in THRESH:
        G = {}
        for c in cols:
            z = Z[:, wi[c]].astype(float)
            pv = 2 * norm.sf(np.abs(z))
            hit = outside & fin[c] & (pv < t)
            same = hit & has & (np.sign(z) == sign)
            g = {"hits": cnt_of(hit), "plof": cnt_of(hit & has), "agree": cnt_of(same),
                 "sup05": cnt_of(same & (p < 0.05)), "sup001": cnt_of(same & (p < 1e-3))}
            G[c] = g
            r = {"threshold": t, "weight": c, "name": NAMES[c], "tests": int((outside & fin[c]).sum()),
                 "expected_null": (outside & fin[c]).sum() * t, "hits": int(g["hits"].sum()),
                 "hit_genes": int((g["hits"] > 0).sum()), "hits_with_plof": int(g["plof"].sum()),
                 "hit_genes_with_plof": int((g["plof"] > 0).sum())}
            den = np.maximum(wb @ g["plof"], 1)
            for k in ("agree", "sup05", "sup001"):
                lo, hi = pct((wb @ g[k]) / den)
                r.update({f"{k}_hits": int(g[k].sum()), f"{k}_share": g[k].sum() / max(g["plof"].sum(), 1),
                          f"{k}_share_lo": lo, f"{k}_share_hi": hi})
            for k in ("sup05", "sup001"):
                lo, hi = pct(wb @ (g[k] > 0).astype(float))
                r.update({f"{k}_genes": int((g[k] > 0).sum()), f"{k}_genes_lo": lo, f"{k}_genes_hi": hi,
                          f"{k}_gene_share": (g[k] > 0).sum() / max((g["plof"] > 0).sum(), 1)})
            rows.append(r)
        share = lambda g, k, W: (W @ g[k]) / np.maximum(W @ g["plof"], 1)
        one = np.ones((1, no))
        for ca, cb in hit_pairs:
            A, B = G[ca], G[cb]
            for what, fa, fb in (("hits", A["hits"], B["hits"]),
                                 ("hit_genes", (A["hits"] > 0).astype(float), (B["hits"] > 0).astype(float)),
                                 ("sup05_hits", A["sup05"], B["sup05"]),
                                 ("sup05_genes", (A["sup05"] > 0).astype(float), (B["sup05"] > 0).astype(float)),
                                 ("sup001_hits", A["sup001"], B["sup001"]),
                                 ("sup001_genes", (A["sup001"] > 0).astype(float), (B["sup001"] > 0).astype(float))):
                lo, hi = pct(wb @ (fa - fb))
                diffs.append({"threshold": t, "a": ca, "b": cb, "measure": what, "a_value": fa.sum(), "b_value": fb.sum(),
                              "diff": (fa - fb).sum(), "lo": lo, "hi": hi})
            for k in ("agree", "sup05", "sup001"):
                lo, hi = pct(share(A, k, wb) - share(B, k, wb))
                va, vb = share(A, k, one)[0], share(B, k, one)[0]
                diffs.append({"threshold": t, "a": ca, "b": cb, "measure": f"{k}_share", "a_value": va, "b_value": vb,
                              "diff": va - vb, "lo": lo, "hi": hi})
    write_table(pd.DataFrame(rows), f"{prefix}_tail_hits.tsv")
    write_table(pd.DataFrame(diffs), f"{prefix}_tail_hit_differences.tsv")
    st = {"kind": kind, "family": family, "tests": int(len(code)), "tests_common": int(common.sum()),
          "tests_used_for_signal": int(base.sum()), "tests_outside_reference_genes": int(outside.sum()),
          "reference_pairs": int(ref.sum()), "reference_pairs_used": int((ref & base).sum()),
          "reference_genes": int(is_refgene.sum()), "lambda": lam,
          "share_of_common_tests_with_a_z": {c: float(fin[c][common].mean()) for c in cols}, "n_boot": N_BOOT}
    write_json(st, f"{prefix}_stats.json")
    lv = pd.DataFrame(levels)
    lv = lv[(lv.genes == "all") & lv.stratum.isin(["reference", "nominal", "negative_control_over_0.5"])]
    print(lv.pivot_table(index="weight", columns="stratum", values="mean", sort=False).round(4).to_string())


# ---------------------------------------------------------------------------
# Supplementary Table 3: the nine weights of the three scores, quantitative traits
# ---------------------------------------------------------------------------
ST3_SCORES = {"scallionML": "scallionML", "rank_mean": "mean rank", "AM": "AlphaMissense"}
ST3_KINDS = {"pg": "percentile within the gene", "gr": "rank across all variants (r)", "gp2": "r, power 2",
             "gp4": "r, power 4", "gp8": "r, power 8", "cv": "ClinVar curve of r",
             "pp4": "within-gene percentile (q), power 4", "pc": "Scallion curve of q",
             "gc": "calibrated (Scallion curve of r)"}
ST3_STEEP = {"gp4", "gp8", "cv", "pp4", "pc", "gc"}
ST3_STRATA = {"reference": "pLoF P < 2.5e-6 (reference pairs)", "nominal": "2.5e-6 <= pLoF P < 1e-3",
              "nominal_2.5e-6_1e-4": "2.5e-6 <= pLoF P < 1e-4", "nominal_1e-4_1e-3": "1e-4 <= pLoF P < 1e-3",
              "weak_1e-3_0.05": "1e-3 <= pLoF P < 0.05", "negative_control_over_0.5": "pLoF P > 0.5 (negative control)"}
ST3_GENES = {"all": "all", "never_trained": "without a Scallion score"}


def read_table(name):
    with open_file(get_weighted_burden_results_path("tables", name)) as f:
        return pd.read_csv(f, sep="\t")


def st3_tidy(d, keys):
    """Readable labels, fixed order of rows."""
    d = d[d.stratum.isin(ST3_STRATA) & d.genes.isin(ST3_GENES)].copy()
    d = d[~((d.stratum == "reference") & (d.genes == "never_trained"))]   # six genes: not a set to resample
    for c, order in (("stratum", ST3_STRATA), ("genes", ST3_GENES)):
        d[c] = pd.Categorical(d[c], list(order))
    for k in keys:
        d[k] = pd.Categorical(d[k], list(ST3_KINDS if "weight" in k else ST3_SCORES))
    d = d.sort_values(["stratum", "genes"] + keys)
    d["pairs"], d["genes"] = d.stratum.map(ST3_STRATA), d.genes.map(ST3_GENES)
    return d


def st3_split(col):
    s = col.str.split("__", n=1, expand=True)
    return s[0], s[1]


def st3_save(d, cols, name, dec=4):
    out = d[cols].copy()
    num = out.select_dtypes("number").columns.difference(["n_genes", "n_pairs"])
    out[num] = out[num].round(dec) + 0.0            # + 0.0: no "-0.0"
    write_table(out, name)


def supplementary_table3():
    """a signal of every score and weight; b scallionML against the mean rank and AlphaMissense with the same weight
    (per-weight and joint intervals); c each weight against the percentile and calibrated weight of the same
    score; d trend of the squared ratio over the powers of the rank. Only the exponential of the trend is computed."""
    lev = read_table("steep_quantitative_signal_levels.tsv")
    con = read_table("steep_quantitative_signal_contrasts.tsv")
    joint = read_table("steep_quantitative_joint_contrasts.tsv")
    trend = read_table("steep_quantitative_trend.tsv")
    n_pairs = lev.drop_duplicates(["stratum", "genes"]).set_index(["stratum", "genes"]).n_pairs

    a = lev.copy()
    a["score"], a["weight_kind"] = st3_split(a.weight)
    a = a[a.score.isin(ST3_SCORES) & a.weight_kind.isin(ST3_KINDS)]
    a = st3_tidy(a, ["score", "weight_kind"])
    a["score"], a["weight"] = a.score.map(ST3_SCORES), a.weight_kind.map(ST3_KINDS)
    a["steep"] = np.where(a.weight_kind.isin(ST3_STEEP), "yes", "no")
    a = a.rename(columns={"mean": "signal"})
    st3_save(a, ["pairs", "genes", "n_pairs", "n_genes", "score", "weight", "steep", "signal", "ci_lo", "ci_hi"],
             "supplementary_table3a_signal.tsv")

    b = joint.rename(columns={"weight": "weight_kind"}).copy()
    b["n_pairs"] = [n_pairs[(s, g)] for s, g in zip(b.stratum, b.genes)]
    b = st3_tidy(b, ["comparator", "weight_kind"])
    b["comparison"] = "scallionML against " + b.comparator.map(ST3_SCORES).astype(str)
    b["weight"] = b.weight_kind.map(ST3_KINDS)
    b["steep"] = np.where(b.weight_kind.isin(ST3_STEEP), "yes", "no")
    b = b.rename(columns={"joint9_lo": "joint_lo", "joint9_hi": "joint_hi", "joint9_p": "joint_P",
                          "ratio_sq": "squared_ratio", "ratio_sq_lo": "squared_ratio_ci_lo",
                          "ratio_sq_hi": "squared_ratio_ci_hi", "ratio_sq_joint9_lo": "squared_ratio_joint_lo",
                          "ratio_sq_joint9_hi": "squared_ratio_joint_hi"})
    st3_save(b, ["pairs", "genes", "n_pairs", "n_genes", "comparison", "weight", "steep", "diff", "ci_lo", "ci_hi",
                 "joint_lo", "joint_hi", "joint_P", "squared_ratio", "squared_ratio_ci_lo", "squared_ratio_ci_hi",
                 "squared_ratio_joint_lo", "squared_ratio_joint_hi"], "supplementary_table3b_scores_same_weight.tsv")

    c = con.copy()
    c["score"], c["weight_kind"] = st3_split(c.a)
    sb, kb = st3_split(c.b)
    c = c[(c.score == sb) & c.score.isin(ST3_SCORES) & kb.isin(["pg", "gc"]) & c.weight_kind.isin(ST3_KINDS)].copy()
    c["against"] = st3_split(c.b)[1].map({"pg": "percentile weight", "gc": "calibrated weight"})
    c["n_pairs"] = [n_pairs[(s, g)] for s, g in zip(c.stratum, c.genes)]
    c = st3_tidy(c, ["score", "weight_kind"])
    c["score"], c["weight"] = c.score.map(ST3_SCORES), c.weight_kind.map(ST3_KINDS)
    c = c.sort_values(["stratum", "genes", "score", "against", "weight_kind"],
                      key=lambda s: s.cat.codes if s.dtype == "category" else s)
    c = c.rename(columns={"ratio_sq": "squared_ratio", "ratio_sq_lo": "squared_ratio_ci_lo",
                          "ratio_sq_hi": "squared_ratio_ci_hi"})
    st3_save(c, ["pairs", "genes", "n_pairs", "n_genes", "score", "weight", "against", "diff", "ci_lo", "ci_hi",
                 "squared_ratio", "squared_ratio_ci_lo", "squared_ratio_ci_hi"],
             "supplementary_table3c_weights_same_score.tsv")

    d = trend[(trend.measure == "log_ratio_sq") & (trend.statistic == "slope_per_doubling_of_the_power")].copy()
    d = st3_tidy(d, ["comparator"])
    d["comparison"] = "scallionML against " + d.comparator.map(ST3_SCORES).astype(str)
    for x, y in (("estimate", "factor_per_doubling"), ("ci_lo", "ci_lo"), ("ci_hi", "ci_hi")):
        d[y] = np.exp(d[x])
    st3_save(d, ["pairs", "genes", "comparison", "factor_per_doubling", "ci_lo", "ci_hi", "p_two_sided"],
             "supplementary_table3d_trend.tsv")


def main(args):
    if args.quantitative:
        print("\n=== quantitative traits, main weights ===", flush=True)
        qt_main_tables(args.test)
    if args.binary:
        print("\n=== binary traits, main weights ===", flush=True)
        bin_main_tables(args.test)
    for family in ("threshold", "steep"):
        if getattr(args, family):
            for kind in ("qt", "bin"):
                print(f"\n=== {family}, {KIND_NAME[kind]} traits ===", flush=True)
                family_tables(family, kind, args.test)
    if args.supplementary:
        print("\n=== Supplementary Table 3 ===", flush=True)
        supplementary_table3()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tables of the weighted burden section from the burden run: signed burden signal, contrasts "
                    "between weights, associations outside the reference genes.")
    parser.add_argument("--quantitative", action="store_true", help="Main weights, quantitative traits")
    parser.add_argument("--binary", action="store_true", help="Main weights, binary traits")
    parser.add_argument("--threshold", action="store_true", help="Threshold masks, both trait types")
    parser.add_argument("--steep", action="store_true",
                        help="Steep weights, both trait types; joint intervals and trend (quantitative)")
    parser.add_argument("--supplementary", action="store_true", help="Supplementary Table 3 (after --steep)")
    parser.add_argument("--test", action="store_true", help="Read the --test outputs of burden.py")
    main(parser.parse_args())
