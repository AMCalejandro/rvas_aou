import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import norm, permutation_test, rankdata, spearmanr, wilcoxon

from scallion.build_tables import add_scores, fit_eb
from scallionML.predict import gene_aliases
from utils.io import open_file, path_exists
from utils.resources import (AM_BENIGN, AM_PATH, DELTA, FIT_ALPHA, HQ_LR_SPREAD, LOGPDF_COLS, MAX_REF_MAF,
                             MAX_REL_JITTER, SCALLIONML_FEATURES as FEATURES, SCORE, UKBBGYM_CLINVAR_URL,
                             UKBBGYM_MASTER_URL, UKBBGYM_REVISION, get_external_path, get_processed_path,
                             get_protein_benchmark_path, get_scallionml_prediction_path,
                             get_scallionml_results_path)
from utils.scallion import apply_scallion_qc
from utils.scallionml import KEY, load_training_table

MASTER = "genebass_annotated.parquet"
CLINVAR = "clinvar_annotated.parquet"        # UKBBGym's ClinVar table (other_benchmarks/ of its dataset)
CLINVAR_SCORES = "ukbbgym_clinvar_scores.parquet"    # scallionML for the missense SNVs of that table
DOMAINS = "ukbbgym_domains.parquet"          # per-pair correlations by side of a structural split
CLINVAR_AUROC = "ukbbgym_clinvar_auroc.parquet"      # per gene and tool ClinVar auROC (ukbbgym_correlations.py)
SCORES = "ukbbgym_scores.parquet"            # the new-score file handed to UKBBGym
GENES = "ukbbgym_genes.tsv"                  # benchmark genes with their gene sets
PAIRS = "ukbbgym_per_pair.parquet"           # per gene-trait pair and tool correlations (ukbbgym_correlations.py)
MAC = 20                                     # UKBBGym: minor allele count of the rare variants
MIN_VARIANTS = 100                           # UKBBGym: a pair needs more rare variants than this
CI_FACTOR = 1.96                             # UKBBGym notebooks: interval of a mean, +- 1.96 SEM
N_PERM = 1_000_000                           # UKBBGym ClinVar notebook: permutations of the across-score pairing
# qt_tests of the FlexRV grid: gene, reference_gene (a pLoF burden P < 2.5e-6 for some quantitative trait)
TEST_LIST = "gs://aou_amc/scallion_publication/tmp/flexrv_pilot/test_list/qt_tests.parquet"
# column of the score file -> what it is
NEW = {"scallionML": "scallionML, the model fitted on all training genes",
       "scallionML_crossfit": "scallionML, each gene scored by a fit that left out its fold of training genes",
       "mean_rank": "mean quantile rank of the 16 predictors (no training)"}
N_BOOT, SEED = 2000, 1
# protein levels
ANCHOR_ALPHA = 0.05                          # family-wise level of the pLoF reference test, over the genes with one
LOF_LIKE = "scallion_prob_lof_like_eb"       # posterior probability of the two loss-of-function classes
PROTEIN_MIN_N = 10                           # a gene needs this many variants with a protein score
PROTEIN_SEED, RESIDUE_SEED = 20261210, 20261211     # gene bootstraps: the comparisons, the residue groups
LEAD_MAX = 50.0                              # no strong common variant: the protein's lead LOG10P is below this
ARTEFACT_GENES = ["PKD1", "PTPRH"]           # measurement suspected to be an assay artefact
ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction/{}"
UNIPROT_API = "https://rest.uniprot.org/uniprotkb/{}.json"
RADIUS = 10.0                                # burial: CB atoms (CA for glycine) within this distance, in angstrom
CLEAVED = {"Signal", "Transit peptide"}


##################### SHARED HELPERS #####################
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_parquet(path, columns=None):
    with open_file(path, "rb") as f:
        return pd.read_parquet(f, columns=columns)


def pa_isin(column, values):
    """Rows of a pyarrow column whose value is in the sorted numpy array values."""
    x = column.to_numpy()
    i = np.clip(np.searchsorted(values, x), 0, len(values) - 1)
    return values[i] == x


def boot_weights(n):
    """N_BOOT paired bootstrap draws of n units, as weights of their mean."""
    return np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=N_BOOT) / n


def interval(wt, v):
    return np.percentile(wt @ np.asarray(v, float), [2.5, 97.5])


##################### UKBBGYM #####################
# The per-pair correlations themselves are computed by UKBBGym's code (ukbbgym_correlations.py, run in its environment).
# ---------------------------------------------------------------------------
# UKBBGym master table
# ---------------------------------------------------------------------------
def ukbbgym_download(cache_dir, upload, overwrite, name=MASTER, url=UKBBGYM_MASTER_URL, external="ukbbgym_master"):
    """A table of the UKBBGym dataset (default: the Genebass master table) at the pinned revision, into cache_dir;
    with upload, copied to get_external_path(external)."""
    local = os.path.join(cache_dir, name)
    if os.path.exists(local) and not overwrite:
        print(f"[i] {local} exists; use --overwrite", flush=True)
    else:
        os.makedirs(cache_dir, exist_ok=True)
        print(f"downloading {url} ...", flush=True)
        urllib.request.urlretrieve(url, local + ".part")
        os.replace(local + ".part", local)
    print(f"{local}: {os.path.getsize(local):,} bytes, revision {UKBBGYM_REVISION}, sha256 {sha256(local)}",
          flush=True)
    if upload:
        raw = get_external_path(external)
        if path_exists(raw) and not overwrite:
            print(f"[i] {raw} exists; use --overwrite", flush=True)
            return
        with open(local, "rb") as f, open_file(raw, "wb") as g:
            g.write(f.read())
        print(f"-> {raw}", flush=True)


# ---------------------------------------------------------------------------
# score file and gene sets
# ---------------------------------------------------------------------------
def ukbbgym_upload_scores(out, out_genes):
    """The score file and the gene sets, copied to the bucket."""
    for local, raw in [(out, get_scallionml_prediction_path("ukbbgym_scores")),
                       (out_genes, get_scallionml_results_path("tables", GENES))]:
        with open(local, "rb") as f, open_file(raw, "wb") as h:
            h.write(f.read())
        print(f"-> {raw}", flush=True)


def ukbbgym_scores(cache_dir, out_dir, upload, overwrite):
    """The scores of the benchmark variants, keyed as the master table (chrom, pos, ref, alt, region), and the
    benchmark genes with their gene sets. Higher = more damaging for every column."""
    out, out_genes = os.path.join(out_dir, SCORES), os.path.join(out_dir, GENES)
    if os.path.exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite", flush=True)
        if upload:
            ukbbgym_upload_scores(out, out_genes)
        return
    m = pd.read_parquet(os.path.join(cache_dir, MASTER), columns=KEY + [
        "id", "region", "gene_name", "phenotype", "AF", "n_cases", "mean_pheno_value", "is_indel",
        "consequence_missense_variant", "am_pathogenicity", "am_pathogenicity_is_na"])
    assert not m.duplicated(["id", "region"]).any()
    print(f"master table: {len(m):,} rows, {m.id.nunique():,} variants, {m.region.nunique()} genes", flush=True)

    cf = read_parquet(get_scallionml_prediction_path("genebass_crossfit"))
    prod = read_parquet(get_scallionml_prediction_path("genebass_production"), KEY + ["gene", "scallionML"])
    assert not cf.duplicated(KEY).any() and (cf[KEY + ["gene"]].values == prod[KEY + ["gene"]].values).all()
    cf = cf.rename(columns={"scallionML": "scallionML_crossfit", "rank_mean": "mean_rank", "AM": "AM_ours"})
    cf["scallionML"] = prod.scallionML.to_numpy()
    del prod
    d = m.merge(cf, on=KEY, how="left")
    del cf

    # ---- variants
    mis = d.consequence_missense_variant.astype(bool) & ~d.is_indel.astype(bool)
    rare = mis & d.mean_pheno_value.notna() & (d.AF <= MAC / (2 * d.n_cases))
    has = d.scallionML.notna()
    for name, k in [("missense SNV", mis), (f"missense SNV, minor allele count <= {MAC}", rare)]:
        print(f"{name}: {k.sum():,} rows, scored {(k & has).sum():,} ({(k & has).sum() / k.sum():.4f}); of the "
              f"scored, our gene is the benchmark gene in {(k & has & (d.ensg == d.region)).sum():,}", flush=True)
    j = d[rare & has & ~d.am_pathogenicity_is_na.astype(bool) & d.AM_ours.notna()]
    print(f"AlphaMissense, ours against the master table: Spearman "
          f"{j.AM_ours.corr(j.am_pathogenicity, method='spearman'):.5f} over {len(j):,} rows; equal within 1e-3 in "
          f"{(np.abs(j.AM_ours - j.am_pathogenicity) < 1e-3).mean():.4f}", flush=True)

    # ---- genes. Training gene: one of the Scallion genes the model was trained on (current or earlier symbol).
    al = gene_aliases()
    train = set(load_training_table(columns=["gene_symbol"]).gene_symbol)
    train_ensg = set(d.ensg[d.scallion_gene.isin(train)].dropna())
    ref = read_parquet(TEST_LIST, ["gene", "reference_gene"])
    ref = set(ref.gene[ref.reference_gene])
    d["rare"], d["scored"] = rare, rare & has
    # a rare variant of the benchmark gene that the model was trained on under another (training) gene
    d["training_variant"] = rare & d.scallion_gene.isin(train)
    g = d.groupby(["region", "gene_name", "phenotype"], as_index=False).agg(
        n_rare_missense=("rare", "sum"), n_scored=("scored", "sum"), n_training_variants=("training_variant", "sum"))
    g["training_gene"] = g.gene_name.map(lambda x: al.get(x, x)).isin(train) | g.region.isin(train_ensg)
    # never trained: not a training gene and none of its rare variants among the variants of a training gene
    g["shares_training_variants"] = ~g.training_gene & (g.n_training_variants > 0)
    g["never_trained"] = ~g.training_gene & ~g.shares_training_variants
    g["reference_gene"] = g.gene_name.isin(ref)
    g["enough_variants"] = g.n_rare_missense > MIN_VARIANTS
    print(f"\nbenchmark genes: {len(g)}; training genes in the model {len(train)}", flush=True)
    for name, k in [("all pairs", g.region.notna()), (f"pairs with > {MIN_VARIANTS} rare missense SNVs",
                                                       g.enough_variants)]:
        print(f"{name}: {k.sum()}; training {(k & g.training_gene).sum()}, never trained "
              f"{(k & g.never_trained).sum()} (of these, reference genes "
              f"{(k & g.never_trained & g.reference_gene).sum()}); reference genes {(k & g.reference_gene).sum()}",
              flush=True)
    print("not training genes, with rare variants of a training gene (in neither gene set):\n"
          + g[g.shares_training_variants][["region", "gene_name", "phenotype", "n_rare_missense",
                                           "n_training_variants", "enough_variants"]].to_string(index=False),
          flush=True)
    print(f"pairs with enough variants and every rare missense SNV scored: "
          f"{(g.enough_variants & (g.n_scored == g.n_rare_missense)).sum()}; share scored, lowest gene "
          f"{(g.n_scored / g.n_rare_missense)[g.enough_variants].min():.3f}", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    d.loc[has, KEY + ["region"] + list(NEW)].to_parquet(out, index=False)
    g.to_csv(out_genes, sep="\t", index=False)
    print(f"-> {out}: {has.sum():,} rows\n-> {out_genes}", flush=True)
    if upload:
        ukbbgym_upload_scores(out, out_genes)


# ---------------------------------------------------------------------------
# scores of UKBBGym's ClinVar variants
# ---------------------------------------------------------------------------
def ukbbgym_clinvar_scores(cache_dir, out_dir, upload, overwrite):
    """scallionML (the model fitted on all training genes, from the table of every possible missense variant) for
    the missense SNVs of UKBBGym's ClinVar table, keyed by variant and gene, with the training-gene flag."""
    out = os.path.join(out_dir, CLINVAR_SCORES)
    raw = get_scallionml_prediction_path("ukbbgym_clinvar_scores")
    ukbbgym_download(cache_dir, upload, False, CLINVAR, UKBBGYM_CLINVAR_URL, "ukbbgym_clinvar")
    if os.path.exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite", flush=True)
    else:
        c = pd.read_parquet(os.path.join(cache_dir, CLINVAR), columns=KEY + [
            "region", "gene_name", "clinical_significance", "consequence_missense_variant"])
        c = c[c.consequence_missense_variant.astype(bool) & (c.ref.str.len() == 1) & (c.alt.str.len() == 1)]
        print(f"ClinVar table: {len(c):,} missense SNV rows, {c.region.nunique():,} genes", flush=True)
        # the all-missense table (about 80 million rows) is read one row group at a time and cut to the positions
        # of the ClinVar variants before the join
        pos, parts = np.unique(c.pos.to_numpy()), []
        with open_file(get_scallionml_prediction_path("all_missense"), "rb") as f:
            p = pq.ParquetFile(f)
            for i in range(p.metadata.num_row_groups):
                t = p.read_row_group(i, columns=KEY + ["ensg", "scallionML"])
                d = t.filter(pa_isin(t["pos"], pos)).to_pandas()
                parts.append(d.astype({k: str for k in ["chrom", "ref", "alt", "ensg"]}))
                if (i + 1) % 20 == 0:
                    print(f"  row group {i + 1} of {p.metadata.num_row_groups}", flush=True)
        s = pd.concat(parts, ignore_index=True).rename(columns={"ensg": "region"})
        d = c.merge(s, on=KEY + ["region"], how="left")
        assert len(d) == len(c)
        # training genes, as in ukbbgym_scores(): by Ensembl ID of the Genebass table or by symbol
        cf = read_parquet(get_scallionml_prediction_path("genebass_crossfit"), ["ensg", "scallion_gene"])
        train = set(load_training_table(columns=["gene_symbol"]).gene_symbol)
        train_ensg = set(cf.ensg[cf.scallion_gene.isin(train)].dropna())
        al = gene_aliases()
        d["training_gene"] = d.gene_name.map(lambda x: al.get(x, x)).isin(train) | d.region.isin(train_ensg)
        # a variant of another gene that is also a variant of a training gene (overlapping genes)
        tv = pd.concat([s.loc[s.region.isin(train_ensg), KEY], d.loc[d.training_gene, KEY]]).drop_duplicates()
        shared = d[KEY].merge(tv.assign(shared=True), on=KEY, how="left").shared.notna().to_numpy()
        d["training_variant"] = ~d.training_gene & shared
        has = d.scallionML.notna()
        print(f"scored {has.sum():,} of {len(d):,} ({has.mean():.4f}); genes {d.region[has].nunique():,}, of them "
              f"training genes {d.region[has & d.training_gene].nunique():,}; other genes with a variant of a "
              f"training gene {d.region[has & d.training_variant].nunique():,}", flush=True)
        os.makedirs(out_dir, exist_ok=True)
        d.loc[has, KEY + ["region", "scallionML", "training_gene", "training_variant"]].to_parquet(out, index=False)
        print(f"-> {out}", flush=True)
    if upload:
        with open(out, "rb") as f, open_file(raw, "wb") as h:
            h.write(f.read())
        print(f"-> {raw}", flush=True)


# ---------------------------------------------------------------------------
# summary of the per-pair correlations
# ---------------------------------------------------------------------------
def contrast(x, a, b, wt):
    """Mean signed correlation of tool a minus tool b over the pairs (rows of x), paired bootstrap over genes."""
    xa, xb = x[a].to_numpy(), x[b].to_numpy()
    boot = wt @ (xa - xb)
    return {"tool": a, "against": b, "n_pairs": len(x), "mean": xa.mean(), "mean_against": xb.mean(),
            "diff": (xa - xb).mean(), "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5),
            "wilcoxon_p": wilcoxon(xa, xb).pvalue, "share_pairs_higher": (xa > xb).mean()}


def ukbbgym_evaluate(out_dir, overwrite):
    """Per gene set: scallionML against each UKBBGym tool and against the mean rank (our control, marked as such),
    and a leaderboard of UKBBGym's tools with scallionML."""
    out = get_scallionml_results_path("tables", "ukbbgym_within_gene.tsv")
    out_board = get_scallionml_results_path("tables", "ukbbgym_leaderboard.tsv")
    out_pairs = get_scallionml_results_path("tables", "ukbbgym_per_pair.tsv")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite", flush=True)
        return
    c = pd.read_parquet(os.path.join(out_dir, PAIRS))
    g = pd.read_csv(os.path.join(out_dir, GENES), sep="\t")
    assert not c.duplicated(["region", "annotation"]).any(), "more than one trait per gene"
    x = c.pivot(index="region", columns="annotation", values="corr_beta")
    assert x.notna().all().all(), "a pair without every tool"
    g = g.set_index("region").loc[x.index]
    print(f"{len(x)} gene-trait pairs, {x.shape[1]} tools; training genes {g.training_gene.sum()}, never trained "
          f"{g.never_trained.sum()}; in neither set (variants of a training gene) "
          f"{list(g.gene_name[g.shares_training_variants])}", flush=True)
    others = [t for t in x.columns if t not in NEW]
    # gene set -> (pairs, our score for it)
    sets = {"never_trained": (g.never_trained.to_numpy(), "scallionML"),
            "all_crossfit": (np.ones(len(g), bool), "scallionML_crossfit"),
            "training_crossfit": (g.training_gene.to_numpy(), "scallionML_crossfit"),
            "never_trained_crossfit": (g.never_trained.to_numpy(), "scallionML_crossfit")}
    rows, board = [], []
    for name, (k, ours) in sets.items():
        xs = x[k]
        rng = np.random.default_rng(SEED)
        wt = rng.multinomial(len(xs), np.full(len(xs), 1 / len(xs)), size=N_BOOT) / len(xs)
        for b in ["mean_rank"] + others:
            rows.append({"gene_set": name, **contrast(xs, ours, b, wt),
                         "comparator": "UKBBGym tool" if b in others else "control, not in UKBBGym"})
        # leaderboard: UKBBGym's tools and our score only (the mean rank is our control, not a benchmark tool)
        m = xs[others + [ours]].mean().sort_values(ascending=False)
        ci = {t: np.percentile(wt @ xs[t].to_numpy(), [2.5, 97.5]) for t in m.index}
        board += [{"gene_set": name, "n_pairs": len(xs), "rank": i + 1, "tool": t, "ours": t == ours, "mean": v,
                   "ci_lo": ci[t][0], "ci_hi": ci[t][1]} for i, (t, v) in enumerate(m.items())]
    t = pd.DataFrame(rows)
    with open_file(out, "w") as f:
        t.to_csv(f, sep="\t", index=False)
    lb = pd.DataFrame(board)
    with open_file(out_board, "w") as f:
        lb.to_csv(f, sep="\t", index=False)
    # the per-pair correlations with the gene sets (the local copy of the pairs is not kept)
    pp = g[["gene_name", "phenotype", "n_rare_missense", "training_gene", "shares_training_variants", "never_trained",
            "reference_gene"]].join(x)
    with open_file(out_pairs, "w") as f:
        pp.to_csv(f, sep="\t")
    with pd.option_context("display.width", 200, "display.max_rows", 200, "display.float_format", "{:.4f}".format):
        print(t.to_string(index=False))
        print("\nleaderboard (UKBBGym tools and scallionML):")
        print(lb[lb["rank"] <= 6].to_string(index=False))
    print(f"-> {out}\n-> {out_board}\n-> {out_pairs}", flush=True)


# ---------------------------------------------------------------------------
# UKBBGym's two further analyses: structural split and ClinVar
# ---------------------------------------------------------------------------
def ukbbgym_evaluate_domains(out_dir, overwrite):
    """Per structural split, gene set and tool: mean correlation inside and outside the structured region over the
    pairs with both sides for every tool, their difference, and scallionML minus the tool on each side. Columns
    *_own: the benchmark's rule, each tool over its own pairs with both sides, with the difference inside minus
    outside and its interval as in the benchmark's notebook."""
    out = get_scallionml_results_path("tables", "ukbbgym_domains.tsv")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite", flush=True)
        return
    c = pd.read_parquet(os.path.join(out_dir, DOMAINS))
    g = pd.read_csv(os.path.join(out_dir, GENES), sep="\t").set_index("region")
    rows = []
    for dom, cd in c.groupby("domain_type"):
        x = cd.pivot(index="region", columns=["in_domain", "annotation"], values="corr_beta").dropna()
        xin, xout = x[True], x[False]
        gd = g.loc[x.index]
        others = [t for t in xin.columns if t not in NEW]
        # the benchmark's rule: per tool, the pairs with a correlation on both sides
        own = cd.pivot(index=["annotation", "region"], columns="in_domain",
                       values="corr_beta").dropna().reset_index(level="annotation")
        print(f"{dom}: {len(x)} pairs with both sides for every tool; training genes {gd.training_gene.sum()}, "
              f"never trained {gd.never_trained.sum()}", flush=True)
        for name, k, ours in [("never_trained", gd.never_trained.to_numpy(), "scallionML"),
                              ("all_crossfit", np.ones(len(gd), bool), "scallionML_crossfit")]:
            a, b = xin[k], xout[k]
            wt = boot_weights(len(a))
            in_set = g.never_trained if name == "never_trained" else pd.Series(True, index=g.index)
            for t in others + [ours]:
                o = own[(own.annotation == t) & in_set.reindex(own.index).to_numpy()]
                # difference inside minus outside with the notebook's interval, sides taken as independent
                se = np.sqrt((o[True].std() ** 2 + o[False].std() ** 2) / len(o))
                d = o[True].mean() - o[False].mean()
                r = {"domain_type": dom, "gene_set": name, "n_pairs": len(a), "tool": t, "ours": t == ours,
                     "n_pairs_own": len(o), "mean_in_own": o[True].mean(), "mean_out_own": o[False].mean(),
                     "diff_own": d, "diff_own_lo": d - CI_FACTOR * se, "diff_own_hi": d + CI_FACTOR * se}
                for col, v in [("mean_in", a[t]), ("mean_out", b[t]), ("in_minus_out", a[t] - b[t]),
                               ("ours_minus_tool_in", a[ours] - a[t]), ("ours_minus_tool_out", b[ours] - b[t])]:
                    lo, hi = interval(wt, v)
                    r.update({col: v.mean(), f"{col}_lo": lo, f"{col}_hi": hi})
                rows.append(r)
    t = pd.DataFrame(rows)
    t["rank_in"] = t.groupby(["domain_type", "gene_set"]).mean_in.rank(ascending=False).astype(int)
    t["rank_out"] = t.groupby(["domain_type", "gene_set"]).mean_out.rank(ascending=False).astype(int)
    t["rank_in_own"] = t.groupby(["domain_type", "gene_set"]).mean_in_own.rank(ascending=False).astype(int)
    t["rank_out_own"] = t.groupby(["domain_type", "gene_set"]).mean_out_own.rank(ascending=False).astype(int)
    t["rank_diff_own"] = t.groupby(["domain_type", "gene_set"]).diff_own.rank(ascending=False).astype(int)
    with open_file(out, "w") as f:
        t.to_csv(f, sep="\t", index=False)
    show = ["domain_type", "gene_set", "n_pairs", "tool", "mean_in", "rank_in", "mean_out", "rank_out",
            "in_minus_out", "in_minus_out_lo", "in_minus_out_hi", "n_pairs_own", "mean_in_own", "rank_in_own",
            "mean_out_own", "rank_out_own", "diff_own", "diff_own_lo", "diff_own_hi", "rank_diff_own"]
    with pd.option_context("display.width", 260, "display.max_rows", 200, "display.float_format", "{:.4f}".format):
        print(t[(t.rank_in <= 5) | (t.rank_out <= 5) | (t.rank_in_own <= 3) | t.ours][show].sort_values(
            ["domain_type", "gene_set", "rank_in"]).to_string(index=False))
    print(f"-> {out}", flush=True)


def across_tool_spearman(x, y):
    """Spearman correlation of x and y across tools, with the permutation P of the benchmark's ClinVar notebook
    (pairing of the two axes permuted N_PERM times, two-sided, seed 0)."""
    rx, ry = rankdata(x), rankdata(y)
    yc = ry - ry.mean()

    def stat(a, axis=-1):
        ac = a - a.mean(axis=axis, keepdims=True)
        return (ac * yc).sum(axis=axis) / (np.sqrt((ac ** 2).sum(axis=axis)) * np.sqrt((yc ** 2).sum()))

    res = permutation_test((rx,), stat, permutation_type="pairings", alternative="two-sided", vectorized=True,
                           n_resamples=N_PERM, batch=10_000, rng=np.random.default_rng(0))
    return float(stat(rx)), float(res.pvalue)


def ukbbgym_evaluate_clinvar(out_dir, overwrite):
    """Per gene set and tool: mean per-gene ClinVar auROC over the genes with an auROC for every tool, beside the mean
    within-gene correlation of the benchmark; the rank correlation of the two across tools, with its permutation P,
    in a second table."""
    out = get_scallionml_results_path("tables", "ukbbgym_clinvar.tsv")
    out_rho = get_scallionml_results_path("tables", "ukbbgym_clinvar_rho.tsv")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite", flush=True)
        return
    c = pd.read_parquet(os.path.join(out_dir, PAIRS))
    x = c.pivot(index="region", columns="annotation", values="corr_beta")
    g = pd.read_csv(os.path.join(out_dir, GENES), sep="\t").set_index("region").loc[x.index]
    a = pd.read_parquet(os.path.join(out_dir, CLINVAR_AUROC))
    a = a[a.annotation.isin(x.columns)].pivot(index="region", columns="annotation", values="auroc")
    others = [t for t in a.columns if t not in NEW]
    print(f"tools with a ClinVar auROC and a benchmark correlation: {a.shape[1]}; genes with an auROC for every "
          f"UKBBGym tool {a[others].notna().all(axis=1).sum()}, and for scallionML too {a.notna().all(axis=1).sum()}",
          flush=True)
    a = a.dropna()
    sc = pd.read_parquet(os.path.join(out_dir, CLINVAR_SCORES), columns=["region", "training_gene", "training_variant"])
    sc = sc.groupby("region")[["training_gene", "training_variant"]].any().reindex(a.index)
    # never trained: not a training gene and no variant shared with one
    train, never = sc.training_gene.to_numpy(), ~(sc.training_gene | sc.training_variant).to_numpy()
    print(f"ClinVar genes: training {train.sum()}, never trained {never.sum()}; in neither set (variants of a "
          f"training gene) {list(a.index[~train & ~never])}", flush=True)
    rows = []
    # scallionML on ClinVar is the model fitted on all training genes in both gene sets (no cross-fitted score
    # exists outside the Genebass variants); the benchmark correlation of all pairs uses the cross-fitted score
    for name, ka, kx, ours in [("never_trained", never, g.never_trained.to_numpy(), "scallionML"),
                               ("all", np.ones(len(a), bool), np.ones(len(x), bool), "scallionML_crossfit")]:
        aa, xx = a[ka], x[kx]
        wa, wx = boot_weights(len(aa)), boot_weights(len(xx))
        for t in others + ["scallionML"]:
            ty = ours if t == "scallionML" else t
            (alo, ahi), (xlo, xhi) = interval(wa, aa[t]), interval(wx, xx[ty])
            dlo, dhi = interval(wa, aa["scallionML"] - aa[t])
            rows.append({"gene_set": name, "tool": t, "ours": t == "scallionML", "n_genes_clinvar": len(aa),
                         "mean_auroc": aa[t].mean(), "auroc_lo": alo, "auroc_hi": ahi,
                         "ours_minus_tool_auroc": (aa["scallionML"] - aa[t]).mean(), "auroc_diff_lo": dlo,
                         "auroc_diff_hi": dhi, "n_pairs": len(xx), "mean_corr": xx[ty].mean(), "corr_lo": xlo,
                         "corr_hi": xhi})
    t = pd.DataFrame(rows)
    t["rank_auroc"] = t.groupby("gene_set").mean_auroc.rank(ascending=False).astype(int)
    t["rank_corr"] = t.groupby("gene_set").mean_corr.rank(ascending=False).astype(int)
    with open_file(out, "w") as f:
        t.to_csv(f, sep="\t", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200, "display.float_format", "{:.4f}".format):
        print(t.sort_values(["gene_set", "rank_auroc"]).to_string(index=False))
    rho = []
    for name, d in t.groupby("gene_set", sort=False):
        for lab, dd in [("UKBBGym tools", d[~d.ours]), ("with scallionML", d)]:
            r, p = across_tool_spearman(dd.mean_auroc.to_numpy(), dd.mean_corr.to_numpy())
            rho.append({"gene_set": name, "tools": lab, "n_tools": len(dd), "rho": r, "p_perm": p,
                        "n_resamples": N_PERM, "p_floor": 1 / (N_PERM + 1)})
            print(f"{name}, {lab}: rank correlation of mean auROC and mean correlation across {len(dd)} tools "
                  f"{r:.3f} (permutation P = {p:.2g}; asymptotic {spearmanr(dd.mean_auroc, dd.mean_corr).pvalue:.2g})",
                  flush=True)
    with open_file(out_rho, "w") as f:
        pd.DataFrame(rho).to_csv(f, sep="\t", index=False)
    print(f"-> {out}\n-> {out_rho}", flush=True)

##################### PROTEIN LEVELS #####################
# The benchmark of scallionML and the predictors on plasma protein levels (statistics of Hawkes et al. 2025). Its
# reference is the protein score of a missense variant: its effect on the level of the gene's own protein against
# the effect of the gene's pLoF variants, under the Scallion likelihood. The scores are compared by their rank
# correlation with it within each gene.
def read_tsv(path, **kw):
    with open_file(path, "rb") as f:
        return pd.read_csv(f, sep="\t", compression="gzip" if path.endswith(".gz") else None, **kw)


def write_tsv(df, path):
    with open_file(path, "wb" if path.endswith(".gz") else "w") as f:
        df.to_csv(f, sep="\t", index=False, compression="gzip" if path.endswith(".gz") else None)
    print(f"{len(df):,} rows -> {path}", flush=True)


def marker_key(marker):
    """chrom, pos, ref, alt of a markerID chrN:pos_ref/alt."""
    m = marker.str.extract(r"^(chr[^:]+):(\d+)_([^/]+)/(.+)$")
    assert m.notna().all().all(), "markerID not chrN:pos_ref/alt"
    return {"chrom": m[0], "pos": m[1].astype(int), "ref": m[2], "alt": m[3]}


# ---------------------------------------------------------------------------
# The reference of the benchmark: the protein score
# ---------------------------------------------------------------------------
def score_pair(gene, protein, d, build_plof_reference, compute_scallion_scores):
    """pLoF reference and five log-likelihoods of every missense and synonymous variant of one gene on its own
    protein (synonymous: the control)."""
    plof = d[d.annotation == "pLoF"].assign(key=protein)
    ref, _ = build_plof_reference(plof[["markerID", "key", "BETA", "SE", "AC", "AF"]], [protein], MAX_REF_MAF)
    r = ref.iloc[0]
    row = {"gene": gene, "protein": protein, "BETA_meta": r.BETA_meta, "SE_meta": r.SE_meta,
           "n_plof_used": int(r.n_variants), "n_plof_all": int(r.n_variants_all), "top_weight_share": r.top_weight_share}
    mis = d[d.annotation.isin(["missense", "synonymous"])].drop_duplicates("markerID")
    row["n_missense"] = int((mis.annotation == "missense").sum())
    if not np.isfinite(r.BETA_meta) or mis.empty:
        return row, None
    betas = mis.set_index("markerID")[["BETA"]].rename(columns={"BETA": protein})
    ses = mis.set_index("markerID")[["SE"]].rename(columns={"SE": protein})
    sc = compute_scallion_scores(gene=gene, beta_lof=np.array([r.BETA_meta]), se_lof=np.array([r.SE_meta]),
                                 P=np.ones((1, 1)), missense_betas=betas, missense_ses=ses, min_traits=1)
    sc = sc.rename(columns={"gene_symbol": "gene"}).assign(protein=protein)
    sc = sc.merge(mis[["markerID", "annotation", "BETA", "SE", "AC", "AF", "AM"]], on="markerID", how="left")
    return row, sc


def protein_likelihoods(overwrite):
    """pLoF reference of each gene on its own protein and the five class log-likelihoods of its variants."""
    out = get_protein_benchmark_path("scores")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite to score again.")
        return
    # imported here: run_scallion.py imports hail, which the other steps of this script do not need
    from scallion.run_scallion import build_plof_reference, compute_scallion_scores
    d = read_tsv(get_processed_path("hawkes_cis_variants"))
    print(f"{len(d):,} rows, {d.gene.nunique():,} genes, {d.protein.nunique():,} proteins", flush=True)
    refs, scores = [], []
    for i, ((gene, protein), g) in enumerate(d.groupby(["gene", "protein"], sort=True)):
        row, sc = score_pair(gene, protein, g, build_plof_reference, compute_scallion_scores)
        refs.append(row)
        if sc is not None:
            scores.append(sc)
        if i % 500 == 0:
            print(f"  {i:,} pairs", flush=True)
    refs = pd.DataFrame(refs)
    refs["z"] = refs.BETA_meta / refs.SE_meta
    write_tsv(refs, get_protein_benchmark_path("references"))
    write_tsv(pd.concat(scores, ignore_index=True), out)
    print(f"pairs {len(refs):,}, with a reference {int(refs.z.notna().sum()):,}", flush=True)


def protein_score(overwrite):
    """The protein score: genes whose pLoF reference lowers the protein (Bonferroni over the genes with a
    reference), one protein per gene, the QC and the empirical-Bayes prior of Scallion fitted on these variants.
    Synonymous variants are scored under the same prior as a control."""
    protein_likelihoods(overwrite)
    out = get_protein_benchmark_path("scores_qc")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite to build again.")
        return
    refs = read_tsv(get_protein_benchmark_path("references"))
    sc = read_tsv(get_protein_benchmark_path("scores"))

    # pLoF reference significant over the genes with a reference; one protein per gene
    has = refs[refs.z.notna()].copy()
    z_bonf = norm.isf(ANCHOR_ALPHA / 2 / len(has))
    has["anchored"] = has.z.abs() >= z_bonf
    print(f"gene x protein pairs {len(refs)}, with a pLoF reference {len(has)} ({has.gene.nunique()} genes); "
          f"|z| >= {z_bonf:.2f}: negative {int((has.anchored & (has.z < 0)).sum())}, "
          f"positive {int((has.anchored & (has.z > 0)).sum())}", flush=True)
    chosen = (has[has.anchored].sort_values("z", key=np.abs, ascending=False).drop_duplicates("gene"))
    raised = sorted(chosen.loc[chosen.z > 0, "gene"])
    print(f"pLoF reference raises the protein (left out): {raised}", flush=True)
    chosen = chosen[chosen.z < 0]

    # QC and empirical-Bayes prior, as for Scallion
    s = sc.merge(chosen[["gene", "protein", "BETA_meta", "SE_meta", "z"]], on=["gene", "protein"], how="inner")
    s = apply_scallion_qc(s, fit_alpha=FIT_ALPHA, max_rel_jitter_thresh=MAX_REL_JITTER)
    print(f"genes kept {chosen.gene.nunique()}: rows {len(s)}, scored {int(s.qc_scored.sum())}, "
          f"poor fit {int((s.qc_scored & ~s.qc_fit_pass).sum())}, pass {int(s.qc_pass.sum())}", flush=True)
    s = s[s.qc_pass & s[LOGPDF_COLS].notna().all(axis=1)].reset_index(drop=True)
    syn = s[s.annotation == "synonymous"].reset_index(drop=True)
    s = s[s.annotation == "missense"].reset_index(drop=True)
    w_eb = fit_eb(s[LOGPDF_COLS].to_numpy(float))
    print("EB prior (delta = +1, +0.5, 0, -0.5, -1):", np.round(w_eb, 4).tolist(), flush=True)
    for d in (s, syn):
        L = d[LOGPDF_COLS].to_numpy(float)
        d["lr_spread"] = L.max(1) - L.min(1)
        d["hq"] = d.lr_spread >= HQ_LR_SPREAD
    s, syn = add_scores(s, w_eb, "_eb"), add_scores(syn, w_eb, "_eb")
    for d in (s, syn):
        d["rare"] = np.minimum(d.AF, 1 - d.AF) < 0.01
    print(f"protein score: {len(s)} missense variants ({int(s.rare.sum())} rare) in {s.gene.nunique()} genes; "
          f"informative (lr_spread >= {HQ_LR_SPREAD}) {int(s.hq.sum())}; synonymous {len(syn)}", flush=True)
    write_tsv(syn, get_protein_benchmark_path("synonymous_qc"))
    write_tsv(s, out)
    summary = {"z_anchor": float(z_bonf), "pairs": int(len(refs)), "pairs_with_reference": int(len(has)),
               "genes_with_reference": int(has.gene.nunique()), "genes_anchored_negative": int(chosen.gene.nunique()),
               "genes_anchored_positive": raised, "n_variants": int(len(s)), "n_rare": int(s.rare.sum()),
               "n_informative": int(s.hq.sum()), "eb_prior": w_eb.tolist(), "delta_order": list(DELTA)}
    with open_file(get_protein_benchmark_path("summary"), "w") as f:
        json.dump(summary, f, indent=2)


# ---------------------------------------------------------------------------
# Protein score with the predictors and the cross-fitted scallionML
# ---------------------------------------------------------------------------
def crossfit_scores(genes):
    """Cross-fitted scallionML of the Genebass missense variants of genes."""
    path = get_scallionml_prediction_path("genebass_crossfit")
    with open_file(path, "rb") as f:
        t = pq.read_table(f, columns=KEY + ["gene", "scallionML"])
    return t.filter(pa_isin(t["gene"], np.array(sorted(genes), dtype=object))).to_pandas()


def protein_predictors():
    """Missense variants of the protein score with the 16 predictors, their mean rank within the gene (missing
    predictors skipped) and the cross-fitted scallionML; and the genes used to train scallionML."""
    p = read_tsv(get_protein_benchmark_path("scores_qc"), usecols=["markerID", "gene"])
    p = p.assign(**marker_key(p.markerID))
    genes = set(p.gene)
    v = []
    with open_file(get_processed_path("genebass_vsm"), "rb") as f:
        for c in pd.read_csv(f, sep="\t", compression="gzip", usecols=KEY + ["gene"] + FEATURES, chunksize=500_000):
            v.append(c[c.gene.isin(genes)])
    v = pd.concat(v, ignore_index=True).drop_duplicates(KEY + ["gene"])
    pr = p.merge(v, on=KEY + ["gene"], how="inner")
    print(f"protein score: {len(p):,} variants, {len(pr):,} with Genebass predictors, {pr.gene.nunique()} genes",
          flush=True)
    pr = pr.merge(crossfit_scores(genes), on=KEY + ["gene"], how="inner", validate="one_to_one")
    pr["rank_mean"] = pr.groupby("gene")[FEATURES].rank(pct=True).mean(axis=1)
    trained = set(load_training_table(columns=["gene_symbol"]).gene_symbol)
    al = gene_aliases()
    trained |= {al.get(g, g) for g in trained}
    print(f"with a cross-fitted scallionML: {len(pr):,} variants, {pr.gene.nunique()} genes; in genes used to train "
          f"the model {pr.gene.isin(trained).sum():,} variants, {pr[pr.gene.isin(trained)].gene.nunique()} genes",
          flush=True)
    return pr[KEY + ["gene", "scallionML", "rank_mean"] + FEATURES], trained


def within_gene_rho(d, cols):
    """Spearman of each column with the protein score inside each gene with >= PROTEIN_MIN_N variants."""
    out = {}
    for g, x in d.groupby("gene"):
        if len(x) >= PROTEIN_MIN_N and x[SCORE].nunique() > 1:
            out[g] = x[cols].corrwith(x[SCORE], method="spearman")
    return pd.DataFrame(out).T


# ---------------------------------------------------------------------------
# scallionML against each predictor
# ---------------------------------------------------------------------------
def protein_validate(overwrite):
    """Mean within-gene Spearman of the protein score with the cross-fitted scallionML, each predictor and their
    mean rank (all oriented higher = more damaging), in the genes never used to train scallionML and in all genes
    with a protein score. Interval of scallionML - each score over N_BOOT gene bootstraps (the same draws for all)."""
    out = get_scallionml_results_path("tables", "protein_validation.tsv")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite to build again.")
        return
    pr, trained = protein_predictors()
    q = read_tsv(get_protein_benchmark_path("scores_qc"), usecols=["markerID", "gene", "hq", SCORE])
    pr = q.assign(**marker_key(q.markerID)).merge(pr, on=KEY + ["gene"], how="inner")
    cols = ["scallionML"] + FEATURES + ["rank_mean"]
    rng = np.random.default_rng(PROTEIN_SEED)
    rows = []
    for gset, sub in [("never_trained", pr[~pr.gene.isin(trained)]), ("all", pr)]:
        for vset, x in [("all", sub), ("informative", sub[sub.hq])]:
            r = within_gene_rho(x, cols)
            idx = [rng.integers(0, len(r), len(r)) for _ in range(N_BOOT)]   # same gene draws for every score
            print(f"\n{gset} genes, {vset} variants: {len(r)} genes with >= {PROTEIN_MIN_N} variants, "
                  f"{int(x.gene.isin(r.index).sum()):,} variants")
            m = r.mean().sort_values(ascending=False)
            se = r.std() / np.sqrt(r.notna().sum())
            print(f"  {'score':12s} {'rho':>6s} {'SE':>6s}   scallionML - score [95% interval], "
                  f"genes where scallionML is higher")
            for c in m.index:
                diff = (r.scallionML - r[c]).to_numpy()
                boot = [np.nanmean(diff[i]) for i in idx]
                lo, hi = np.percentile(boot, [2.5, 97.5])
                print(f"  {c:12s} {m[c]:.4f} {se[c]:.4f}   {np.nanmean(diff):+.4f} [{lo:+.4f}, {hi:+.4f}] "
                      f"{np.mean(diff > 0):.1%}")
                rows.append(dict(genes=gset, variants=vset, predictor=c, rho=m[c], se=se[c], n_genes=len(r),
                                 n_variants=int(x.gene.isin(r.index).sum()), diff_sml=np.nanmean(diff), diff_lo=lo,
                                 diff_hi=hi, frac_sml_higher=np.mean(diff > 0)))
    write_tsv(pd.DataFrame(rows), out)


# ---------------------------------------------------------------------------
# Sensitivity: inflated standard errors, strong common variants, artefact genes
# ---------------------------------------------------------------------------
def se_inflation():
    """Robust SD of BETA / SE over the rare synonymous variants of the genes with a protein score (1 when the SE is
    calibrated)."""
    syn = read_tsv(get_protein_benchmark_path("synonymous_qc"))
    z = (syn.BETA / syn.SE)[syn.rare].to_numpy()
    k = 1.4826 * np.median(np.abs(z - np.median(z)))
    print(f"rare synonymous variants {len(z):,}: SD of z {z.std():.3f}, robust SD {k:.3f}, "
          f"|z| > 1.96 {np.mean(np.abs(z) > 1.96):.3f}")
    return float(k)


def class_loglik(x, k):
    """Five class log-likelihoods of the own-protein effect, N(b; delta gamma, (k s)^2 + delta^2 (k s_gamma)^2)."""
    d = np.array(DELTA)[None, :]
    v = (k * x.SE.to_numpy()[:, None]) ** 2 + d ** 2 * (k * x.SE_meta.to_numpy()[:, None]) ** 2
    r = x.BETA.to_numpy()[:, None] - d * x.BETA_meta.to_numpy()[:, None]
    return -0.5 * (np.log(2 * np.pi * v) + r ** 2 / v)


def rescore(p, k):
    """The protein score rebuilt with every SE multiplied by k (same variants; EB prior fitted again)."""
    L = class_loglik(p, k)
    if k == 1.0:
        diff = np.abs(L - p[LOGPDF_COLS].to_numpy(float)).max()
        print(f"stored class log-likelihoods reproduced: max |difference| {diff:.2e}")
        assert diff < 1e-6
    x = p.copy()
    x[LOGPDF_COLS] = L
    w = fit_eb(L)
    x["hq"] = (L.max(1) - L.min(1)) >= HQ_LR_SPREAD
    x = add_scores(x, w, "_eb")
    print(f"SE x {k:.2f}: EB prior {np.round(w, 4).tolist()}; informative {int(x.hq.sum()):,} of {len(x):,}; "
          f"LoF-like (>= 0.5) {int((x[SCORE] >= 0.5).sum()):,}; Spearman with the stored score "
          f"{x[SCORE].corr(p[SCORE], method='spearman'):.3f}")
    return x


def protein_sensitivity(overwrite):
    """scallionML against AlphaMissense and the mean rank in the genes never used to train the model, with the
    protein score as stored and with every SE inflated by the synonymous factor; over all those genes, the genes
    whose protein has no strong common variant, and without the artefact genes."""
    out = get_scallionml_results_path("tables", "protein_sensitivity.tsv")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite to build again.")
        return
    p = read_tsv(get_protein_benchmark_path("scores_qc"))
    p = p[p.annotation == "missense"].reset_index(drop=True)
    k = se_inflation()
    scores = {"stored": rescore(p, 1.0), "inflated": rescore(p, k)}
    lead = read_tsv(get_processed_path("hawkes_lead_common")).set_index("protein").lead_LOG10P
    low = set(p.gene[p.protein.map(lead).fillna(0) < LEAD_MAX])
    print(f"genes {p.gene.nunique()}; lead common LOG10P < {LEAD_MAX:g}: {len(low)}")
    pr, trained = protein_predictors()
    cols = ["scallionML", "AM", "rank_mean"]

    rows = []
    for lab, x in scores.items():
        x = x.assign(**marker_key(x.markerID))[KEY + ["gene", "hq", SCORE]]
        x = x.merge(pr, on=KEY + ["gene"], how="inner")
        x = x[~x.gene.isin(trained)]
        sets = {"all": x, "lead_low": x[x.gene.isin(low)], "no_artefact": x[~x.gene.isin(ARTEFACT_GENES)],
                "lead_low_no_artefact": x[x.gene.isin(low) & ~x.gene.isin(ARTEFACT_GENES)]}
        for gset, sub in sets.items():
            for vset, y in [("all", sub), ("informative", sub[sub.hq])]:
                r = within_gene_rho(y, cols)
                rng = np.random.default_rng(PROTEIN_SEED)
                idx = [rng.integers(0, len(r), len(r)) for _ in range(N_BOOT)]
                row = dict(label=lab, se_factor=1.0 if lab == "stored" else k, genes=gset, variants=vset,
                           n_genes=len(r), n_variants=int(y.gene.isin(r.index).sum()))
                for c in cols:
                    row[f"rho_{c}"] = r[c].mean()
                for c in ["AM", "rank_mean"]:
                    diff = (r.scallionML - r[c]).to_numpy()
                    boot = [np.nanmean(diff[i]) for i in idx]
                    row[f"diff_{c}"] = np.nanmean(diff)
                    row[f"diff_{c}_lo"], row[f"diff_{c}_hi"] = np.percentile(boot, [2.5, 97.5])
                rows.append(row)
    t = pd.DataFrame(rows)
    print(t.round(4).to_string(index=False))
    write_tsv(t, out)


# ---------------------------------------------------------------------------
# Residue groups: part of the chain, burial and order of the residue
# ---------------------------------------------------------------------------
def protein_residues():
    """UniProt residue of each variant of the genes with a protein score (the accession AlphaMissense scored)."""
    q = read_tsv(get_protein_benchmark_path("scores_qc"), usecols=["markerID", "gene"])
    b = read_parquet(get_processed_path("protein_bridge"), columns=KEY + ["gene", "uniprot_id", "wt", "prot_pos", "mt"])
    b = b[b.gene.isin(set(q.gene))].copy()
    b["markerID"] = b.chrom + ":" + b.pos.astype(str) + "_" + b.ref + "/" + b.alt
    return b


def get_url(url, tries=6):
    """GET as text, with a growing pause when the server answers 429."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read().decode()
        except urllib.error.HTTPError as e:
            if e.code != 429 or k == tries - 1:
                raise
            time.sleep(float(e.headers.get("Retry-After", 5 * (k + 1))))


def protein_structures(cache_dir, overwrite):
    """AlphaFold model (latest version, first fragment) and UniProt entry of each gene with a protein score, into
    cache_dir/{alphafold,uniprot}."""
    ids = sorted(protein_residues().uniprot_id.unique())
    os.makedirs(os.path.join(cache_dir, "alphafold"), exist_ok=True)
    os.makedirs(os.path.join(cache_dir, "uniprot"), exist_ok=True)
    miss = []
    for i, u in enumerate(ids):
        pdb, uni = os.path.join(cache_dir, "alphafold", f"{u}.pdb"), os.path.join(cache_dir, "uniprot", f"{u}.json")
        try:
            if overwrite or not os.path.exists(pdb):
                txt = get_url(json.loads(get_url(ALPHAFOLD_API.format(u)))[0]["pdbUrl"])
                with open(pdb, "w") as f:
                    f.write(txt)
            if overwrite or not os.path.exists(uni):
                txt = get_url(UNIPROT_API.format(u))
                with open(uni, "w") as f:
                    f.write(txt)
        except Exception as e:
            miss.append(u)
            print(f"  {u}: {type(e).__name__} {e}", flush=True)
        if i % 50 == 0:
            print(f"  {i:,} of {len(ids):,}", flush=True)
        time.sleep(0.2)
    print(f"proteins {len(ids):,}; not fetched {len(miss)}: {miss}")


def read_structure(cache_dir, u):
    """Per residue of an AlphaFold model: amino acid, pLDDT and the number of residues within RADIUS (burial)."""
    three = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
             "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
             "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
    path = os.path.join(cache_dir, "alphafold", f"{u}.pdb")
    if not os.path.exists(path):
        return None
    ca, cb = {}, {}
    for line in open(path):
        if not line.startswith("ATOM"):
            continue
        atom, res, pos = line[12:16].strip(), line[17:20], int(line[22:26])
        if atom not in ("CA", "CB"):
            continue
        xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        (ca if atom == "CA" else cb)[pos] = (xyz, three.get(res, "X"), float(line[60:66]))
    pos = sorted(ca)
    xyz = np.array([(cb.get(p) or ca[p])[0] for p in pos])
    d = np.sqrt(((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(-1))
    return pd.DataFrame({"uniprot_id": u, "prot_pos": pos, "af_aa": [ca[p][1] for p in pos],
                         "plddt": [ca[p][2] for p in pos], "neighbours": (d < RADIUS).sum(1) - 1})


def read_regions(cache_dir, u):
    """Per residue of a UniProt entry: the part of the chain it is in. Signal and transit peptides are cleaved,
    transmembrane and cytoplasmic residues are not in the circulating form of a membrane protein."""
    path = os.path.join(cache_dir, "uniprot", f"{u}.json")
    if not os.path.exists(path):
        return None
    e = json.load(open(path))
    n = e["sequence"]["length"]
    region = np.array(["mature"] * n, dtype=object)
    glyco = np.zeros(n, dtype=bool)
    order = ["Propeptide", "Topological domain", "Transmembrane", "Intramembrane", "Signal", "Transit peptide"]
    feats = sorted([f for f in e.get("features", []) if f["type"] in order], key=lambda f: order.index(f["type"]))
    for f in feats:
        a, z = f["location"]["start"].get("value"), f["location"]["end"].get("value")
        if a is None or z is None:
            continue
        if f["type"] in CLEAVED:
            lab = "signal"
        elif f["type"] == "Propeptide":
            lab = "propeptide"
        elif f["type"] in ("Transmembrane", "Intramembrane"):
            lab = "membrane"
        else:
            lab = "cytoplasmic" if "ytoplasmic" in f.get("description", "") else "mature"
        region[a - 1:z] = lab
    for f in e.get("features", []):
        if f["type"] == "Glycosylation":
            a = f["location"]["start"].get("value")
            if a:
                glyco[max(0, a - 3):a + 2] = True          # within two residues of a glycosylation site
    has_tm = bool((region == "membrane").any())
    return pd.DataFrame({"uniprot_id": u, "prot_pos": np.arange(1, n + 1), "region": region,
                         "near_glyco": glyco, "has_tm": has_tm, "length": n})


def residue_table(cache_dir):
    """Missense variants of the protein score with their residue, burial, pLDDT, part of the chain and the
    cross-fitted scallionML; synonymous variants of the same genes are appended as the control."""
    cols = ["markerID", "gene", "annotation", "BETA", "SE", "AC", "AF", "AM", "BETA_meta", "SE_meta", "rare", "hq",
            SCORE, LOF_LIKE]
    q = read_tsv(get_protein_benchmark_path("scores_qc"), usecols=cols)
    syn = read_tsv(get_protein_benchmark_path("synonymous_qc"), usecols=cols)
    b = protein_residues().drop_duplicates(["markerID", "gene"])
    x = q.merge(b[["markerID", "gene", "uniprot_id", "wt", "prot_pos", "mt"] + KEY], on=["markerID", "gene"], how="left")
    print(f"missense {len(x):,}; with a UniProt residue {x.prot_pos.notna().sum():,}")

    ids = sorted(x.uniprot_id.dropna().unique())
    st = pd.concat([s for s in (read_structure(cache_dir, u) for u in ids) if s is not None])
    rg = pd.concat([r for r in (read_regions(cache_dir, u) for u in ids) if r is not None])
    x = x.merge(st, on=["uniprot_id", "prot_pos"], how="left").merge(rg, on=["uniprot_id", "prot_pos"], how="left")
    ok = x.af_aa.notna()
    print(f"residue in the AlphaFold model {ok.sum():,} ({ok.mean():.1%}); reference amino acid agrees "
          f"{(x.af_aa[ok] == x.wt[ok]).mean():.2%}; with a UniProt region {x.region.notna().sum():,}")
    x.loc[ok & (x.af_aa != x.wt), ["plddt", "neighbours"]] = np.nan

    x = x.merge(crossfit_scores(set(x.gene)), on=KEY + ["gene"], how="left")
    print(f"with a cross-fitted scallionML {x.scallionML.notna().sum():,}")
    return pd.concat([x, syn], ignore_index=True)


def boot_diff(a, b, ga, gb):
    """Difference of two shares with a gene bootstrap (genes drawn jointly for both groups)."""
    rng = np.random.default_rng(RESIDUE_SEED)
    d = pd.concat([pd.DataFrame({"g": ga, "y": a, "k": 0}), pd.DataFrame({"g": gb, "y": b, "k": 1})])
    s = d.groupby(["g", "k"]).y.agg(["sum", "size"]).unstack(fill_value=0)
    m = s.to_numpy(float)                                     # columns: sum0, sum1, n0, n1
    est = m[:, 1].sum() / m[:, 3].sum() - m[:, 0].sum() / m[:, 2].sum()
    bs = []
    for _ in range(N_BOOT):
        w = m[rng.integers(0, len(m), len(m))].sum(0)
        if w[2] > 0 and w[3] > 0:
            bs.append(w[1] / w[3] - w[0] / w[2])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, lo, hi


def within_gene_rank_corr(x, a):
    """Mean over genes (>= PROTEIN_MIN_N variants, at least 3 values of each) of the within-gene Spearman of the
    protein score with column a, and the number of genes."""
    v = []
    for _, d in x.groupby("gene"):
        d = d[[SCORE, a]].dropna()
        if len(d) < PROTEIN_MIN_N or d[a].nunique() < 3 or d[SCORE].nunique() < 3:
            continue
        r = d.rank()
        if r[SCORE].std() > 0 and r[a].std() > 0:
            v.append(np.corrcoef(r[SCORE], r[a])[0, 1])
    return float(np.mean(v)), len(v)


def protein_residue_groups(cache_dir, overwrite):
    """Does an effect on antibody binding, not on the protein, blur the comparison? Rare missense variants by the
    part of the chain, burial and order of their residue: share of LoF-like benign variants in the mature chain
    against residues the circulating protein does not carry, and scallionML against AlphaMissense in each group."""
    out = get_scallionml_results_path("tables", "protein_residue_groups.json")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite to build again.")
        return
    x = residue_table(cache_dir)
    write_tsv(x, get_scallionml_results_path("tables", "protein_residue_variants.tsv.gz"))
    x["lof_like"] = x[LOF_LIKE] > 0.5
    syn = x[(x.annotation == "synonymous") & x.rare]
    m = x[(x.annotation == "missense") & x.rare & x.region.notna()].copy()
    m["am_class"] = np.where(m.AM >= AM_PATH, "pathogenic", np.where(m.AM < AM_BENIGN, "benign", "ambiguous"))
    m.loc[m.AM.isna(), "am_class"] = "none"
    m["hidden"] = m.region.isin(["signal", "membrane", "cytoplasmic"])
    ben = m[m.am_class == "benign"]
    res = {"floor_synonymous": float(syn.lof_like.mean()), "n_synonymous": int(len(syn)), "n_missense": int(len(m)),
           "n_benign": int(len(ben))}
    print(f"rare synonymous: LoF-like {syn.lof_like.mean():.1%} of {len(syn):,} (the floor: haplotype, noise)")
    print(f"rare missense with a region: {len(m):,} in {m.gene.nunique()} genes; AlphaMissense benign {len(ben):,}")

    # residues that the circulating protein does not carry cannot bind the antibody
    vis, hid = ben[~ben.hidden & (ben.region == "mature")], ben[ben.hidden]
    est, lo, hi = boot_diff(hid.lof_like, vis.lof_like, hid.gene, vis.gene)
    print(f"benign, LoF-like: mature {vis.lof_like.mean():.1%} of {len(vis):,}; hidden {hid.lof_like.mean():.1%} of "
          f"{len(hid):,}; mature - hidden {est:+.1%} [{lo:+.1%}, {hi:+.1%}] (gene bootstrap)")
    res["benign_mature"], res["benign_hidden"] = float(vis.lof_like.mean()), float(hid.lof_like.mean())
    res["mature_minus_hidden"] = [est, lo, hi]

    # scallionML against AlphaMissense by where the residue is (burial: tertiles of the neighbour count over the
    # mature residues; ordered: pLDDT >= 70)
    mat = m[(m.region == "mature") & m.neighbours.notna()].copy()
    mat["burial"] = pd.qcut(mat.neighbours, 3, labels=["exposed", "middle", "buried"])
    mat["order"] = np.where(mat.plddt >= 70, "ordered", "disordered")
    sets = [("all rare missense", m), ("mature", m[m.region == "mature"]), ("hidden", m[m.hidden]),
            ("mature exposed", mat[mat.burial == "exposed"]), ("mature middle", mat[mat.burial == "middle"]),
            ("mature buried", mat[mat.burial == "buried"]),
            ("mature ordered", mat[mat.order == "ordered"]), ("mature disordered", mat[mat.order == "disordered"])]
    for lab, d in sets:
        d = d.dropna(subset=["scallionML", "AM"])
        rs, n = within_gene_rank_corr(d, "scallionML")
        ra, _ = within_gene_rank_corr(d, "AM")
        # paired difference over genes
        diffs = []
        for _, dd in d.groupby("gene"):
            if len(dd) >= PROTEIN_MIN_N and dd[SCORE].nunique() >= 3:
                r = dd[[SCORE, "scallionML", "AM"]].rank()
                diffs.append(np.corrcoef(r[SCORE], r.scallionML)[0, 1] - np.corrcoef(r[SCORE], r.AM)[0, 1])
        diffs = np.array(diffs)
        rng = np.random.default_rng(RESIDUE_SEED)
        bs = [np.nanmean(diffs[rng.integers(0, len(diffs), len(diffs))]) for _ in range(N_BOOT)]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        print(f"  {lab:18s} variants {len(d):5,} genes {n:3d}  scallionML {rs:.3f}  AM {ra:.3f}  "
              f"difference {np.nanmean(diffs):+.3f} [{lo:+.3f}, {hi:+.3f}]")
        res[f"rho_{lab}"] = {"scallionML": rs, "AM": ra, "diff": [float(np.nanmean(diffs)), lo, hi], "genes": n}
    with open_file(out, "w") as f:
        json.dump(res, f, indent=2, default=float)
    print(f"-> {out}")


def main(args):
    if args.ukbbgym_download:
        ukbbgym_download(args.cache_dir, args.upload, args.overwrite)
    if args.ukbbgym_scores:
        ukbbgym_scores(args.cache_dir, args.out_dir, args.upload, args.overwrite)
    if args.ukbbgym_clinvar_scores:
        ukbbgym_clinvar_scores(args.cache_dir, args.out_dir, args.upload, args.overwrite)
    if args.ukbbgym_evaluate:
        ukbbgym_evaluate(args.out_dir, args.overwrite)
    if args.ukbbgym_evaluate_domains:
        ukbbgym_evaluate_domains(args.out_dir, args.overwrite)
    if args.ukbbgym_evaluate_clinvar:
        ukbbgym_evaluate_clinvar(args.out_dir, args.overwrite)
    if args.protein_score:
        protein_score(args.overwrite)
    if args.protein_validate:
        protein_validate(args.overwrite)
    if args.protein_sensitivity:
        protein_sensitivity(args.overwrite)
    if args.protein_structures:
        protein_structures(args.structure_dir, args.overwrite)
    if args.protein_residue_groups:
        protein_residue_groups(args.structure_dir, args.overwrite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmarks of scallionML on outside data. UKBBGym (Genebass setup): the correlations themselves "
                    "are computed by UKBBGym's code (ukbbgym_correlations.py, run in its environment). Protein "
                    "levels (Hawkes et al. 2025): rank correlation within genes with the effect of each missense "
                    "variant on the plasma level of the gene's own protein.")
    parser.add_argument("--ukbbgym-download", action="store_true", help="UKBBGym master table at the pinned revision")
    parser.add_argument("--ukbbgym-scores", action="store_true", help="Score file for UKBBGym and the gene sets")
    parser.add_argument("--ukbbgym-clinvar-scores", action="store_true",
                        help="UKBBGym ClinVar table at the pinned revision and scallionML for its missense SNVs")
    parser.add_argument("--ukbbgym-evaluate", action="store_true",
                        help="Summary table from the per-pair correlations")
    parser.add_argument("--ukbbgym-evaluate-domains", action="store_true",
                        help="Summary of the correlations inside and outside structured regions")
    parser.add_argument("--ukbbgym-evaluate-clinvar", action="store_true",
                        help="Per-gene ClinVar auROC beside the benchmark correlation, per tool")
    parser.add_argument("--protein-score", action="store_true",
                        help="Reference of the protein-level benchmark: effect of each missense variant on the "
                             "gene's own protein against its pLoF reference (needs hail installed)")
    parser.add_argument("--protein-validate", action="store_true",
                        help="Within-gene correlation of the protein score with scallionML, each predictor and "
                             "their mean rank")
    parser.add_argument("--protein-sensitivity", action="store_true",
                        help="scallionML against AlphaMissense under inflated standard errors, without strong common "
                             "variants and without the artefact genes")
    parser.add_argument("--protein-structures", action="store_true",
                        help="AlphaFold model and UniProt entry of each gene with a protein score, into "
                             "--structure-dir")
    parser.add_argument("--protein-residue-groups", action="store_true",
                        help="scallionML against AlphaMissense by part of the chain, burial and order of the residue")
    parser.add_argument("--structure-dir", default="data/protein_structures",
                        help="Local folder of the AlphaFold models and UniProt entries")
    parser.add_argument("--cache-dir", default="data/ukbbgym", help="Local folder of the master table")
    parser.add_argument("--out-dir", default="data/ukbbgym", help="Local folder of the score file and gene sets")
    parser.add_argument("--upload", action="store_true",
                        help="With --ukbbgym-download / --ukbbgym-scores / --ukbbgym-clinvar-scores: copy the table / "
                             "the score files and gene sets to the bucket")
    parser.add_argument("--overwrite", action="store_true")
    main(parser.parse_args())
