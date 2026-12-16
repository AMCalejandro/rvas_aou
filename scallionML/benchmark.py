import argparse
import hashlib
import os
import urllib.request

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import permutation_test, rankdata, spearmanr, wilcoxon

from scallionML.predict import gene_aliases
from utils.io import open_file, path_exists
from utils.resources import (UKBBGYM_CLINVAR_URL, UKBBGYM_MASTER_URL, UKBBGYM_REVISION, get_external_path,
                             get_scallionml_prediction_path, get_scallionml_results_path)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmarks of scallionML on outside data. UKBBGym (Genebass setup): the correlations themselves "
                    "are computed by UKBBGym's code (ukbbgym_correlations.py, run in its environment).")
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
    parser.add_argument("--cache-dir", default="data/ukbbgym", help="Local folder of the master table")
    parser.add_argument("--out-dir", default="data/ukbbgym", help="Local folder of the score file and gene sets")
    parser.add_argument("--upload", action="store_true",
                        help="With --ukbbgym-download / --ukbbgym-scores / --ukbbgym-clinvar-scores: copy the table / "
                             "the score files and gene sets to the bucket")
    parser.add_argument("--overwrite", action="store_true")
    main(parser.parse_args())
