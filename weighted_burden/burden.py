import argparse

import hail as hl

from utils.resources import (
    GENEBASS_GENE_MT,
    GENEBASS_VARIANT_MT,
    REQUESTER_PAYS_PROJECT,
    ROOT,
    TMP_BUCKET,
    get_weighted_burden_run_path,
    get_weighted_burden_weights_path,
)

AC_MAX = 100                     # variants with 1 <= AC <= 100 enter a test
MIN_CASES = 200                  # binary traits: icd10 and categorical, both sexes, at least 200 cases
E_MIN = 5.0                      # binary pairs exported: at least 5 expected case alleles (pi x sum AC, unweighted)
TEST_PHENO = "50"                # --test, quantitative: standing height
N_TEST_BIN = 8                   # --test, binary: chr22, the first 8 traits, no filter on expected case alleles
BASELINE = "genebass_baseline"   # weight 1 for every variant: the unweighted test
N_VAR = [BASELINE, "AM__pg", "AM_noimp__pg", "scallionML__pg"]   # variants with a defined weight, per gene
PHENO_KEY = ["trait_type", "phenocode", "pheno_sex", "coding", "modifier"]


def init_hail():
    hl.init(app_name="weighted burden", idempotent=True, tmp_dir=f"{TMP_BUCKET}/weighted_burden",
            default_reference="GRCh38", gcs_requester_pays_configuration=REQUESTER_PAYS_PROJECT)


def is_mask(w):
    return w.split("__")[-1][:2] in ("pt", "gt")


def binary_traits(m):
    return m.filter_cols(hl.literal(["icd10", "categorical"]).contains(m.trait_type) &
                         (m.pheno_sex == "both_sexes") & (m.n_cases >= MIN_CASES))


def trait_id(m):
    return hl.delimit([m.trait_type, m.phenocode, m.pheno_sex, m.coding, m.modifier], "|")


def write_parquet(ht, path, n=None):
    df = ht.to_spark()
    (df.coalesce(n) if n else df).write.mode("overwrite").parquet(path)
    print(f"-> {path}", flush=True)


# ---------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------
def load_weights(overwrite):
    """The weight table of weights.py keyed by (locus, alleles), every weight as float64. Imported once and
    checkpointed (a plain gzip imports as one partition)."""
    tsv, path = get_weighted_burden_weights_path("weights"), get_weighted_burden_weights_path("weights_ht")
    ht = hl.import_table(tsv, impute=True, force=True, missing="NA",
                         types={"ref": hl.tstr, "alt": hl.tstr, "locus": hl.tstr})
    ht = ht.annotate(locus=hl.parse_locus(ht.locus, reference_genome="GRCh38"),
                     alleles=[ht.ref, ht.alt]).key_by("locus", "alleles").drop("ref", "alt", "gene")
    weights = list(ht.row_value)
    stale = hl.hadoop_exists(f"{path}/_SUCCESS") and \
        hl.hadoop_stat(tsv)["modification_time"] > hl.hadoop_stat(f"{path}/_SUCCESS")["modification_time"]
    if stale:
        print(f"[i] {tsv} is newer than {path}: rebuilt", flush=True)
    if overwrite or stale or not hl.hadoop_exists(f"{path}/_SUCCESS"):
        ht = ht.annotate(**{w: hl.float64(ht[w]) for w in weights})
        n, nk = ht.count(), ht.select().distinct().count()
        assert n == nk, f"weights table not unique on (locus, alleles): {n} rows, {nk} keys"
        ht = ht.repartition(200).checkpoint(path, overwrite=True)
    else:
        ht = hl.read_table(path)
        assert list(ht.row_value) == weights, f"{path} is stale: rerun with --overwrite"
    masks = [w for w in weights if is_mask(w)]
    assert len(masks) == 18, masks
    print(f"{len(weights)} weight columns ({len(masks)} masks): {weights}", flush=True)
    return ht, weights, masks


def variants_with_weights(ht):
    """Genebass variant results restricted to the variants of the weight table, with the weights as row fields."""
    mt = hl.read_matrix_table(GENEBASS_VARIANT_MT)
    mt = mt.filter_rows(hl.is_defined(ht[mt.locus, mt.alleles]))
    return mt.annotate_rows(**ht[mt.row_key], **{BASELINE: hl.float64(1.0)})


def count_aggs(mt, masks):
    agg = {f"n_var_{w}": hl.agg.count_where(hl.is_defined(mt[w])) for w in N_VAR}
    for w in masks:                                      # variants and alleles in each mask
        agg[f"n_var_{w}"] = hl.agg.count_where(mt[w] > 0)
        agg[f"ac_{w}"] = hl.agg.sum(mt.AC * mt[w])
    return agg


# ---------------------------------------------------------------------------
# quantitative traits
# ---------------------------------------------------------------------------
def export_quantitative(gene_mt, test):
    gene_mt.cols().key_by().select("phenocode", "coding", "trait_type", "pheno_sex", "modifier",
                                   "sigma2_y").export(get_weighted_burden_run_path("qt_phenos", test))
    ent = gene_mt.filter_entries(gene_mt[f"n_var_{BASELINE}"] > 0).entries().key_by()
    ent = ent.select("gene", "phenocode", "coding", "pheno_sex", "modifier", *gene_mt.entry)
    write_parquet(ent, get_weighted_burden_run_path("qt_burden", test))


def run_quantitative(ht, weights, masks, test):
    """Per gene x trait x weight:  Z = sum(AC w BETA) / sqrt(sigma2_y sum(AC w^2)),
    sigma2_y = approx_median(AC SE^2) per trait over all the valid scored variants."""
    weights = weights + [BASELINE]
    mt = variants_with_weights(ht)
    mt = mt.filter_cols(mt.trait_type == "continuous")
    if test:
        mt = mt.filter_cols(mt.phenocode == TEST_PHENO)
        assert mt.count_cols() > 0
    mt = mt.filter_entries(hl.is_defined(mt.BETA) & hl.is_defined(mt.SE) & (mt.SE > 0) &
                           hl.is_defined(mt.AC) & (mt.AC >= 1) & (mt.AC <= AC_MAX))
    mt = mt.annotate_cols(sigma2_y=hl.agg.approx_median(mt.AC * (mt.SE ** 2)))

    agg = {}
    for w in weights:
        agg[f"_sn_{w}"] = hl.agg.sum(mt.AC * mt[w] * mt.BETA)
        agg[f"_sd_{w}"] = hl.agg.sum(mt.AC * (mt[w] ** 2))
    agg.update(count_aggs(mt, masks))
    gene_mt = mt.group_rows_by(mt.gene).partition_hint(1000).aggregate(**agg)
    # scratch checkpoint, one per root: runs of two roots at the same time must not write the same path
    gene_mt = gene_mt.checkpoint(f"{TMP_BUCKET}/weighted_burden/{ROOT.split('/')[-1]}/"
                                 f"{'test_' if test else ''}qt_burden_sums.mt", overwrite=True)

    s2y = gene_mt.sigma2_y
    gene_mt = gene_mt.select_entries(
        **{f"z_{w}": hl.or_missing(hl.is_defined(s2y) & (s2y > 0) & (gene_mt[f"_sd_{w}"] > 0),
                                   hl.float32(gene_mt[f"_sn_{w}"] / hl.sqrt(s2y * gene_mt[f"_sd_{w}"])))
           for w in weights},
        **{f"n_var_{w}": hl.int32(gene_mt[f"n_var_{w}"]) for w in N_VAR + masks},
        **{f"ac_{w}": hl.int32(gene_mt[f"ac_{w}"]) for w in masks},
    )
    gene_mt = gene_mt.checkpoint(get_weighted_burden_run_path("qt_burden_mt", test), overwrite=True)
    print(f"quantitative burden: {gene_mt.count()} (genes, traits)", flush=True)
    export_quantitative(gene_mt, test)


# ---------------------------------------------------------------------------
# binary traits
# ---------------------------------------------------------------------------
def export_binary(gene_mt, test):
    gene_mt.cols().key_by().select(*PHENO_KEY, "n_cases", "n_controls", "a_err_mean", "a_err_max", "n_entries",
                                   "ac_sum_all", "a_sum_all").export(get_weighted_burden_run_path("bin_phenos", test))
    pi = gene_mt.n_cases / (gene_mt.n_cases + gene_mt.n_controls)
    ent = gene_mt.filter_entries((gene_mt[f"n_var_{BASELINE}"] > 0) &
                                 (pi * gene_mt[f"M1_{BASELINE}"] >= (0.0 if test else E_MIN))).entries().key_by()
    ent = ent.select("gene", *PHENO_KEY, **{f: (hl.int32(ent[f]) if f.startswith("n_var") else hl.float32(ent[f]))
                                            for f in gene_mt.entry})
    write_parquet(ent, get_weighted_burden_run_path("bin_sums", test))


def test_traits(mt):
    """--test: the first N_TEST_BIN binary traits of the variant results (chr22 only)."""
    keep = mt.cols().key_by().select(*PHENO_KEY).head(N_TEST_BIN).collect()
    return hl.literal({"|".join(str(r[k]) for k in PHENO_KEY) for r in keep})


def run_binary(ht, weights, masks, test):
    """Per gene x trait x weight, the count statistic:  T = sum w a,  M1 = sum w AC,  M2 = sum w^2 AC,
    M3 = sum w^3 AC, a = case allele count recovered from AF.Cases and AF.Controls. Under the null
    a ~ Binomial(AC, pi), pi = n_cases / n; the P value (three-moment gamma) is computed in build_tables.py."""
    weights = weights + [BASELINE]
    mt = binary_traits(variants_with_weights(ht))
    if test:
        mt = hl.filter_intervals(mt, [hl.parse_locus_interval("chr22", reference_genome="GRCh38")])
        keep = test_traits(mt)
        mt = mt.filter_cols(keep.contains(trait_id(mt)))
    print(f"{mt.count_cols()} binary traits", flush=True)

    nc = mt.n_cases * mt["AF.Cases"]
    nn = mt.n_controls * mt["AF.Controls"]
    mt = mt.filter_entries(hl.is_defined(mt.BETA) & hl.is_defined(mt.SE) & (mt.SE > 0) &
                           hl.is_defined(mt.AC) & (mt.AC >= 1) & (mt.AC <= AC_MAX) &
                           hl.is_defined(nc) & hl.is_defined(nn) & ((nc + nn) > 0))
    nc = mt.n_cases * mt["AF.Cases"]                     # again, on the filtered matrix table
    nn = mt.n_controls * mt["AF.Controls"]
    a_raw = mt.AC * nc / (nc + nn)
    mt = mt.annotate_entries(a=hl.floor(a_raw + 0.5), a_err=hl.abs(a_raw - hl.floor(a_raw + 0.5)))
    mt = mt.annotate_cols(a_err_mean=hl.agg.mean(mt.a_err), a_err_max=hl.agg.max(mt.a_err),
                          n_entries=hl.agg.count(), ac_sum_all=hl.agg.sum(mt.AC), a_sum_all=hl.agg.sum(mt.a))

    ac = hl.float64(mt.AC)
    agg = {}
    for w in weights:
        x = mt[w]
        agg[f"T_{w}"] = hl.agg.sum(x * mt.a)
        agg[f"M1_{w}"] = hl.agg.sum(x * ac)
        agg[f"M2_{w}"] = hl.agg.sum(x ** 2 * ac)
        agg[f"M3_{w}"] = hl.agg.sum(x ** 3 * ac)
    agg.update(count_aggs(mt, masks))
    gene_mt = mt.group_rows_by(mt.gene).partition_hint(1000).aggregate(**agg)
    gene_mt = gene_mt.checkpoint(get_weighted_burden_run_path("bin_sums_mt", test), overwrite=True)
    print(f"binary sums: {gene_mt.count()} (genes, traits)", flush=True)
    export_binary(gene_mt, test)


# ---------------------------------------------------------------------------
# Genebass gene-level burden (the pLoF reference of the evaluation)
# ---------------------------------------------------------------------------
def export_genebass_genes(test):
    """Genebass gene burden results with a P value: quantitative traits, pLoF and synonymous, every pair;
    binary traits (as in run_binary), pLoF, missense|LC and synonymous."""
    gm = hl.read_matrix_table(GENEBASS_GENE_MT)
    qt = gm.filter_cols(gm.trait_type == "continuous")
    qt = qt.filter_rows(hl.literal(["pLoF", "synonymous"]).contains(qt.annotation))
    if test:
        qt = qt.filter_cols(qt.phenocode == TEST_PHENO)
    ge = qt.filter_entries(hl.is_defined(qt.Pvalue_Burden)).entries().key_by()
    ge = ge.select("gene_id", "gene_symbol", "annotation", "phenocode", "coding", "pheno_sex", "modifier",
                   "Pvalue_Burden", "BETA_Burden", "SE_Burden", "total_variants_pheno")
    write_parquet(ge, get_weighted_burden_run_path("qt_genebass_gene", test), n=64)

    bm = binary_traits(gm)
    if test:
        vm = hl.filter_intervals(binary_traits(hl.read_matrix_table(GENEBASS_VARIANT_MT)),
                                 [hl.parse_locus_interval("chr22", reference_genome="GRCh38")])
        bm = bm.filter_cols(test_traits(vm).contains(trait_id(bm)))
        bm = bm.filter_rows(bm.interval.start.contig == "chr22")
    bm = bm.filter_rows(hl.literal(["pLoF", "missense|LC", "synonymous"]).contains(bm.annotation))
    bm = bm.select_entries(Pvalue_Burden=bm.Pvalue_Burden, BETA_Burden=hl.float32(bm.BETA_Burden),
                           SE_Burden=hl.float32(bm.SE_Burden))
    ge = bm.filter_entries(hl.is_defined(bm.Pvalue_Burden)).entries().key_by()
    ge = ge.select("gene_symbol", "gene_id", "annotation", *PHENO_KEY, "Pvalue_Burden", "BETA_Burden", "SE_Burden")
    write_parquet(ge, get_weighted_burden_run_path("bin_genebass_gene", test))


def done(name, test, overwrite):
    path = get_weighted_burden_run_path(name, test)
    if hl.hadoop_exists(f"{path}/_SUCCESS") and not overwrite:
        print(f"[i] {path} exists; use --overwrite to write it again.")
        return True
    return False


def main(args):
    init_hail()
    if args.export_only:
        # repeat the exports from the checkpointed matrix tables (an executor lost while writing the parquet)
        if args.quantitative:
            export_quantitative(hl.read_matrix_table(get_weighted_burden_run_path("qt_burden_mt", args.test)), args.test)
        if args.binary:
            export_binary(hl.read_matrix_table(get_weighted_burden_run_path("bin_sums_mt", args.test)), args.test)
        return
    if args.quantitative or args.binary:
        ht, weights, masks = load_weights(args.overwrite)
        if args.quantitative and not done("qt_burden", args.test, args.overwrite):
            run_quantitative(ht, weights, masks, args.test)
        if args.binary and not done("bin_sums", args.test, args.overwrite):
            run_binary(ht, weights, masks, args.test)
    if args.genebass_genes and not done("bin_genebass_gene", args.test, args.overwrite):
        export_genebass_genes(args.test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Weighted missense burden on the Genebass single-variant results (Dataproc): z of the "
                    "quantitative traits, count sums of the binary traits, and the Genebass gene burden results.")
    parser.add_argument("--quantitative", action="store_true", help="Burden z of every quantitative trait")
    parser.add_argument("--binary", action="store_true", help="Count sums of the binary traits")
    parser.add_argument("--genebass-genes", action="store_true", help="Export the Genebass gene burden results")
    parser.add_argument("--export-only", action="store_true",
                        help="Repeat the exports of --quantitative / --binary from their checkpointed tables")
    parser.add_argument("--test", action="store_true",
                        help=f"Quantitative: trait {TEST_PHENO}; binary: chr22, {N_TEST_BIN} traits; into burden/test/")
    parser.add_argument("--overwrite", action="store_true", help="Write the outputs (and the weights .ht) again")
    main(parser.parse_args())
