import argparse
from datetime import date

import hail as hl
from pyspark.sql import SparkSession

from axaou.annotations import create_gene_map_ht, post_process_gene_map_ht
from utils.resources import (
    AXAOU_ANALYSIS_BUCKET,
    AXAOU_ANCESTRIES,
    AXAOU_PRODUCTION_BUCKET,
    REQUESTER_PAYS_PROJECT,
    TMP_BUCKET,
    get_axaou_gene_map_path,
)

TRANCHE = "v8"
DATA_PATH = f"{AXAOU_ANALYSIS_BUCKET}/data"
EXTERNAL_DATA_PATH = f"{AXAOU_PRODUCTION_BUCKET}/data"
SNPINDEL_OUT_PATH = f"{EXTERNAL_DATA_PATH}/vep/aou_{TRANCHE}_vep_full.ht"
SNPINDEL_AMC_PATH = f"{DATA_PATH}/vep/aou_{TRANCHE}_vep_full.ht"
SNP_VEP_PATH = "gs://gcp-public-data--gnomad/resources/context/grch38_context_vep_annotated.v105.ht"
INDEL_VEP_PATH = f"{EXTERNAL_DATA_PATH}/vep/aou_vds_variant_data_row_{TRANCHE}_vep.ht"
BRAVA_PATH = f"{DATA_PATH}/utils/brava_annot/brava.ht"
BRAVA_CHR_FILE = (f"{DATA_PATH}/utils/brava_annot/brava_split_chr/"
                  "aou.v8.chr{chrom}.variants_only.spliceai=0.20_cadd=28.1_revel=0.773.canonical.txt.gz")
# every possible missense variant with the within-gene percentiles of the variant effect predictors
ALL_MIS_VSM_SCALLION = f"{DATA_PATH}/utils/missense_predictions/all_missense_w_predictions_w_pct.parquet"
VARIANT_KEY_COLS = ["chrom", "pos", "ref", "alt", "ensg"]
MISSENSE_ANNOTATIONS = {"missenseLC", "missenseother_missense"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def gene_map_source(annot_type: str) -> str:
    """Gene map folder of an annotation type."""
    return "brava" if annot_type == "brava" else "gnomad_context"


def modification_time(path: str):
    """Modification time of a file (seconds), None if the file system does not give one."""
    return hl.hadoop_stat(path).get("modification_time")


def load_variant_table(path: str, fields: list = None, struct: str = None, overwrite: bool = False,
                       ht_path: str = None) -> hl.Table:
    """Parquet of per-variant scores (chrom, pos, ref, alt, ensg + score columns) as a Hail Table keyed by
    (locus, alleles, ensg), with `fields` only (default: every '_pct' column), grouped into one struct field
    named `struct` if given. Checkpointed to `ht_path` (default: next to the parquet) and read from there
    afterwards; the copy is rebuilt with overwrite, and refused if the parquet is newer than the copy."""
    assert path.endswith(".parquet"), f"{path}: expected a .parquet file"
    ht_path = ht_path or path.replace(".parquet", ".ht")
    if hl.hadoop_exists(f"{ht_path}/_SUCCESS") and not overwrite:
        t_parquet, t_ht = modification_time(path), modification_time(f"{ht_path}/_SUCCESS")
        if t_parquet is not None and t_ht is not None and t_parquet > t_ht:
            raise RuntimeError(f"{path} is newer than its Hail copy {ht_path}: rerun with --overwrite-scores-ht")
        print(f"Reading {ht_path}...")
        ht = hl.read_table(ht_path)
        expected = [struct] if struct else fields
        missing = [f for f in expected if f not in ht.row] if expected else []
        if missing:
            raise ValueError(f"{ht_path} has no {missing}: rerun with --overwrite-scores-ht")
        return ht

    spark_df = SparkSession.builder.getOrCreate().read.parquet(path)
    if fields is None:
        fields = [c for c in spark_df.columns if c.endswith("_pct")]
    ht = hl.Table.from_spark(spark_df.select(*VARIANT_KEY_COLS, *fields))
    ht = ht.annotate(locus=hl.locus(ht.chrom, hl.int32(ht.pos), reference_genome="GRCh38"),
                     alleles=hl.array([ht.ref, ht.alt]))
    ht = ht.key_by("locus", "alleles", "ensg")
    if struct:
        ht = ht.select(**{struct: hl.struct(**{f: ht[f] for f in fields})})
    else:
        ht = ht.select(*fields)
    print(f"Checkpointing {path} to {ht_path}...")
    return ht.checkpoint(ht_path, overwrite=True)


# ---------------------------------------------------------------------------
# merged VEP context table and annotation sources
# ---------------------------------------------------------------------------
def create_brava_ht(overwrite: bool = False) -> hl.Table:
    """BRaVa annotation table: the per-chromosome variant files, unioned, keyed by (locus, alleles), written to
    BRAVA_PATH."""
    chromosomes = [str(c) for c in range(1, 23)] + ["X"]
    tables = []
    for chrom in chromosomes:
        # force=True: the files are plain gzip, not block gzip
        ht_chr = hl.import_table(BRAVA_CHR_FILE.format(chrom=chrom), delimiter="\t", impute=True, comment="#",
                                 force=True)
        tables.append(ht_chr.annotate(chromosome=chrom))
    ht = tables[0]
    for table in tables[1:]:
        ht = ht.union(table)

    id_parts = ht.ID.split(":")
    ht = ht.annotate(locus=hl.locus(id_parts[0], hl.int32(id_parts[1])),
                     alleles=hl.array([id_parts[2], id_parts[3]]))
    ht = ht.key_by("locus", "alleles")
    print("BRaVa table schema after setting keys:")
    ht.describe()

    ht = ht.naive_coalesce(500)
    print(f"Writing BRaVa table to {BRAVA_PATH}...")
    return ht.checkpoint(BRAVA_PATH, overwrite=overwrite)


def snp_indel_vep_concat(output_path: str, overwrite: bool = False) -> hl.Table:
    """gnomAD SNP context VEP table and All of Us indel VEP table, with matching schemas, unioned, with the worst
    consequence per canonical gene; written to SNPINDEL_OUT_PATH, and also to `output_path` with overwrite."""
    from gnomad.utils.vep import process_consequences
    shared_fields_to_drop = ["uniparc", "trembl", "swissprot"]
    indel_fields_to_drop = ["ancestral", "context"]

    print("Processing SNP VEP annotations...")
    snp_ht = hl.read_table(SNP_VEP_PATH).naive_coalesce(3000)
    snp_ht = snp_ht.annotate(vep=snp_ht.vep.drop("context"))
    snp_ht = snp_ht.annotate(vep=snp_ht.vep.annotate(
        intergenic_consequences=snp_ht.vep.intergenic_consequences.map(lambda x: x.drop("minimised")),
        motif_feature_consequences=snp_ht.vep.motif_feature_consequences.map(lambda x: x.drop("minimised")),
        regulatory_feature_consequences=snp_ht.vep.regulatory_feature_consequences.map(
            lambda x: x.drop("minimised")),
        transcript_consequences=snp_ht.vep.transcript_consequences.map(
            lambda x: x.drop(*shared_fields_to_drop, "minimised")),
    ))

    print("Processing INDEL VEP annotations...")
    indel_ht = hl.read_table(INDEL_VEP_PATH)
    indel_ht = indel_ht.annotate(vep=indel_ht.vep.drop("minimised"))
    indel_ht = indel_ht.annotate(vep=indel_ht.vep.annotate(
        intergenic_consequences=indel_ht.vep.intergenic_consequences.map(
            lambda x: x.drop(*indel_fields_to_drop)),
        motif_feature_consequences=indel_ht.vep.motif_feature_consequences.map(
            lambda x: x.drop(*indel_fields_to_drop)),
        regulatory_feature_consequences=indel_ht.vep.regulatory_feature_consequences.map(
            lambda x: x.drop(*indel_fields_to_drop)),
        transcript_consequences=indel_ht.vep.transcript_consequences.map(
            lambda x: x.drop(*shared_fields_to_drop, *indel_fields_to_drop)),
    ))

    print("Merging SNP and INDEL VEP annotations...")
    ht = snp_ht.union(indel_ht, unify=True)
    process_vep_ht = process_consequences(ht)
    ht = ht.annotate(worst_csq_by_gene_canonical=process_vep_ht[ht.key].vep.worst_csq_by_gene_canonical)

    ht = ht.naive_coalesce(5000)
    print(f"Writing merged VEP table to {SNPINDEL_OUT_PATH}...")
    ht = ht.checkpoint(SNPINDEL_OUT_PATH, overwrite=overwrite)
    if overwrite:
        ht = ht.checkpoint(output_path, overwrite=overwrite)
    return ht


# ---------------------------------------------------------------------------
# raw and processed gene maps
# ---------------------------------------------------------------------------
def create_raw_gene_map(pop: str, annot_type: str, overwrite: bool = False, overwrite_report: bool = False,
                        overwrite_context: bool = False, overwrite_scores_ht: bool = False) -> str:
    """Raw gene map of one ancestry: the VEP context variants seen in the ancestry (AC > 0, AN > 0.8 x max AN),
    one row per canonical gene, with the missense predictor percentiles (and BRaVa fields for 'brava')."""
    gene_map_ht_path = get_axaou_gene_map_path(pop, gene_map_source(annot_type), processed=False)
    if hl.hadoop_exists(gene_map_ht_path) and not overwrite:
        print(f"[{pop.upper()}] raw gene map exists ({gene_map_ht_path}) and overwrite=False. Skipping.")
        return gene_map_ht_path

    if not hl.hadoop_exists(SNPINDEL_OUT_PATH) or overwrite_context:
        print(f"SNP+indel VEP table not found at {SNPINDEL_OUT_PATH} (or overwrite_context=True), generating it...")
        vep_ht = snp_indel_vep_concat(SNPINDEL_AMC_PATH, overwrite=overwrite_context)
    else:
        vep_ht = hl.read_table(SNPINDEL_OUT_PATH)
    vep_ht = vep_ht.key_by("locus", "alleles")

    report_prefix = f"{DATA_PATH}/utils/gene_map/{gene_map_source(annot_type)}/report/aou_{pop.upper()}_{TRANCHE}"
    call_stats_ht_path = f"{EXTERNAL_DATA_PATH}/utils/call_stats/exome_pruned/{pop.upper()}_exome_call_stats.ht"
    print(f"[{pop.upper()}] loading call stats from {call_stats_ht_path}...")
    call_stats_ht = hl.read_table(call_stats_ht_path)
    call_stats_ht = call_stats_ht.filter(call_stats_ht.call_stats.AC[1] > 0)

    print(f"[{pop.upper()}] generating raw gene map...")
    an = call_stats_ht.call_stats.AN
    max_an = call_stats_ht.aggregate(hl.struct(
        autosomes=hl.agg.max(an),
        x=hl.agg.filter(call_stats_ht.locus.in_x_nonpar(), hl.agg.max(an)),
        y=hl.agg.filter(call_stats_ht.locus.in_y_nonpar(), hl.agg.max(an)),
    ))
    call_stats_ht = call_stats_ht.filter(hl.case()
                                         .when(call_stats_ht.locus.in_x_nonpar(), an > 0.8 * max_an.x)
                                         .when(call_stats_ht.locus.in_y_nonpar(), an > 0.8 * max_an.y)
                                         .default(an > 0.8 * max_an.autosomes))

    vep_ht = vep_ht.annotate(freq=call_stats_ht[vep_ht.key].call_stats.AF[1])
    print(f"[{pop.upper()}] variants before the call stats filter: {vep_ht.count()}")
    vep_ht = vep_ht.filter(hl.is_defined(vep_ht.freq))

    vep_ht = vep_ht.explode(vep_ht.worst_csq_by_gene_canonical)
    vep_ht = vep_ht.annotate(ensg=vep_ht.worst_csq_by_gene_canonical.gene_id)
    vep_ht = vep_ht.filter(vep_ht.worst_csq_by_gene_canonical.gene_id.startswith("ENSG"))
    vep_ht = vep_ht.key_by("locus", "alleles", "ensg")

    tmp_path = f"{DATA_PATH}/utils/gene_map/tmp/aou_{pop.upper()}_snp_indel_vep_filtered_{TRANCHE}.ht"
    print(f"[{pop.upper()}] checkpointing call-stats-filtered VEP table to {tmp_path}...")
    vep_ht = vep_ht.checkpoint(tmp_path, overwrite=overwrite, _read_if_exists=not overwrite)

    # within-gene percentiles of every predictor ('_pct' columns), as one struct per variant
    preds_ht = load_variant_table(ALL_MIS_VSM_SCALLION, struct="preds_missense", overwrite=overwrite_scores_ht)
    vep_ht = vep_ht.annotate(preds_missense=preds_ht[vep_ht.key].preds_missense)
    print(f"[{pop.upper()}] variants after the call stats filter: {vep_ht.count()}")

    if annot_type == "brava":
        if not hl.hadoop_exists(BRAVA_PATH) or overwrite:
            print(f"BRaVa table not found at {BRAVA_PATH} (or overwrite=True), generating it...")
            brava_ht = create_brava_ht(overwrite=overwrite)
        else:
            brava_ht = hl.read_table(BRAVA_PATH)
        brava_ht = brava_ht.rename({"GENE": "ensg"}).key_by("locus", "alleles", "ensg")
        vep_ht = vep_ht.annotate(brava=brava_ht[vep_ht.key])

    gene_map_ht = create_gene_map_ht(vep_ht, annot_type, freq_field="freq", report_prefix=report_prefix,
                                     overwrite_report=overwrite_report)
    print(f"[{pop.upper()}] writing raw gene map to {gene_map_ht_path}...")
    gene_map_ht.checkpoint(gene_map_ht_path, overwrite=overwrite)
    return gene_map_ht_path


def process_gene_map(pop: str, annot_type: str, overwrite: bool = False) -> str:
    """Processed gene map of one ancestry: the raw map through post_process_gene_map_ht (AF < 0.01)."""
    gene_map_ht_path = get_axaou_gene_map_path(pop, gene_map_source(annot_type), processed=False)
    processed_gene_map_ht_path = get_axaou_gene_map_path(pop, gene_map_source(annot_type))
    if hl.hadoop_exists(processed_gene_map_ht_path) and not overwrite:
        print(f"[{pop.upper()}] processed gene map exists ({processed_gene_map_ht_path}) and overwrite=False. "
              "Skipping.")
        return processed_gene_map_ht_path
    if not hl.hadoop_exists(gene_map_ht_path):
        raise FileNotFoundError(f"[{pop.upper()}] no raw gene map at {gene_map_ht_path}: run --create-raw first")

    print(f"[{pop.upper()}] loading raw gene map from {gene_map_ht_path}...")
    gene_map_ht = hl.read_table(gene_map_ht_path)
    gene_map_ht = post_process_gene_map_ht(gene_map_ht, freq_cutoff=0.01, annot_type=annot_type)
    print(f"[{pop.upper()}] writing processed gene map to {processed_gene_map_ht_path}...")
    gene_map_ht = gene_map_ht.checkpoint(processed_gene_map_ht_path, overwrite=overwrite)
    gene_map_ht.describe()
    gene_map_ht.show()
    return processed_gene_map_ht_path


# ---------------------------------------------------------------------------
# extra weight fields in a copy of the processed gene map
# ---------------------------------------------------------------------------
def add_weights_to_gene_map(pop: str, annot_type: str, weights_path: str, fields: list, tag: str,
                            overwrite: bool = False, overwrite_scores_ht: bool = False) -> str:
    """Copy of the processed gene map with `fields` of the weights parquet added to every `preds_missense` struct.
    Nothing else changes (rows, `variants` and their order, old fields, key, globals), so group files built from
    it differ from the untagged ones only in their score/weight lines. Written to
    aou_{POP}_gene_map_processed_{TRANCHE}_{tag}.ht (run_saige.py --gene-map-tag {tag}); the processed map is
    only read."""
    gene_map_ht_path = get_axaou_gene_map_path(pop, gene_map_source(annot_type))
    tagged_gene_map_ht_path = get_axaou_gene_map_path(pop, gene_map_source(annot_type), tag=tag)
    if hl.hadoop_exists(f"{tagged_gene_map_ht_path}/_SUCCESS") and not overwrite:
        print(f"[{pop.upper()}] tagged gene map exists ({tagged_gene_map_ht_path}) and overwrite=False. Skipping.")
        return tagged_gene_map_ht_path

    # the Hail copy goes to the analysis bucket, not next to the parquet (another section's folder)
    ht_name = weights_path.rstrip("/").split("/")[-1].replace(".parquet", ".ht")
    weights_ht = load_variant_table(weights_path, fields=fields, overwrite=overwrite_scores_ht,
                                    ht_path=f"{DATA_PATH}/utils/missense_predictions/{ht_name}")
    print(f"[{pop.upper()}] adding {fields} to {gene_map_ht_path}...")
    gene_map_ht = hl.read_table(gene_map_ht_path).add_index("_rowidx")
    old_fields = list(gene_map_ht.preds_missense.dtype.element_type)
    clash = set(old_fields) & set(fields)
    if clash:
        raise ValueError(f"{gene_map_ht_path} already has {sorted(clash)} in preds_missense")

    # one row per (gene map row, variant position): look the variant up, rebuild its struct
    exploded_ht = gene_map_ht.select("_rowidx", "gene_id",
                                     _v=hl.enumerate(hl.zip(gene_map_ht.variants, gene_map_ht.preds_missense)))
    exploded_ht = exploded_ht.key_by().explode("_v")
    parts = exploded_ht._v[1][0].split(":")
    exploded_ht = exploded_ht.annotate(
        _idx=exploded_ht._v[0], _old=exploded_ht._v[1][1],
        _new=weights_ht[hl.locus(parts[0], hl.int32(parts[1]), reference_genome="GRCh38"),
                        hl.array([parts[2], parts[3]]), exploded_ht.gene_id],
    )
    new_struct = hl.or_missing(
        hl.is_defined(exploded_ht._old) | hl.is_defined(exploded_ht._new),
        hl.struct(**{f: exploded_ht._old[f] for f in old_fields}, **{f: exploded_ht._new[f] for f in fields}),
    )
    rebuilt_ht = exploded_ht.group_by("_rowidx").aggregate(
        preds=hl.sorted(hl.agg.collect((exploded_ht._idx, new_struct)), key=lambda x: x[0]).map(lambda x: x[1]))

    # rows that produced nothing when exploded (empty `variants` or missing `preds_missense`) keep their
    # original array, with the new fields missing
    unchanged = gene_map_ht.preds_missense.map(lambda s: hl.or_missing(
        hl.is_defined(s), s.annotate(**{f: hl.missing(weights_ht[f].dtype) for f in fields})))
    gene_map_ht = gene_map_ht.annotate(
        preds_missense=hl.or_else(rebuilt_ht[gene_map_ht._rowidx].preds, unchanged))
    gene_map_ht = gene_map_ht.annotate(_ok=hl.or_else(
        hl.len(gene_map_ht.preds_missense) == hl.len(gene_map_ht.variants), hl.is_missing(gene_map_ht.preds_missense)))
    n_bad = gene_map_ht.aggregate(hl.agg.count_where(~gene_map_ht._ok))
    if n_bad:
        raise RuntimeError(f"[{pop.upper()}] {n_bad} rows where preds_missense and variants differ in length")
    gene_map_ht = gene_map_ht.drop("_rowidx", "_ok")
    print(f"[{pop.upper()}] writing tagged gene map to {tagged_gene_map_ht_path}...")
    gene_map_ht = gene_map_ht.checkpoint(tagged_gene_map_ht_path, overwrite=overwrite)

    # checks against the source map: same rows, same variants, unchanged old fields, coverage
    old_ht = hl.read_table(gene_map_ht_path).add_index("_rowidx").key_by("_rowidx")
    new_ht = gene_map_ht.add_index("_rowidx").key_by("_rowidx")
    joined_ht = old_ht.annotate(_n=new_ht[old_ht._rowidx])
    same = joined_ht.aggregate(hl.struct(
        rows_old=hl.agg.count(),
        rows_missing_in_new=hl.agg.count_where(hl.is_missing(joined_ht._n)),
        variants_differ=hl.agg.count_where(
            hl.json(joined_ht.variants) != hl.or_else(hl.json(joined_ht._n.variants), "")),
        # field by field, as JSON arrays, so that missing structs and missing fields compare as equal nulls:
        # a missing struct and a struct whose old fields are all missing (a variant that gained only a new
        # value) both give null for that field
        old_fields_differ=hl.agg.count_where(hl.any([
            hl.or_else(hl.json(joined_ht.preds_missense.map(lambda s: s[f])), "NA")
            != hl.or_else(hl.json(joined_ht._n.preds_missense.map(lambda s: s[f])), "NA")
            for f in old_fields])),
    ))
    mis_ht = new_ht.filter(hl.literal(MISSENSE_ANNOTATIONS).contains(new_ht.annotation))
    mis_ht = mis_ht.explode("preds_missense")
    coverage = mis_ht.aggregate(hl.struct(
        n=hl.agg.count(),
        **{f: hl.agg.count_where(hl.is_defined(mis_ht.preds_missense[f])) for f in old_fields + fields},
    ))
    print(f"[{pop.upper()}] {tagged_gene_map_ht_path}\n  vs source: {same}\n"
          f"  missense variants with a value: {coverage}")
    if same.rows_missing_in_new or same.variants_differ or same.old_fields_differ:
        raise RuntimeError(f"[{pop.upper()}] the tagged gene map differs from the source beyond the added fields")
    return tagged_gene_map_ht_path


def main(args):
    hl.init(tmp_dir=TMP_BUCKET, gcs_requester_pays_configuration=REQUESTER_PAYS_PROJECT,
            default_reference="GRCh38", log=f"gene_map_generation_{TRANCHE}.log")
    try:
        for pop in args.ancestries:
            print(f"Processing ancestry {pop}")
            if args.create_raw:
                create_raw_gene_map(pop, args.annotation_type, args.overwrite, args.overwrite_report,
                                    args.overwrite_context, args.overwrite_scores_ht)
            if args.process:
                process_gene_map(pop, args.annotation_type, args.overwrite)
            if args.add_weights:
                add_weights_to_gene_map(pop, args.annotation_type, args.weights_path, args.weight_fields,
                                        args.gene_map_tag, args.overwrite, args.overwrite_scores_ht)
    finally:
        hl.copy_log(f"{DATA_PATH}/utils/gene_map/logs/pipeline_{TRANCHE}_{date.today()}.log")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AoU VEP and gene map processing pipeline")
    parser.add_argument("--create-raw", action="store_true",
                        help="Build the raw gene map (VEP context table, call stats, missense predictions)")
    parser.add_argument("--process", action="store_true", help="Build the processed gene map from the raw one")
    parser.add_argument("--add-weights", action="store_true",
                        help="Write aou_{POP}_gene_map_processed_v8_{TAG}.ht: the processed map plus --weight-fields "
                             "of --weights-path in preds_missense")
    parser.add_argument("--weights-path", type=str,
                        help="Parquet with chrom, pos, ref, alt, ensg and the weight fields (e.g. the all-missense scores of "
                             "scallionML/predict.py, {ROOT}/scallionML/predictions/all_missense_scallionML.parquet)")
    parser.add_argument("--weight-fields", type=lambda s: s.split(","),
                        help="Comma-separated weight columns to add (e.g. 'scallionML_pct')")
    parser.add_argument("--gene-map-tag", type=str,
                        help="Tag of the new map, as read by run_saige.py --gene-map-tag (e.g. 'scallionML')")
    parser.add_argument("--annotation-type", type=str, choices=["brava", "snp_indel"], default="snp_indel",
                        help="Type of annotation")
    parser.add_argument("--ancestries", type=lambda s: s.split(","),
                        help=f"Comma-separated ancestries (default: {','.join(AXAOU_ANCESTRIES)})")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite the raw/processed/tagged gene maps")
    parser.add_argument("--overwrite-report", action="store_true",
                        help="Overwrite the report files (snpindel formatted HT + missingness report)")
    parser.add_argument("--overwrite-context", action="store_true",
                        help="Regenerate the merged snp+indel VEP context table even if it exists")
    parser.add_argument("--overwrite-scores-ht", action="store_true",
                        help="Rebuild the Hail copy of the predictions or weights parquet")
    args = parser.parse_args()

    if not (args.create_raw or args.process or args.add_weights):
        parser.error("give at least one step: --create-raw, --process, --add-weights")
    if args.add_weights and not (args.weights_path and args.weight_fields and args.gene_map_tag):
        parser.error("--add-weights needs --weights-path, --weight-fields and --gene-map-tag")
    if not args.ancestries:
        args.ancestries = AXAOU_ANCESTRIES
        print(f"No ancestries specified, using defaults: {', '.join(AXAOU_ANCESTRIES)}")

    main(args)
