import argparse
import json

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from utils.io import path_exists
from utils.processing import dedupe_genebass_vsm, load_gene_symbol_to_ensg
from utils.resources import (
    GENEBASS_VARIANT_MT,
    REQUESTER_PAYS_PROJECT,
    TMP_BUCKET,
    VSM_COLS,
    VSM_PARQUET,
    get_processed_path,
)

KEY = ["chrom", "pos", "ref", "alt"]
VSMS_COLS = KEY + ["ensg"] + VSM_COLS

CLINVAR_COLS = [
    'chrom', 'pos', 'ref', 'alt', 'rsid',
    'in_scallion_genes', 'gene_names_array', 'GENEINFO',
    'category', 'most_severe_consequence', 'variant_class',
    'CLNSIG_flat', 'CLNSIG_primary', 'CLNSIG_mapped', 'CLNSIG_is_simple',
    'CLNREVSTAT_flat', 'CLNREVSTAT_numeric',
]

# scallion_vsm and vsm_all: paths of the earlier runs
SCALLION_COLS = [
    'chrom', 'pos', 'ref', 'alt', 'mean_AC', 'gene_symbol',
    'scallion_llr', 'scallion_prob_lof_signed', 'scallion_prob_mixture'
]
SCALLION_PRIOR_COLS = [
    'traits_used', 'lr_spread', 'hq', 'hq_strict',
    'scallion_mean_clinvar', 'scallion_prob_lof_like_clinvar', 'scallion_var_clinvar',
    'scallion_kl_to_prior_clinvar', 'scallion_at_prior_clinvar',
    'scallion_mean_eb', 'scallion_prob_lof_like_eb', 'scallion_var_eb',
    'scallion_kl_to_prior_eb', 'scallion_at_prior_eb',
]
DEFAULT_VSM_ALL_OUTPUT_PATH = 'gs://aou_amc/scallion/data/predictions/all_missense.parquet'


def init_hail(merge_type):
    import hail as hl

    hl.init(
        app_name=f'Merge data {merge_type}',
        idempotent=True,
        tmp_dir=TMP_BUCKET,
        default_reference="GRCh38",
        gcs_requester_pays_configuration=REQUESTER_PAYS_PROJECT,
    )
    return hl


def read_vsms(variants: pd.DataFrame) -> pd.DataFrame:
    """Predictor rows at the chromosomes, positions and alleles of `variants` (a superset of its
    variants; the exact match is the merge on chrom/pos/ref/alt that follows)."""
    dataset = ds.dataset(VSM_PARQUET, format="parquet")
    filter_expr = (
        ds.field('chrom').isin(variants['chrom'].unique().tolist()) &
        ds.field('pos').isin(variants['pos'].unique().tolist()) &
        ds.field('ref').isin(variants['ref'].unique().tolist()) &
        ds.field('alt').isin(variants['alt'].unique().tolist())
    )
    return dataset.to_table(columns=VSMS_COLS, filter=filter_expr).to_pandas()


##################### GENEBASS #####################
def export_genebass_variants(overwrite: bool = False):
    """Variant and gene of every row of the Genebass single-variant results."""
    out = get_processed_path("genebass_variants")
    hl = init_hail("genebass_vsm")
    if hl.hadoop_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite to export again.")
        return
    ht = hl.read_matrix_table(GENEBASS_VARIANT_MT).rows().select('gene')
    ht = ht.annotate(
        chrom=ht.locus.contig,
        pos=ht.locus.position,
        ref=ht.alleles[0],
        alt=ht.alleles[1],
    )
    ht.export(out)
    print(f"-> {out}")


def merge_genebass_vsm(overwrite: bool = False):
    out = get_processed_path("genebass_vsm")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite to merge again.")
        return
    genebass = pd.read_csv(get_processed_path("genebass_variants"), sep='\t', compression='gzip')
    scores = read_vsms(genebass)
    merged = genebass.merge(scores, on=KEY, how='inner')
    # The predictor table is per (variant, ensg): collapse back to one row per (variant, gene).
    merged = dedupe_genebass_vsm(merged, load_gene_symbol_to_ensg())
    merged.to_csv(out, sep='\t', index=False)
    print(f"-> {out}  {len(merged):,} rows, {merged.gene.nunique():,} genes")


##################### CLINVAR #####################
def export_clinvar_variants(args):
    """ClinVar table (Hail) and the export of the columns used in the merge."""
    from utils.clinvar_enrichment import (
        DEFAULT_HIGH_ENRICHMENT_OUTPUT,
        DEFAULT_LOW_ENRICHMENT_OUTPUT,
        DEFAULT_SC_GENES_ALL_PATH,
        DEFAULT_SC_GENES_MULTI_PATH,
        MIN_MISSENSE_VARIANTS,
        N_GENES,
        Z,
        build_clinvar_ht,
        report_clinvar_priors,
        select_enriched_genes,
    )

    hl = init_hail("clinvar_vsm")
    clinvar_ht_path = get_processed_path("clinvar_ht")
    out = get_processed_path("clinvar_variants")

    if not hl.hadoop_exists(clinvar_ht_path) or args.overwrite:
        ht = build_clinvar_ht(
            sc_genes_all_path=DEFAULT_SC_GENES_ALL_PATH,
            output_path=clinvar_ht_path,
            overwrite=args.overwrite,
        )
    else:
        ht = hl.read_table(clinvar_ht_path)

    if not hl.hadoop_exists(out) or args.overwrite:
        variant_ht = ht.annotate(
            chrom=ht.locus.contig,
            pos=ht.locus.position,
            ref=ht.alleles[0],
            alt=ht.alleles[1],
        )
        variant_ht.key_by().select(*CLINVAR_COLS).export(out)
        print(f"-> {out}")
    else:
        print(f"[i] {out} exists; use --overwrite to export again.")

    if args.generate_clinvar_priors:
        print("Generating ClinVar pathogenic priors per functional category...")
        report_clinvar_priors(
            input_path=clinvar_ht_path,
            output_csv=get_processed_path("clinvar_priors"),
        )

    if args.missense_enrichment:
        print("Selecting high/low deleterious-missense-enrichment genes...")
        high_enrichment, low_enrichment = select_enriched_genes(
            ht,
            sc_genes_all_path=DEFAULT_SC_GENES_ALL_PATH,
            sc_genes_multi_path=DEFAULT_SC_GENES_MULTI_PATH,
            min_missense_variants=MIN_MISSENSE_VARIANTS,
            n_genes=N_GENES,
            z=Z,
        )
        high_enrichment.export(DEFAULT_HIGH_ENRICHMENT_OUTPUT)
        low_enrichment.export(DEFAULT_LOW_ENRICHMENT_OUTPUT)
        print(f"-> {DEFAULT_HIGH_ENRICHMENT_OUTPUT}\n-> {DEFAULT_LOW_ENRICHMENT_OUTPUT}")


def merge_clinvar_vsm(overwrite: bool = False):
    out = get_processed_path("clinvar_vsm")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite to merge again.")
        return
    clinvar = pd.read_csv(get_processed_path("clinvar_variants"), sep='\t', compression='gzip',
                          low_memory=False)
    # arrays are exported as JSON: back to lists, as in the table collected from Hail
    clinvar['gene_names_array'] = clinvar['gene_names_array'].map(json.loads, na_action='ignore')
    scores = read_vsms(clinvar)
    merged = clinvar.merge(scores, on=KEY, how='inner')
    merged.to_csv(out, sep='\t', index=False)
    print(f"-> {out}  {len(merged):,} rows")


##################### EARLIER RUNS (until scallionML is ported) #####################
def merge_scallion_vsm(args):
    scallion_prefix = args.scallion_prefix
    if not scallion_prefix:
        raise ValueError("--scallion-prefix is required when --merge-type is 'scallion_vsm'")
    hl = init_hail("scallion_vsm")

    scallion_path           = f'gs://aou_amc/scallion/results_final/{scallion_prefix}/scallion_concatenated_qc.tsv'
    data_processed_tmp_path = f'gs://aou_amc/scallion/training/input_data/scallion_w_vsm_{scallion_prefix}_tmp.tsv.gz'
    data_processed_path     = f'gs://aou_amc/scallion/training/input_data/scallion_w_vsm_{scallion_prefix}.tsv.gz'
    print(f"scallion_path: {scallion_path}")
    print(f"data_processed_path: {data_processed_path}")

    if not hl.hadoop_exists(data_processed_path) or args.overwrite:
        if not hl.hadoop_exists(data_processed_tmp_path) or args.overwrite:
            scallion = pd.read_csv(scallion_path, sep='\t')
            pattern = r'(?P<chrom>chr\w+):(?P<pos>\d+)_(?P<ref>[ACGT]+)/(?P<alt>[ACGT]+)'
            scallion[KEY] = scallion['markerID'].str.extract(pattern)
            scallion['pos'] = scallion['pos'].astype(int)
            scallion = scallion[[c for c in SCALLION_COLS + SCALLION_PRIOR_COLS if c in scallion.columns]]

            gene_symbol_idx = scallion.columns.get_loc('gene_symbol')
            ensembl_ids = scallion['gene_symbol'].map(load_gene_symbol_to_ensg())
            scallion.insert(gene_symbol_idx + 1, 'ensembl_id', ensembl_ids)
            scallion.to_csv(data_processed_tmp_path, sep='\t', index=False)
        else:
            scallion = pd.read_csv(data_processed_tmp_path, sep='\t')

        scores = read_vsms(scallion)
        merged = scallion.merge(scores, on=KEY, how='inner')
        merged.to_csv(data_processed_path, sep='\t', index=False)

    elif args.spearman_vsm_scallion:
        print(f"{data_processed_path} already exists; loading it for the correlation analysis.")
        merged = pd.read_csv(data_processed_path, sep='\t')
        from utils.correlation import compare_scores_by_scallion_group

        compare_scores_by_scallion_group(
            merged,
            prob_col='scallion_prob_mixture',
            results_path=f'gs://aou_amc/scallion/results/{scallion_prefix}/vsms_vs_scallion/spearman_vsm_scallion.tsv',
            figure_path=f'gs://aou_amc/scallion/results/{scallion_prefix}/vsms_vs_scallion/spearman_vsm_scallion.png',
        )


def write_vsm_all(args):
    output_path = args.vsm_all_output_path
    if path_exists(output_path) and not args.overwrite:
        print(f"[i] {output_path} exists; use --overwrite to write again.")
        return
    dataset = ds.dataset(VSM_PARQUET, format="parquet")
    writer = None
    total_rows = 0
    for batch in dataset.to_batches(columns=VSMS_COLS):
        table = pa.Table.from_batches([batch])
        if writer is None:
            writer = pq.ParquetWriter(output_path, table.schema)
        writer.write_table(table)
        total_rows += table.num_rows
        print(f"  {total_rows} rows written so far", flush=True)
    writer.close()
    print(f"Wrote {total_rows} rows -> {output_path}")


def main(args):
    print(f"merge_type '{args.merge_type}'")
    if args.merge_type == 'genebass_vsm':
        if args.export_variants:
            export_genebass_variants(args.overwrite)
        if not args.skip_merge:
            merge_genebass_vsm(args.overwrite)
    elif args.merge_type == 'clinvar_vsm':
        if args.export_variants or args.generate_clinvar_priors or args.missense_enrichment:
            export_clinvar_variants(args)
        if not args.skip_merge:
            merge_clinvar_vsm(args.overwrite)
    elif args.merge_type == 'scallion_vsm':
        merge_scallion_vsm(args)
    elif args.merge_type == 'vsm_all':
        write_vsm_all(args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Merge variant tables with the variant effect predictors")
    parser.add_argument('--merge-type', type=str, required=True,
                        choices=['genebass_vsm', 'clinvar_vsm', 'scallion_vsm', 'vsm_all'])
    parser.add_argument('--overwrite', action='store_true',
                        help="Write the outputs again even if they exist.")
    parser.add_argument('--export-variants', action='store_true',
                        help="Export the variant list first (Hail): Genebass variants, or the ClinVar table.")
    parser.add_argument('--skip-merge', action='store_true',
                        help="Stop after --export-variants.")
    parser.add_argument('--generate-clinvar-priors', action='store_true',
                        help="(clinvar_vsm) Also write the pathogenic prior per functional category.")
    parser.add_argument('--missense-enrichment', action='store_true',
                        help="(clinvar_vsm) Also select the genes with high and low enrichment of "
                             "deleterious missense variants.")
    parser.add_argument('--scallion-prefix', type=str, default=None,
                        help="(scallion_vsm) Name of the earlier scoring run.")
    parser.add_argument('--spearman-vsm-scallion', action='store_true',
                        help="(scallion_vsm) Run the predictor-vs-score comparison on an existing merge.")
    parser.add_argument('--vsm-all-output-path', type=str, default=DEFAULT_VSM_ALL_OUTPUT_PATH,
                        help="(vsm_all) Where to write the predictor columns of every variant.")
    args = parser.parse_args()
    main(args)
