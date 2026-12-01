import argparse
import json

import pandas as pd
import pyarrow.dataset as ds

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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Merge variant tables with the variant effect predictors")
    parser.add_argument('--merge-type', type=str, required=True,
                        choices=['genebass_vsm', 'clinvar_vsm'])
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
    args = parser.parse_args()
    main(args)
