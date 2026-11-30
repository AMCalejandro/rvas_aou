import os

import pandas as pd

def filter_gene_matrix(
    gene_mt_path,
    phecor_ht_path,
    phecodes_keep=None,
    pval_threshold: float = 2.5e-6,
    checkpoint_path: str | None = None,
    n_partitions: int = 600,
):
    """
    Filter gene matrix for pLoF and significant burden associations,
    then clean (remove sparse rows/cols), and optionally checkpoint.

    Args:
        gene_mt: Hail MatrixTable
        phecodes_keep: list of phecodes to keep. If None, keep all.
        pval_threshold: significance threshold for Pvalue_Burden.
        checkpoint_path: if provided, checkpoint matrix at this path.
        n_partitions: number of partitions for checkpoint.

    Returns:
        Filtered and cleaned MatrixTable.
    """

    import hail as hl

    gene_mt = hl.read_matrix_table(gene_mt_path)
    
    if phecodes_keep is None:
        phecodes_keep = gene_mt.aggregate_cols(
            hl.agg.filter(
                ~gene_mt.modifier.lower().contains('custom'),
                hl.agg.collect_as_set(gene_mt.phenocode)
            )
        )
        phecor_ht = hl.read_table(phecor_ht_path)
        phecodes_cor = phecor_ht.aggregate(hl.agg.collect_as_set(phecor_ht.i_pheno))
        phecodes_exclude = phecodes_keep - phecodes_cor
        phecodes_keep = list(phecodes_keep - phecodes_exclude)
        print(f"[i] Keeping {len(phecodes_keep)} phecodes after filtering out {len(phecodes_exclude)} custom phecodes not in correlation matrix.")

    gene_mt = gene_mt.filter_cols(hl.literal(phecodes_keep).contains(gene_mt.phenocode))
    gene_mt = gene_mt.filter_rows(gene_mt.annotation == "pLoF")
    gene_mt = gene_mt.filter_entries(
        hl.any(lambda p: p < pval_threshold,
            [gene_mt.Pvalue_Burden])
    )
    gene_mt = gene_mt.filter_rows(hl.agg.count_where(hl.is_defined(gene_mt.entry)) > 0)
    gene_mt = gene_mt.filter_cols(hl.agg.count_where(hl.is_defined(gene_mt.entry)) > 0)

    if checkpoint_path is not None:
        gene_mt = gene_mt.naive_coalesce(n_partitions)
        gene_mt = gene_mt.checkpoint(checkpoint_path, overwrite=True)

    return gene_mt

def get_significant_genes(mt, 
                          save_path: str, 
                          n_partitions: int = 100, 
                          mode: str = 'multi'):
    """Extract non-sparse entries and return significant genes."""
    import hail as hl

    ht = mt.entries()
    ht = ht.key_by('gene_symbol','phenocode','coding').distinct().key_by()
    ht = ht.naive_coalesce(n_partitions)
    ht = ht.checkpoint(save_path, overwrite=True)

    gene_counts = ht.group_by(gene_symbol=ht.gene_symbol).aggregate(
        tot_count=hl.agg.count()
    )
    gene_counts = gene_counts.order_by(hl.desc("tot_count"))
    if mode == 'multi':
        gene_counts = gene_counts.filter(gene_counts.tot_count > 1)

    save_out_genes_txt = '.'.join(save_path.rsplit('.', 1)[:-1]) + f'_{mode}.txt'
    gene_counts.select("gene_symbol").export(save_out_genes_txt, header=False, delimiter=" ")
    plof_genes = list(gene_counts.aggregate(hl.agg.collect(gene_counts.gene_symbol)))
    
    return ht, plof_genes

def get_remaining_genes(plof_genes, results_prefix, overwrite=False):
    """
    Filter `plof_genes` down to those that don't already have a results CSV
    in `results_prefix`, unless `overwrite` is True.

    Parameters
    ----------
    plof_genes : list[str]
        Candidate genes to run.
    results_prefix : str
        GCS path prefix where per-gene outputs live, e.g.
        'gs://aou_amc/scallion/results_final/test/'. Each gene's result is
        expected at f"{results_prefix}{gene}.csv".
    overwrite : bool
        If True, skip the existence check and return the full gene list.

    Returns
    -------
    list[str]
        Genes still needing to be run.
    """
    import hail as hl

    if overwrite:
        print(f"Overwrite=True: running all {len(plof_genes)} genes.")
        return plof_genes

    if not hl.hadoop_exists(results_prefix):
        print(f"No existing results at {results_prefix}. Running all {len(plof_genes)} genes.")
        return plof_genes

    existing_files = hl.hadoop_ls(results_prefix)
    existing_genes = {
        os.path.basename(f['path'])[:-len('.csv')]
        for f in existing_files
        if f['path'].endswith('.csv')
    }

    remaining_genes = [g for g in plof_genes if g not in existing_genes]

    n_done = len(plof_genes) - len(remaining_genes)
    print(
        f"Found {n_done} completed genes out of {len(plof_genes)} in {results_prefix}. "
        f"{len(remaining_genes)} remaining."
    )

    return remaining_genes


def dedupe_genebass_vsm(df: pd.DataFrame, gene_symbol_to_ensg: dict,
                        gene_col: str = "gene", verbose: bool = True) -> pd.DataFrame:
    """
    One row per (variant, Genebass gene) for the Genebass x predictor merge.

    The predictor table has one row per (variant, Ensembl gene), so joining it to the Genebass
    variant list on chrom/pos/ref/alt copies a variant once per overlapping Ensembl gene
    (read-throughs such as LY75-CD302, the UGT1A and PCDH clusters, clone-named loci). The copies
    share the Genebass gene and every predictor value; only `ensg` differs.

    Per duplicated (variant, gene), keep in order of preference:
      1. the copy whose ensg is the gene's own ID (`gene_symbol_to_ensg`);
      2. else the ensg carrying the most of that gene's variants;
      3. else the lowest ensg.
    No variant is dropped.
    """
    key = ["chrom", "pos", "ref", "alt"]
    vsm_cols = [c for c in df.columns if c not in key + [gene_col, "ensg", "locus", "alleles"]]
    own_id = df[gene_col].map(gene_symbol_to_ensg)
    own = df.ensg.eq(own_id)
    n_gene_ensg = (df.drop_duplicates(key + [gene_col, "ensg"])
                     .groupby([gene_col, "ensg"]).size().rename("_n").reset_index())
    rank = df[[gene_col, "ensg"]].merge(n_gene_ensg, on=[gene_col, "ensg"], how="left")._n.to_numpy()

    order = (pd.DataFrame({"own": own.to_numpy(), "n": rank, "ensg": df.ensg.to_numpy()}, index=df.index)
               .sort_values(["own", "n", "ensg"], ascending=[False, False, True], kind="mergesort").index)
    out = df.loc[order].drop_duplicates(key + [gene_col]).sort_index()

    if verbose:
        dup = df[df.duplicated(key + [gene_col], keep=False)]
        dup_keys = dup.drop_duplicates(key + [gene_col])
        by_own = out.merge(dup_keys[key + [gene_col]], on=key + [gene_col]).pipe(
            lambda x: x.ensg.eq(x[gene_col].map(gene_symbol_to_ensg)).sum())
        print(f"genebass dedup: rows {len(df)} -> {len(out)} (-{len(df) - len(out)}); "
              f"{len(dup_keys)} duplicated (variant, gene) in {dup[gene_col].nunique()} genes, "
              f"{by_own} resolved by own ID, {len(dup_keys) - by_own} by dominant ensg")
    # nothing but ensg may differ between the copies, and nothing may be lost
    assert len(out) == len(df.drop_duplicates(key + [gene_col]))
    assert len(df.drop_duplicates(key + [gene_col] + vsm_cols)) == len(out), \
        "copies of a (variant, gene) differ in more than ensg"
    return out


def load_gene_symbol_to_ensg() -> dict:
    """Gene symbol -> Ensembl ID: the Genebass VEP map (process_data/build_references.py --gene-ids),
    with MISSING_GENE_IDS for the symbols it lacks."""
    from utils.resources import MISSING_GENE_IDS, get_processed_path

    ids = pd.read_csv(get_processed_path("gene_ids"), sep="\t")
    return {**MISSING_GENE_IDS, **dict(zip(ids.gene_symbol, ids.gene_id))}
