import argparse

import pandas as pd

from utils.processing import filter_gene_matrix, get_significant_genes
from utils.resources import (
    GENEBASS_GENE_MT,
    GENEBASS_PHENO_COR_HT,
    GENEBASS_VARIANT_MT,
    MAX_REF_MAF,
    PLOF_PVALUE_THRESHOLD,
    REQUESTER_PAYS_PROJECT,
    TMP_BUCKET,
    get_processed_path,
    get_scallion_gene_list_path,
    get_scallion_gene_pairs_path,
    get_scallion_gene_table_path,
)

# Read-through genes whose missense variants all lie in the coding sequence of other genes. Not run.
EXCLUDE = {
    "AC013477.2": "read-through: all missense variants lie in the coding sequence of TRIM2 or MND1",
    "AL121900.1": "read-through: all missense variants lie in the coding sequence of DTD1",
}
PAIR_COLS = ["gene_symbol", "gene_id", "phenocode", "coding", "modifier", "trait_type", "description",
             "coding_description", "category", "Pvalue_Burden", "BETA_Burden", "SE_Burden"]


def init_hail():
    import hail as hl          # only the first two steps need Hail

    hl.init(app_name="scallion inputs", idempotent=True, default_reference="GRCh38",
            gcs_requester_pays_configuration=REQUESTER_PAYS_PROJECT, tmp_dir=TMP_BUCKET)
    return hl


# ---------------------------------------------------------------------------
# gene-trait pairs
# ---------------------------------------------------------------------------
def select_pairs(mode: str = "single", overwrite: bool = False):
    """Gene-trait pairs with a significant pLoF burden association, and the list of genes to score."""
    hl = init_hail()

    out_pairs = get_scallion_gene_pairs_path()
    if hl.hadoop_exists(out_pairs) and not overwrite:
        print(f"[i] {out_pairs} exists; use --overwrite to select again.")
        return
    gene_mt = filter_gene_matrix(GENEBASS_GENE_MT, GENEBASS_PHENO_COR_HT, pval_threshold=PLOF_PVALUE_THRESHOLD)
    ht, genes = get_significant_genes(gene_mt, out_pairs, mode=mode)
    print(f"{ht.count()} gene-trait pairs; {len(genes)} genes in {get_scallion_gene_list_path(mode)}")


# ---------------------------------------------------------------------------
# export from Genebass
# ---------------------------------------------------------------------------
def export_regions(overwrite: bool = False):
    """Selected genes with their Genebass interval, and the single-variant rows inside them."""
    hl = init_hail()

    out_genes = get_scallion_gene_table_path("selected_genes")
    out_rows = get_scallion_gene_table_path("region_variants")
    out_pairs = get_scallion_gene_table_path("gene_pairs")
    if hl.hadoop_exists(out_rows) and not overwrite:
        print(f"[i] {out_rows} exists; use --overwrite to export again.")
        return

    ht = hl.read_table(get_scallion_gene_pairs_path())
    pairs = ht.key_by()
    # through pandas: Table.export would round the P values and effects to five digits
    with hl.hadoop_open(out_pairs, "w") as f:
        pairs.select(*[c for c in PAIR_COLS if c in pairs.row]).to_pandas().to_csv(f, sep="\t", index=False)

    genes = ht.group_by(ht.gene_symbol, ht.gene_id).aggregate(
        intervals=hl.agg.collect_as_set(ht.interval), n_traits=hl.agg.count())
    genes = genes.checkpoint(f"{TMP_BUCKET}/scallion_gene_table/selected_genes.ht", overwrite=True)
    n_multi = genes.aggregate(hl.agg.count_where(hl.len(genes.intervals) != 1))
    print(f"selected genes: {genes.count()}; genes without exactly one interval: {n_multi}")
    g = genes.annotate(interval=genes.intervals.find(lambda x: True)).drop("intervals")
    g.annotate(interval=hl.str(g.interval.start.contig) + ":" + hl.str(g.interval.start.position) + "-"
               + hl.str(g.interval.end.position)).export(out_genes)

    rows = hl.read_matrix_table(GENEBASS_VARIANT_MT).rows()
    sel = g.collect()
    rows = hl.filter_intervals(rows, [r.interval for r in sel])
    by_iv = hl.literal([hl.Struct(interval=r.interval, gene_symbol=r.gene_symbol, gene_id=r.gene_id) for r in sel],
                       dtype=hl.tarray(hl.tstruct(interval=hl.tinterval(hl.tlocus("GRCh38")),
                                                  gene_symbol=hl.tstr, gene_id=hl.tstr)))
    rows = rows.annotate(sel=by_iv.filter(lambda x: x.interval.contains(rows.locus)))
    rows = rows.explode("sel").key_by()
    rows = rows.select(selected_gene=rows.sel.gene_symbol, selected_gene_id=rows.sel.gene_id,
                       markerID=rows.markerID, gene=rows.gene, annotation=rows.annotation,
                       AF=rows.call_stats.AF, AC=rows.call_stats.AC)
    rows.export(out_rows)


# ---------------------------------------------------------------------------
# gene table and audits
# ---------------------------------------------------------------------------
def build_table():
    genes = pd.read_csv(get_scallion_gene_table_path("selected_genes"), sep="\t").rename(columns={"interval": "region"})
    assert genes.gene_symbol.is_unique, "a gene symbol is selected twice"
    rows = pd.read_csv(get_scallion_gene_table_path("region_variants"), sep="\t", compression="gzip")
    rows = rows[rows.annotation.isin(["missense", "pLoF"])]

    v29 = pd.read_parquet(get_processed_path("gencode_v29"))
    v29 = v29[v29.feature == "gene"].assign(gene_id=lambda d: d.gene_id.str.split(".").str[0])
    v29_name = v29.drop_duplicates("gene_id").set_index("gene_id").gene_name
    genes["symbol_v29"] = genes.gene_id.map(v29_name)

    # labels present in each gene's region
    lab = rows.groupby(["selected_gene", "gene", "annotation"]).size().unstack("annotation", fill_value=0)
    lab = lab.reindex(columns=["missense", "pLoF"], fill_value=0).reset_index()

    recs, audit = [], []
    for g in genes.itertuples():
        l = lab[lab.selected_gene == g.gene_symbol]
        own = l[l.gene == g.gene_symbol]
        old = l[(l.gene == g.symbol_v29) & (g.symbol_v29 != g.gene_symbol)]
        aliases = [g.gene_symbol] + ([g.symbol_v29] if len(old) else [])
        acc = l[l.gene.isin(aliases)]
        other = l[~l.gene.isin(aliases)].sort_values("pLoF", ascending=False)
        recs.append({"gene_symbol": g.gene_symbol, "gene_id": g.gene_id, "region": g.region,
                     "aliases": ",".join(aliases), "include": g.gene_symbol not in EXCLUDE,
                     "note": EXCLUDE.get(g.gene_symbol, "")})
        audit.append({"gene_symbol": g.gene_symbol, "gene_id": g.gene_id, "n_traits": g.n_traits,
                      "symbol_v29": g.symbol_v29,
                      "missense_own_label": int(own.missense.sum()), "plof_own_label": int(own.pLoF.sum()),
                      "missense_v29_label": int(old.missense.sum()), "plof_v29_label": int(old.pLoF.sum()),
                      "missense_accepted": int(acc.missense.sum()), "plof_accepted": int(acc.pLoF.sum()),
                      "missense_other_labels": int(other.missense.sum()), "plof_other_labels": int(other.pLoF.sum()),
                      "other_labels": ";".join(f"{r.gene}:{r.missense}m/{r.pLoF}p" for r in other.head(6).itertuples())})
    table, audit = pd.DataFrame(recs), pd.DataFrame(audit)
    table.to_csv(get_scallion_gene_table_path("gene_table"), sep="\t", index=False)
    audit.to_csv(get_scallion_gene_table_path("label_audit"), sep="\t", index=False)

    # pLoF variants above the reference ceiling (row-level allele frequency; the run uses the
    # per-trait frequency, which differs only by which participants have the trait)
    alias = dict(zip(table.gene_symbol, table.aliases.str.split(",")))
    accepted = pd.Series([r.gene in alias[r.selected_gene] for r in rows.itertuples()], index=rows.index)
    pl = rows[(rows.annotation == "pLoF") & accepted].copy()
    pl["maf"] = pl.AF.where(pl.AF <= 0.5, 1 - pl.AF)
    fa = pl.groupby("selected_gene").agg(n_plof=("markerID", "size"), n_above_ceiling=("maf", lambda x: int((x > MAX_REF_MAF).sum())),
                                         max_maf=("maf", "max"))
    top = pl.sort_values("maf").groupby("selected_gene").tail(1).set_index("selected_gene")
    fa["most_common_plof"] = top.markerID
    fa = fa.reset_index().rename(columns={"selected_gene": "gene_symbol"}).sort_values("max_maf", ascending=False)
    fa.to_csv(get_scallion_gene_table_path("frequency_audit"), sep="\t", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print(f"{len(table)} genes; {int(table.include.sum())} to run; excluded: {list(EXCLUDE)}")
    print(f"symbol differs from GENCODE v29 for {(audit.symbol_v29 != audit.gene_symbol).sum()} genes "
          f"({audit.symbol_v29.isna().sum()} IDs absent from v29)")
    two = table[table.aliases.str.contains(",")]
    print(f"\ngenes with variants under the v29 symbol ({len(two)}):")
    print(audit[audit.gene_symbol.isin(two.gene_symbol)][["gene_symbol", "symbol_v29", "missense_own_label", "plof_own_label",
                                                         "missense_v29_label", "plof_v29_label"]].to_string(index=False))
    print(f"\ngenes with no accepted pLoF rows: {sorted(audit[audit.plof_accepted == 0].gene_symbol)}")
    print(f"genes with no accepted missense rows: {sorted(audit[audit.missense_accepted == 0].gene_symbol)}")
    print(f"\ngenes with a pLoF variant above {MAX_REF_MAF:.0%} ({(fa.n_above_ceiling > 0).sum()}):")
    print(fa[fa.n_above_ceiling > 0].to_string(index=False))


def main(args):
    if args.select_pairs:
        select_pairs(args.scallion_mode, args.overwrite)
    if args.export_regions:
        export_regions(args.overwrite)
    if args.build_table:
        build_table()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inputs of the scallion run: gene-trait pairs and gene table.")
    parser.add_argument("--select-pairs", action="store_true",
                        help="Select the gene-trait pairs with a significant pLoF burden association (Hail)")
    parser.add_argument("--scallion-mode", type=str, choices=["multi", "single"], default="single",
                        help="Genes to score: every gene with a significant pLoF trait (single, default) "
                             "or only genes with more than one (multi)")
    parser.add_argument("--export-regions", action="store_true",
                        help="Export the selected genes, their Genebass intervals and the variants inside (Hail)")
    parser.add_argument("--build-table", action="store_true",
                        help="Build the gene table and the audits from the exported files")
    parser.add_argument("--overwrite", action="store_true", help="Select and export again when the files exist")
    main(parser.parse_args())
