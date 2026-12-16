import argparse
import os
import tempfile
import urllib.request

import pandas as pd

from utils.io import open_file, path_exists
from utils.resources import (
    ALPHAMISSENSE_HG38,
    GENCODE_V29_URL,
    GENEBASS_VARIANT_MT,
    GENEBASS_VEP_HT,
    REQUESTER_PAYS_PROJECT,
    TMP_BUCKET,
    get_external_path,
    get_processed_path,
)

KEY = ["chrom", "pos", "ref", "alt"]


def exists(path, overwrite):
    if path_exists(path) and not overwrite:
        print(f"[i] {path} exists; use --overwrite to build it again.")
        return True
    return False


##################### GENE IDS #####################
def build_gene_ids(overwrite: bool = False):
    """Gene symbol -> Ensembl ID over the transcript consequences of the Genebass VEP table. A symbol
    with several IDs gets the lowest."""
    out = get_processed_path("gene_ids")
    if exists(out, overwrite):
        return
    import hail as hl

    hl.init(app_name="gene ids", idempotent=True, tmp_dir=TMP_BUCKET, default_reference="GRCh38",
            gcs_requester_pays_configuration=REQUESTER_PAYS_PROJECT)
    ht = hl.read_table(GENEBASS_VEP_HT)
    ht = ht.explode(ht.vep.transcript_consequences)
    ht = ht.key_by()
    ht = ht.select(
        gene_symbol=ht.vep.transcript_consequences.gene_symbol,
        gene_id=ht.vep.transcript_consequences.gene_id,
    )
    # the VEP annotation also carries RefSeq (numeric) gene IDs: keep the Ensembl ones
    ht = ht.filter(hl.is_defined(ht.gene_symbol) & ht.gene_id.startswith("ENSG"))
    ht = ht.group_by(ht.gene_symbol).aggregate(
        all_ids=hl.delimit(hl.sorted(hl.agg.collect_as_set(ht.gene_id)), ","),
    )
    ids = ht.to_pandas().sort_values("gene_symbol")
    ids.insert(1, "gene_id", ids.all_ids.str.split(",").str[0])
    ids["n_ids"] = ids.all_ids.str.count(",") + 1
    ids.to_csv(out, sep="\t", index=False)
    print(f"-> {out}  {len(ids):,} symbols, {(ids.n_ids > 1).sum():,} with several IDs")


##################### GENCODE #####################
def build_gencode(overwrite: bool = False):
    """Gene rows of the GENCODE v29 annotation: Ensembl ID (no version), name, type, position."""
    raw, out = get_external_path("gencode_v29_gtf"), get_processed_path("gencode_v29")
    if exists(out, overwrite):
        return
    with tempfile.TemporaryDirectory() as tmp:
        local = os.path.join(tmp, os.path.basename(raw))
        if path_exists(raw) and not overwrite:
            with open_file(raw, "rb") as f, open(local, "wb") as g:
                g.write(f.read())
        else:
            print(f"downloading {GENCODE_V29_URL} ...", flush=True)
            urllib.request.urlretrieve(GENCODE_V29_URL, local)
            with open(local, "rb") as f, open_file(raw, "wb") as g:
                g.write(f.read())
            print(f"-> {raw}")
        g = pd.read_csv(local, sep="\t", comment="#", header=None, usecols=[0, 2, 3, 4, 6, 8],
                        names=["chrom", "feature", "start", "end", "strand", "attr"])
    g = g[g.feature == "gene"].copy()
    g["gene_id"] = g.attr.str.extract(r'gene_id "([^".]+)')
    g["gene_name"] = g.attr.str.extract(r'gene_name "([^"]+)"')
    g["gene_type"] = g.attr.str.extract(r'gene_type "([^"]+)"')
    g = g.drop(columns="attr")
    g.to_parquet(out, index=False)
    print(f"-> {out}  {len(g):,} genes")


##################### PROTEIN BRIDGE #####################
def stream_filter(path, keys, chunksize=2_000_000, **read_kw):
    """Stream a large genomic table and keep the rows whose chrom/pos/ref/alt is in keys."""
    keyset = pd.MultiIndex.from_frame(keys[KEY])
    poss = set(keys.pos)
    out = []
    for i, ch in enumerate(pd.read_csv(path, chunksize=chunksize, low_memory=False, **read_kw)):
        ch = ch[ch.pos.isin(poss)]
        ch = ch[pd.MultiIndex.from_frame(ch[KEY]).isin(keyset)]
        out.append(ch)
        print(f"  {path.split('/')[-1]}: chunk {i}, kept {sum(len(o) for o in out)}", flush=True)
    return pd.concat(out, ignore_index=True)


def build_protein_bridge(overwrite: bool = False):
    """(chrom/pos/ref/alt, gene) -> one UniProt protein change. Every AlphaMissense row of the
    Genebass variants is read, then each (variant, gene) takes the gene's own protein (the most
    frequent one across the gene's variants), falling back to any protein of the variant."""
    out = get_processed_path("protein_bridge")
    if exists(out, overwrite):
        return
    gb = pd.read_csv(get_processed_path("genebass_vsm"), sep="\t", usecols=KEY + ["gene"])
    keys = gb[KEY].drop_duplicates()
    am = stream_filter(ALPHAMISSENSE_HG38, keys, skiprows=4, sep="\t", compression="gzip",
                       names=["chrom", "pos", "ref", "alt", "genome", "uniprot_id", "transcript_id",
                              "protein_variant", "am_pathogenicity", "am_class"],
                       usecols=["chrom", "pos", "ref", "alt", "uniprot_id", "protein_variant"])
    m = am.protein_variant.str.extract(r"^([A-Z])(\d+)([A-Z])$")
    am["wt"], am["prot_pos"], am["mt"] = m[0], m[1].astype(int), m[2]

    kg = gb[KEY + ["gene"]].drop_duplicates()
    x = kg.merge(am, on=KEY)
    gene_uni = x.groupby("gene").uniprot_id.agg(lambda s: s.mode().iloc[0])
    x["own"] = x.uniprot_id.eq(x.gene.map(gene_uni))
    x = (x.sort_values(["own", "uniprot_id"], ascending=[False, True], kind="mergesort")
          .drop_duplicates(KEY + ["gene"]).drop(columns="own").sort_values(KEY + ["gene"]))
    print(f"bridge: {len(x):,}/{len(kg):,} (variant, gene) rows ({len(x) / len(kg):.1%}), "
          f"{x.uniprot_id.nunique():,} proteins")
    x.to_parquet(out, index=False)
    print(f"-> {out}")


##################### GENEBASS VARIANT ANNOTATION #####################
def build_genebass_annotation(overwrite: bool = False):
    """Gene and annotation (pLoF, missense|LC, synonymous) of every row of the Genebass variant results."""
    out = get_processed_path("genebass_variant_annotation")
    if exists(out, overwrite):
        return
    import hail as hl

    hl.init(app_name="Genebass variant annotation", idempotent=True, tmp_dir=TMP_BUCKET, default_reference="GRCh38",
            gcs_requester_pays_configuration=REQUESTER_PAYS_PROJECT)
    ht = hl.read_matrix_table(GENEBASS_VARIANT_MT).rows()
    ht = ht.select(
        "gene", "annotation",
        markerID=hl.str(ht.locus.contig) + ":" + hl.str(ht.locus.position) + "_" + ht.alleles[0] + "/" + ht.alleles[1],
    )
    ht.key_by().drop("locus", "alleles").export(out)
    print(f"-> {out}")


##################### PROTEIN LEVELS (HAWKES ET AL. 2025) #####################
def protein_genes(protein: str):
    """Gene symbols of an Olink assay name (lower case; a complex joins its genes with '_')."""
    return protein.upper().split("_")


def build_hawkes_cis_variants(overwrite: bool = False):
    """
    pLoF, missense and synonymous variants of each gene with their effect on the gene's own protein (Hawkes et al.
    2025, EUR, MAC >= 5), in the columns Scallion reads, plus AlphaMissense for the checks. One row per variant x gene
    x protein. Synonymous variants are a control: no antibody-binding effect, only what a haplotype carries.
    """
    out = get_processed_path("hawkes_cis_variants")
    if exists(out, overwrite):
        return
    print("reading the Hawkes rows at Genebass variants ...", flush=True)
    h = pd.read_csv(get_external_path("hawkes_single_eur_exome"), sep=" ",
                    usecols=["CHR", "POS", "REF", "ALT", "ALTFREQ", "N", "BETA", "SE", "LOG10P", "PROTEIN"])
    h["markerID"] = "chr" + h.CHR.astype(str) + ":" + h.POS.astype(str) + "_" + h.REF + "/" + h.ALT
    print(f"  {len(h):,} rows, {h.PROTEIN.nunique():,} proteins")

    print("reading the Genebass annotation ...", flush=True)
    a = pd.read_csv(get_processed_path("genebass_variant_annotation"), sep="\t", compression="gzip")
    a = a[a.annotation.isin(["pLoF", "missense", "synonymous"])].drop_duplicates(["markerID", "gene"])

    # own protein only: the variant's Genebass gene is one of the assay's genes
    m = h.merge(a, on="markerID", how="inner")
    own = [g in protein_genes(p) for g, p in zip(m.gene, m.PROTEIN)]
    m = m[own].copy()
    m["AF"] = m.ALTFREQ
    m["AC"] = (2 * m.N * m.ALTFREQ).round().astype(int)
    m = m.rename(columns={"PROTEIN": "protein"})

    print("adding AlphaMissense ...", flush=True)
    v = pd.read_csv(get_processed_path("genebass_vsm"), sep="\t",
                    usecols=["gene", "chrom", "pos", "ref", "alt", "AM"])
    v["markerID"] = v.chrom + ":" + v.pos.astype(str) + "_" + v.ref + "/" + v.alt
    v = v.drop_duplicates(["markerID", "gene"])[["markerID", "gene", "AM"]]
    m = m.merge(v, on=["markerID", "gene"], how="left")

    cols = ["markerID", "gene", "protein", "annotation", "BETA", "SE", "AC", "AF", "N", "LOG10P", "AM"]
    m[cols].to_csv(out, sep="\t", index=False)
    print(f"-> {out}  {len(m):,} rows, {m.gene.nunique():,} genes, {m.protein.nunique():,} proteins")
    print(m.groupby("annotation").agg(rows=("markerID", "size"), genes=("gene", "nunique")))


def build_hawkes_lead_common(overwrite: bool = False):
    """Strongest common (MAF >= 1%) variant of each protein among all its EUR single variants (1 Mb around the
    gene): a rare variant on the same haplotype can carry part of its effect."""
    out = get_processed_path("hawkes_lead_common")
    if exists(out, overwrite):
        return
    # the header of the file lacks the ID column of its rows
    names = ["CHR", "POS", "ID", "REF", "ALT", "ALTFREQ", "N", "BETA", "SE", "LOG10P", "PROTEIN"]
    best, n_rows = [], 0
    for c in pd.read_csv(get_external_path("hawkes_single_eur"), sep=" ", header=0, names=names, chunksize=2_000_000,
                         usecols=["CHR", "POS", "REF", "ALT", "ALTFREQ", "BETA", "SE", "LOG10P", "PROTEIN"]):
        n_rows += len(c)
        c = c[(c.ALTFREQ >= 0.01) & (c.ALTFREQ <= 0.99)]
        best.append(c.loc[c.groupby("PROTEIN").LOG10P.idxmax()])
        print(f"  {n_rows:,} rows read", flush=True)
    b = pd.concat(best).sort_values("LOG10P", ascending=False).drop_duplicates("PROTEIN")
    b["markerID"] = "chr" + b.CHR.astype(str) + ":" + b.POS.astype(str) + "_" + b.REF + "/" + b.ALT
    b = b.rename(columns={"PROTEIN": "protein", "ALTFREQ": "lead_AF", "BETA": "lead_BETA", "SE": "lead_SE",
                          "LOG10P": "lead_LOG10P", "markerID": "lead_markerID", "CHR": "lead_CHR", "POS": "lead_POS"})
    cols = ["protein", "lead_markerID", "lead_CHR", "lead_POS", "lead_AF", "lead_BETA", "lead_SE", "lead_LOG10P"]
    b[cols].to_csv(out, sep="\t", index=False)
    print(f"-> {out}  {len(b):,} proteins; lead LOG10P quantiles "
          f"{b.lead_LOG10P.quantile([.1, .25, .5, .75, .9]).round(1).tolist()}")


def main(args):
    if args.gene_ids:
        build_gene_ids(args.overwrite)
    if args.gencode:
        build_gencode(args.overwrite)
    if args.protein_bridge:
        build_protein_bridge(args.overwrite)
    if args.genebass_annotation:
        build_genebass_annotation(args.overwrite)
    if args.hawkes_cis_variants:
        build_hawkes_cis_variants(args.overwrite)
    if args.hawkes_lead_common:
        build_hawkes_lead_common(args.overwrite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reference tables from raw public sources")
    parser.add_argument("--gene-ids", action="store_true", help="Gene symbol -> Ensembl ID (Hail).")
    parser.add_argument("--gencode", action="store_true", help="GENCODE v29 gene names.")
    parser.add_argument("--protein-bridge", action="store_true",
                        help="Variant -> UniProt residue (needs the Genebass x predictor table).")
    parser.add_argument("--genebass-annotation", action="store_true",
                        help="Gene and annotation of every Genebass variant (Hail).")
    parser.add_argument("--hawkes-cis-variants", action="store_true",
                        help="pLoF, missense and synonymous effects on the gene's own protein (Hawkes et al. 2025), "
                             "in the columns Scallion reads.")
    parser.add_argument("--hawkes-lead-common", action="store_true",
                        help="Strongest common variant of each protein (Hawkes et al. 2025).")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not (args.gene_ids or args.gencode or args.protein_bridge or args.genebass_annotation
            or args.hawkes_cis_variants or args.hawkes_lead_common):
        parser.error("choose at least one step")
    main(args)
