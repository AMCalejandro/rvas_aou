import argparse
import sys

import polars as pl

MAC = 20                                     # UKBBGym: minor allele count of the rare variants
MIN_VARIANTS = 100                           # UKBBGym: a pair needs more rare variants than this
CATEGORIES = ["missense", "genetic_diversity", "gnomad", "conservation"]     # tool categories of the missense class
JOIN = ["chrom", "pos", "ref", "alt", "region"]
MIN_VARIANTS_DOMAIN = 50                     # UKBBGym: variants a side of a structural split needs more than
DOMAIN_EXPRS = {"ted_domain": pl.col("ted_domain") == True,          # noqa: E712 (polars expression)
                "plddt_structured": pl.col("plddt") >= 70}
PATHOGENIC, BENIGN = ["Pathogenic", "Likely_pathogenic"], ["Benign", "Likely_benign"]
MIN_CLINVAR = 5                              # UKBBGym: pathogenic and benign variants a gene needs, each
NEW_CLINVAR = ["scallionML"]                 # our column of the ClinVar score file


def main(args):
    # UKBBGym's own functions, from its clone (run this script with the python of its environment)
    sys.path.insert(0, args.ukbbgym_repo)
    from utils.variant_filtering import (build_variant_filters, derived_schema, gene_trait_tool_correlations,
                                         load_config, load_variant_class, merge_new_score, pick_annos,
                                         scan_variants)

    config_dir = f"{args.ukbbgym_repo}/configs"
    cfg, all_annos = load_config(config_dir, "config_correlations.yaml")
    master = args.master
    if args.scores:
        # the new scores, joined on variant and gene and registered as missense tools with direction +1
        master, new = merge_new_score(args.master, args.scores, out_path=args.merged, on=JOIN)
        cfg = pl.concat([cfg, pl.DataFrame(
            [{"category": "missense", "annotation": c, "color": "#e6194b", "label": c, "annotation_dir": 1}
             for c in new], schema=cfg.schema)])
        all_annos = all_annos + new
        print(f"new tools: {new}", flush=True)

    vc = load_variant_class(config_dir, "missense")
    lf = scan_variants(master, vc, only_snps=True, only_clinvar=False, exclude_clinvar=False)
    annos = pick_annos(cfg, all_annos, CATEGORIES, derived_schema(master))
    if args.out:
        # same calls and parameters as genebass/analysis/correlations.ipynb
        c = gene_trait_tool_correlations(lf, MAC, annos, cfg, CATEGORIES, MIN_VARIANTS)
        c = c.drop_nans().drop_nulls(subset=["corr_beta"])
        c.write_parquet(args.out)
        print(f"{c.height:,} rows, {c['annotation'].n_unique()} tools, "
              f"{c.select('region', 'phenotype').unique().height} gene-trait pairs -> {args.out}", flush=True)
        summ = (c.group_by("annotation", "label").agg(n_pairs=pl.len(), mean_corr_beta=pl.col("corr_beta").mean())
                 .sort("mean_corr_beta", descending=True))
        if args.baseline_only:
            with pl.Config(tbl_rows=-1, tbl_width_chars=200):
                print(summ)
    if args.out_domains:
        domains(lf, annos, cfg, gene_trait_tool_correlations, args.out_domains)
    if args.out_clinvar:
        clinvar_auroc(args.clinvar, args.clinvar_scores, vc, cfg, build_variant_filters, args.out_clinvar)


# ---------------------------------------------------------------------------
# inside and outside structured regions (genebass/analysis/protein_domains_correlations.ipynb)
# ---------------------------------------------------------------------------
def domains(lf, annos, cfg, gene_trait_tool_correlations, out):
    """Per gene-trait pair, tool and side of the split, the rank correlation over the rare missense SNVs of that
    side; same calls and parameters as the notebook (a side needs more than MIN_VARIANTS_DOMAIN variants)."""
    parts = []
    for name, expr in DOMAIN_EXPRS.items():
        c = gene_trait_tool_correlations(lf.with_columns(in_domain=expr), MAC, annos, cfg, CATEGORIES,
                                         MIN_VARIANTS_DOMAIN, extra_group_cols=("in_domain",))
        c = c.drop_nulls(subset=["in_domain", "corr_beta"]).filter(pl.col("corr_beta").is_not_nan())
        parts.append(c.select("region", "phenotype", "annotation", "in_domain", "n_variants", "corr_beta")
                      .with_columns(domain_type=pl.lit(name)))
        print(f"{name}: {c.height:,} rows, {c.select('region', 'phenotype').unique().height} gene-trait pairs",
              flush=True)
    pl.concat(parts).write_parquet(out)
    print(f"-> {out}", flush=True)


# ---------------------------------------------------------------------------
# per-gene ClinVar auROC (genebass/analysis/other_benchmarks/clinvar_spearman_scatterplot.ipynb)
# ---------------------------------------------------------------------------
def clinvar_auroc(clinvar_path, scores_path, vc, cfg, build_variant_filters, out):
    """Per gene and tool, the auROC of pathogenic or likely pathogenic against benign or likely benign missense
    SNVs of UKBBGym's ClinVar table, as the notebook computes it (rank-sum identity, variants a tool does not score
    left out for that tool, gnomAD frequencies set to 0 where absent)."""
    lf = pl.scan_parquet(clinvar_path)
    if scores_path:
        new = pl.scan_parquet(scores_path).select(JOIN + NEW_CLINVAR).unique(subset=JOIN, keep="first")
        lf = lf.join(new, on=JOIN, how="left")
        cfg = pl.concat([cfg, pl.DataFrame(
            [{"category": "missense", "annotation": c, "color": "#e6194b", "label": c, "annotation_dir": 1}
             for c in NEW_CLINVAR if c not in cfg["annotation"]], schema=cfg.schema)])
    lf = lf.filter(*build_variant_filters(vc, only_snps=True))
    names = lf.collect_schema().names()
    selected = cfg.filter(pl.col("category").is_in(CATEGORIES))["annotation"].to_list()
    annos = [a for a in selected if a in names]
    gnomad = [a for a in annos if a in cfg.filter(pl.col("category") == "gnomad")["annotation"].to_list()]
    d = (lf.select(["id", "region", "clinical_significance"] + annos)
           .with_columns([pl.col(c).fill_null(0) for c in gnomad]).collect())
    sig = d["clinical_significance"].fill_null("")
    patho, benign = pl.Series([False] * d.height), pl.Series([False] * d.height)
    for lab in PATHOGENIC:
        patho = patho | sig.str.contains(lab, literal=True)
    for lab in BENIGN:
        benign = benign | sig.str.contains(lab, literal=True)
    d = d.with_columns(is_patho=patho.cast(pl.Int8)).filter(patho | benign)
    print(f"ClinVar missense SNVs: {d.height:,} ({int(d['is_patho'].sum()):,} pathogenic or likely pathogenic), "
          f"{d['region'].n_unique():,} genes; tools {len(annos)}", flush=True)
    for a in NEW_CLINVAR if scores_path else []:
        print(f"  {a}: scored {d[a].is_not_null().sum():,} of {d.height:,}", flush=True)
    long = (d.unpivot(index=["id", "region", "is_patho"], on=annos, variable_name="annotation", value_name="raw")
             .drop_nulls("raw").drop_nans("raw")
             .join(cfg.select("annotation", "annotation_dir"), on="annotation", how="left")
             .with_columns(score=pl.col("raw").cast(pl.Float64) * pl.col("annotation_dir").cast(pl.Float64)))
    a = (long.with_columns(rank=pl.col("score").rank("average").over(["region", "annotation"]))
             .group_by(["region", "annotation"])
             .agg(n_patho=pl.col("is_patho").sum(), n_total=pl.len(),
                  rank_sum_patho=(pl.col("rank") * pl.col("is_patho")).sum())
             .with_columns(n_benign=pl.col("n_total") - pl.col("n_patho"))
             .filter(pl.col("n_patho") >= MIN_CLINVAR, pl.col("n_benign") >= MIN_CLINVAR)
             .with_columns(auroc=(pl.col("rank_sum_patho") - pl.col("n_patho") * (pl.col("n_patho") + 1) / 2)
                           / (pl.col("n_patho") * pl.col("n_benign"))))
    a.select("region", "annotation", "n_patho", "n_benign", "auroc").write_parquet(out)
    print(f"{a.height:,} rows, {a['region'].n_unique():,} genes, {a['annotation'].n_unique()} tools -> {out}",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Per gene-trait pair and tool rank correlations of the UKBBGym Genebass setup, computed by "
                    "UKBBGym's code, with the scores of benchmark.py --ukbbgym-scores added as tools.")
    parser.add_argument("--ukbbgym-repo", required=True, help="Clone of gagneurlab/ukbbgym")
    parser.add_argument("--master", required=True, help="UKBBGym master table")
    parser.add_argument("--scores",
                        help="Score file of benchmark.py --ukbbgym-scores; without it, UKBBGym's tools only")
    parser.add_argument("--merged", help="Where the master table with the new scores is written")
    parser.add_argument("--out", help="Per-pair correlations (parquet)")
    parser.add_argument("--out-domains", help="Per-pair correlations inside and outside structured regions")
    parser.add_argument("--clinvar", help="UKBBGym ClinVar table (other_benchmarks/clinvar_annotated.parquet)")
    parser.add_argument("--clinvar-scores", help="Score file of benchmark.py --ukbbgym-clinvar-scores")
    parser.add_argument("--out-clinvar", help="Per-gene ClinVar auROC of every tool (parquet)")
    parser.add_argument("--baseline-only", action="store_true", help="Print the per-tool means")
    main(parser.parse_args())
