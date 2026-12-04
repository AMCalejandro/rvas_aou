import argparse
import sys

import numpy as np
import pandas as pd

from utils.io import open_file, path_exists
from utils.resources import (
    AXAOU_ANCESTRIES,
    get_axaou_report_path,
    get_axaou_results_path,
    get_curated_path,
)

ALPHA = 2.5e-6                     # exome-wide threshold of a gene-trait pair
FPR = 1e-4                         # matched null false-positive rate of the arm comparison
PLOF_SUPPORT_P = 0.05              # pLoF test in the direction of the missense test below this: pLoF-supported
NULL_OE_P = (1e-3, 1e-4)           # P values at which observed / expected null genes are reported
ROOTS = ["META"] + AXAOU_ANCESTRIES
ARMS = ["AM_PCT", "SML_PCT"]
ARM_LABELS = {"AM_PCT": "AlphaMissense_percentile", "SML_PCT": "scallionML_percentile"}
# row order of the categories of the phenotype table in Supplementary Table 4
CATEGORIES = ["lab_measurement", "physical_measurement", "mcc2_phecodex", "r_drug", "pfhh_survey", "mhwb_survey"]


# ---------------------------------------------------------------------------
# input / output
# ---------------------------------------------------------------------------
def report_path(phenotype_set, name):
    return get_axaou_report_path(phenotype_set, name)


def table_path(phenotype_set, name):
    return get_axaou_results_path("tables", f"{phenotype_set}/{name}")


def read_tsv(path, **kw):
    with open_file(path) as f:
        return pd.read_csv(f, sep="\t", **kw)


def write_tsv(df, path, **kw):
    with open_file(path, "w") as f:
        df.to_csv(f, sep="\t", **kw)
    print(f"[table] {path}", flush=True)


def read_parquet(path, **kw):
    with open_file(path, "rb") as f:
        return pd.read_parquet(f, **kw)


def skip(path, overwrite):
    """True (and say so) when the first output of a step exists and --overwrite is not set."""
    if not overwrite and path_exists(path):
        print(f"exists, skipped (use --overwrite): {path}", flush=True)
        return True
    return False


# ---------------------------------------------------------------------------
# AlphaMissense against scallionML: discovery reports of each arm
# ---------------------------------------------------------------------------
def load_arm_report(phenotype_set, arm, root):
    """Candidates, null gene table and matched-FPR thresholds of one arm x root; None if the report is absent."""
    d = report_path(phenotype_set, f"scallionml/{arm}/{root}_calibrated")
    if not path_exists(f"{d}/c_matched_fpr.tsv"):
        return None
    cand = read_parquet(f"{d}/candidates_weighted.parquet")
    null = read_parquet(f"{d}/gene_table_null_weighted.parquet")
    fpr = read_tsv(f"{d}/c_matched_fpr.tsv")
    fpr = fpr[(fpr.method == "weighted") & np.isclose(fpr.fpr, FPR)].set_index("trait_type")
    return cand, null, fpr


def arm_summary(phenotype_set):
    """Per arm x root, real phenotypes only for hits:
      null o/e      observed / expected null genes, calibrated combined and missense p, at 1e-3 and 1e-4
      alpha hits    combined p < 2.5e-6 (calibrated p)
      FPR hits      combined p below the report's own matched-FPR threshold (null quantile 1e-4, per trait type)
      pLoF-sup      FPR hits whose pLoF test leans the missense way (p_plof_dir < PLOF_SUPPORT_P); also genes
    Returns the summary table and the FPR-hit pairs and pLoF-supported genes of each (root, arm)."""
    rows, hitsets, plofgenes = [], {}, {}
    for root in ROOTS:
        for arm in ARMS:
            x = load_arm_report(phenotype_set, arm, root)
            if x is None:
                print(f"missing {arm} {root}", file=sys.stderr)
                continue
            cand, null, fpr = x
            r = dict(root=root, arm=arm)
            for col, tag in (("p_comb_cct", "comb"), ("p_mis_cct", "mis")):
                p = null[col].dropna()
                for t in NULL_OE_P:
                    r[f"null_oe_{tag}_{t:g}"] = round((p < t).sum() / (len(p) * t), 2)
            r["null_hits_alpha"] = int((null.p_comb_cct < ALPHA).sum())
            kind = cand.kind.map({"quantitative": "quantitative", "binary": "binary"})
            thr = kind.map(fpr.threshold.to_dict()).astype(float)
            hit = cand.p_comb_cct < thr
            for k in ("quantitative", "binary"):
                rep = int(fpr.real_hits.get(k, -1))
                got = int((hit & (kind == k)).sum())
                r[f"fpr_hits_{k[:5]}"] = got
                if rep != got:
                    print(f"WARN {arm} {root} {k}: report says {rep} FPR hits, recomputed {got}", file=sys.stderr)
            r["fpr_hits"] = int(hit.sum())
            r["alpha_hits"] = int((cand.p_comb_cct < ALPHA).sum())
            sup = hit & (cand.p_plof_dir < PLOF_SUPPORT_P)
            r["plof_sup_assoc"] = int(sup.sum())
            r["plof_sup_genes"] = cand.loc[sup, "gene_id"].nunique()
            r["fpr_hit_genes"] = cand.loc[hit, "gene_id"].nunique()
            rows.append(r)
            hitsets[(root, arm)] = set(zip(cand.loc[hit, "pheno"], cand.loc[hit, "gene_id"]))
            plofgenes[(root, arm)] = set(cand.loc[sup, "gene_id"])
    return pd.DataFrame(rows), hitsets, plofgenes



def arm_comparison_s300(overwrite=False):
    """AM_PCT vs SML_PCT (FlexRV) on the S300 phenotypes. Overlap of FPR hits (gene x phenotype) between the two
    arms, and of pLoF-supported genes, per root."""
    out = table_path("s300", "scallionml_compare/summary.tsv")
    if skip(out, overwrite):
        return
    t, hitsets, plofgenes = arm_summary("s300")
    write_tsv(t, out, index=False)
    ov = []
    for root in ROOTS:
        if not all((root, a) in hitsets for a in ARMS):
            continue
        A, S = (hitsets[(root, a)] for a in ARMS)
        gA, gS = (plofgenes[(root, a)] for a in ARMS)
        ov.append(dict(root=root, both=len(A & S), AM_only=len(A - S), SML_only=len(S - A),
                       plof_genes_both=len(gA & gS), plof_genes_AM_only=len(gA - gS),
                       plof_genes_SML_only=len(gS - gA)))
    o = pd.DataFrame(ov)
    write_tsv(o, table_path("s300", "scallionml_compare/overlap_fpr1e-4.tsv"), index=False)
    pd.set_option("display.width", 250)
    print(t.to_string(index=False))
    print()
    print(o.to_string(index=False))

# ---------------------------------------------------------------------------
# Supplementary Tables 4 (phenotypes and cells) and 5 (arm comparison), S300
# ---------------------------------------------------------------------------
def report_phenotypes(arm, root):
    """Phenotype table of one arm x root report (pipeline-written: kind, n_cases, case_frac)."""
    return read_tsv(report_path("s300", f"scallionml/{arm}/{root}_calibrated/phenotypes.tsv"),
                    dtype={"pheno": str}).set_index("pheno")


def pheno_counts(ph):
    """Real (quantitative, binary) and null phenotypes of one report."""
    n = {k: int((ph.kind == k).sum()) for k in ("quantitative", "binary", "null_continuous", "null_binary")}
    return dict(real_phenotypes_in_report=n["quantitative"] + n["binary"], quantitative_in_report=n["quantitative"],
                binary_in_report=n["binary"], null_phenotypes_in_report=n["null_continuous"] + n["null_binary"])


def arm_root_row(arm, root):
    """One row of Supplementary Table 5, recomputed from the row-level report tables. The matched-FPR threshold is
    the FPR quantile of the calibrated null p_comb_cct over the nulls of the matched-FPR pool (null_fpr_pool of the
    report's phenotypes.tsv, set by discovery.py), per trait type; hits are real pairs below it."""
    d = report_path("s300", f"scallionml/{arm}/{root}_calibrated")
    cand = read_parquet(f"{d}/candidates_weighted.parquet", columns=["pheno", "gene_id", "kind", "p_comb_cct",
                                                                     "p_plof_dir"])
    null = read_parquet(f"{d}/gene_table_null_weighted.parquet", columns=["pheno", "p_comb_cct", "p_mis_cct"])
    ph = report_phenotypes(arm, root)
    in_pool = ph.null_fpr_pool.astype(bool)
    pools = {"quantitative": ph.index[in_pool & (ph.kind == "null_continuous")],
             "binary": ph.index[in_pool & (ph.kind == "null_binary")]}
    thr = {}
    for tt, pool in pools.items():
        nl = null[null.pheno.isin(pool)].p_comb_cct.dropna()
        thr[tt] = float(np.quantile(nl, FPR)) if len(nl) else np.nan
    hit = cand.p_comb_cct < cand.kind.map(thr).astype(float)
    sup = hit & (cand.p_plof_dir < PLOF_SUPPORT_P)
    r = dict(scope=root, arm=ARM_LABELS[arm], threshold_quantitative=f"{thr['quantitative']:.4g}",
             threshold_binary=f"{thr['binary']:.4g}", matched_hits=int(hit.sum()),
             matched_hits_quantitative=int((hit & (cand.kind == "quantitative")).sum()),
             matched_hits_binary=int((hit & (cand.kind == "binary")).sum()),
             matched_hit_genes=int(cand.loc[hit, "gene_id"].nunique()), plof_supported_associations=int(sup.sum()),
             plof_supported_genes=int(cand.loc[sup, "gene_id"].nunique()))
    r["hits_p_lt_2.5e-6"] = int((cand.p_comb_cct < ALPHA).sum())
    for col, tag in (("p_comb_cct", "combined"), ("p_mis_cct", "missense")):
        p = null[col].dropna()
        for t in NULL_OE_P:
            s = f"{t:.0e}".replace("e-0", "e-")
            r[f"null_oe_{tag}_{s}"] = f"{(p < t).sum() / (len(p) * t):.3f}"
    n_tests = int(null.p_comb_cct.notna().sum())
    r["null_hits_p_lt_2.5e-6"] = int((null.p_comb_cct < ALPHA).sum())
    r["null_hits_expected"] = f"{n_tests * ALPHA:.3f}"
    r["real_quantitative_phenotypes"] = int((ph.kind == "quantitative").sum())
    r["real_binary_phenotypes"] = int((ph.kind == "binary").sum())
    r["null_tests"] = n_tests
    return r


def supplementary_tables(overwrite=False):
    """Supplementary Table 4: run cells per ancestry (run matrix), phenotypes in each report, phenotypes per category.
    Supplementary Table 5: matched-FPR thresholds, hits, pLoF support and null calibration of AM_PCT and SML_PCT per
    scope."""
    out4 = table_path("s300", "supplementary_table4_phenotypes_cells.tsv")
    out5 = table_path("s300", "supplementary_table5_arm_comparison.tsv")
    if skip(out4, overwrite):
        return
    # ---- Table 4: cells of the run matrix (done = reused from V50), phenotypes in the AM_PCT reports
    m = read_tsv(get_curated_path("axaou_run_matrix"), dtype={"phenotype": str}).set_index("phenotype")
    pheno = read_tsv(get_curated_path("axaou_phenotypes"), dtype={"phenotype": str}).set_index("phenotype")
    if set(pheno.category.dropna()) != set(CATEGORIES):
        raise ValueError(f"categories of the phenotype table differ from CATEGORIES: {sorted(set(pheno.category.dropna()))}")
    vc = m.apply(pd.Series.value_counts).fillna(0).astype(int)
    rows = []
    for a in ROOTS[1:] + ["total"]:
        g = (lambda k: int(vc.loc[k].sum())) if a == "total" else (lambda k: int(vc.loc[k, a]) if k in vc.index else 0)
        r = dict(block="ancestry", level=a, cells_run=g("run"), cells_reused_v50=g("done"), cells_skipped=g("skip"),
                 cells_no_null_model=g("no_model"))
        r["cells_total"] = r["cells_run"] + r["cells_reused_v50"] + r["cells_skipped"] + r["cells_no_null_model"]
        r["cells_with_result"] = r["cells_run"] + r["cells_reused_v50"]
        if a != "total":
            r.update(pheno_counts(report_phenotypes("AM_PCT", a)))
        rows.append(r)
    rows.append(dict(block="ancestry", level="META", **pheno_counts(report_phenotypes("AM_PCT", "META"))))
    cat = pheno.category
    for k in CATEGORIES + ["all"]:
        sel = cat.notna() if k == "all" else cat == k
        rows.append(dict(block="category", level=k, n_phenotypes=int(sel.sum()),
                         n_quantitative=int((sel & (pheno.trait_type == "continuous")).sum()),
                         n_binary=int((sel & (pheno.trait_type == "binary")).sum()),
                         n_in_v50=int((sel & pheno.in_v50.astype(bool)).sum())))
    t4 = pd.DataFrame(rows)
    ints = [c for c in t4.columns if c not in ("block", "level")]
    t4[ints] = t4[ints].astype("Int64")
    write_tsv(t4, out4, index=False)
    # ---- Table 5: one row per scope x arm
    rows = []
    for root in ROOTS:
        for arm in ARMS:
            print(f"[supplementary] {arm} {root}", flush=True)
            rows.append(arm_root_row(arm, root))
    t5 = pd.DataFrame(rows)
    write_tsv(t5, out5, index=False)
    pd.set_option("display.width", 250)
    print(t4.to_string(index=False))
    print()
    print(t5.to_string(index=False))


def main(args):
    if args.arm_comparison or args.all:
        print("\n=== AlphaMissense vs scallionML arms, S300 ===", flush=True)
        arm_comparison_s300(args.overwrite)
    if args.supplementary_tables or args.all:
        print("\n=== Supplementary Tables 4 and 5, S300 ===", flush=True)
        supplementary_tables(args.overwrite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tables of the All of Us FlexRV runs on the S300 phenotypes from the discovery reports: "
                    "AlphaMissense percentile against scallionML percentile, Supplementary Tables 4 and 5.")
    parser.add_argument("--arm-comparison", action="store_true",
                        help="Null calibration, matched-FPR hits and overlap of the AlphaMissense and scallionML arms")
    parser.add_argument("--supplementary-tables", action="store_true",
                        help="Supplementary Table 4 (phenotypes and run cells) and 5 (arm comparison per scope); also "
                             "reads the run matrix and the phenotype table of external/axaou/")
    parser.add_argument("--all", action="store_true", help="Every step above")
    parser.add_argument("--overwrite", action="store_true", help="Rewrite tables that exist")
    main(parser.parse_args())
