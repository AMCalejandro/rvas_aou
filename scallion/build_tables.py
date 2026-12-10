import argparse
import glob
import json
import os
import subprocess

import numpy as np
import pandas as pd

from utils.io import ensure_parent_dir, is_gcs_path, open_file
from utils.plotting import wilson
from utils.resources import (
    AM_BENIGN,
    AM_PATH,
    AT_PRIOR_KL,
    CLASS_COLS,
    FIT_ALPHA,
    GNOMAD_CONSTRAINT,
    GOF_LIKE,
    HQ_LR_SPREAD,
    HQ_STRICT_LR_SPREAD,
    LOCAL_CACHE,
    LOGPDF_COLS,
    MAX_REL_JITTER,
    PLOF_LIKE,
    SCALLION_RUN,
    SCORE,
    VSM_COLS,
    get_processed_path,
    get_scallion_gene_table_path,
    get_scallion_run_path,
    get_scallion_table_path,
)
from utils.scallion import (
    DELTA,
    apply_scallion_qc,
    load_annotated,
    load_eb_prior,
    load_scores,
    marker_id,
    posterior,
)

KEY = ["chrom", "pos", "ref", "alt"]
# Gene ID under which the predictor table (process_data/merge_with_vsms.py) holds the variants of a
# gene, where it is not the Genebass gene ID.
VSM_GENE_ID = {"PINX1": "ENSG00000254093", "UGT1A5": "ENSG00000288705"}
PER_PRIOR = ["scallion_mean", "scallion_prob_lof_like", "scallion_var", "scallion_kl_to_prior", "scallion_at_prior"]
BASE_COLS = ["markerID", "gene_symbol", "mean_AC", "traits_used", "lr_spread", "hq", "hq_strict",
             "scallion_llr"] + LOGPDF_COLS
SCORES_VSM_COLS = (KEY + ["mean_AC", "gene_symbol", "ensembl_id", "scallion_llr", "traits_used", "lr_spread", "hq",
                          "hq_strict"]
                   + [p + "_eb" for p in PER_PRIOR] + ["ensg"] + VSM_COLS)
PCSK9_VARIANTS = ["N157K", "R46L", "E40K"]          # Fig. 1b: LoF-like, partial, opposite
CLASS = ["LoF-like (δ=+1)", "partial LoF (δ=+0.5)", "null (δ=0)", "partial opposite (δ=−0.5)", "opposite (δ=−1)"]


# ---------------------------------------------------------------------------
# empirical-Bayes prior, ClinVar
# ---------------------------------------------------------------------------
def fit_eb(L, n_iter=500, tol=1e-10):
    """Empirical-Bayes prior: EM for the mixture weights given fixed class log-likelihoods."""
    w = np.full(L.shape[1], 1.0 / L.shape[1])
    for _ in range(n_iter):
        w_new = posterior(L, w).mean(0)
        w_new = np.clip(w_new, 1e-6, None)
        w_new /= w_new.sum()
        if np.abs(w_new - w).max() < tol:
            break
        w = w_new
    return w_new


def kl_to_prior(P, w):
    """KL(posterior || prior) per variant."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nansum(np.where(P > 0, P * np.log(P / w), 0.0), axis=1)


def load_clinvar():
    """ClinVar missense SNVs with a B/LB/LP/P assertion; y = 1 for P/LP."""
    cv = pd.read_csv(get_processed_path("clinvar_vsm"), sep="\t", low_memory=False)
    cv = cv[cv.category == "Missense"].copy()
    cv["markerID"] = marker_id(cv)
    cv["y"] = cv.CLNSIG_mapped.isin(["Pathogenic", "Likely_pathogenic"]).astype(int)
    return cv.drop_duplicates("markerID")


# ---------------------------------------------------------------------------
# per-gene files of the run
# ---------------------------------------------------------------------------
def fetch_run(analysis_name: str, overwrite: bool = False):
    """
    Local folder with the per-gene files of a run: scores/{gene}.csv, status/{gene}.tsv,
    inputs/{gene}_{missense,plof,plof_variants,pcor}.tsv. Copied from the bucket once.
    """
    run = get_scallion_run_path(analysis_name).rstrip("/")
    if not is_gcs_path(run):
        return {"scores": run, "status": f"{run}/status", "inputs": f"{run}/inputs"}
    local = os.path.join(LOCAL_CACHE, "scallion", "runs", analysis_name)
    dirs = {sub: os.path.join(local, sub) for sub in ("scores", "status", "inputs")}
    for sub, pattern in (("scores", f"{run}/*.csv"), ("status", f"{run}/status/*.tsv"),
                         ("inputs", f"{run}/inputs/*.tsv")):
        if os.path.isdir(dirs[sub]) and os.listdir(dirs[sub]) and not overwrite:
            continue
        os.makedirs(dirs[sub], exist_ok=True)
        subprocess.run(["gsutil", "-q", "-m", "cp", pattern, dirs[sub] + "/"], check=True)
    return dirs


def read_all(pattern, **kw):
    files = sorted(glob.glob(pattern))
    return pd.concat([pd.read_csv(f, sep="\t", low_memory=False, **kw) for f in files], ignore_index=True), len(files)


def add_scores(df, w, suffix=""):
    """Score and its companions under the prior w."""
    L = df[LOGPDF_COLS].to_numpy(float)
    P = posterior(L, w)
    m = P @ DELTA
    df["scallion_mean" + suffix] = m
    df["scallion_prob_lof_like" + suffix] = P[:, 0] + P[:, 1]
    df["scallion_var" + suffix] = P @ DELTA ** 2 - m ** 2
    df["scallion_kl_to_prior" + suffix] = kl_to_prior(P, w)
    df["scallion_at_prior" + suffix] = df["scallion_kl_to_prior" + suffix] < AT_PRIOR_KL
    return df


# ---------------------------------------------------------------------------
# score tables
# ---------------------------------------------------------------------------
def build_scores(analysis_name: str, overwrite: bool = False):
    raw = fetch_run(analysis_name, overwrite)
    ensure_parent_dir(get_scallion_table_path("run_status"))
    pd.set_option("display.width", 250)

    # --- outcome of every selected gene ---
    genes = pd.read_csv(get_scallion_gene_table_path("gene_table"), sep="\t")
    status, _ = read_all(os.path.join(raw["status"], "*.tsv"))
    st = genes.merge(status.drop(columns=["gene_id", "region", "aliases"]), on="gene_symbol", how="left")
    st.loc[~st.include, "status"] = "not_run"
    st["status"] = st.status.fillna("no_status_file")
    st.to_csv(get_scallion_table_path("run_status"), sep="\t", index=False)
    print(f"== outcome of the {len(st)} selected genes =="); print(st.status.value_counts().to_string())
    print(st[st.status != "scored"][["gene_symbol", "status", "n_missense_variants", "n_plof_variants",
                                     "n_plof_variants_used", "n_traits_with_reference", "note"]].to_string(index=False))

    ref = pd.concat([pd.read_csv(f, sep="\t", dtype={"key": str}).assign(gene_symbol=os.path.basename(f)[:-len("_plof.tsv")])
                     for f in sorted(glob.glob(os.path.join(raw["inputs"], "*_plof.tsv")))], ignore_index=True)
    ref.to_csv(get_scallion_table_path("plof_reference"), sep="\t", index=False)

    # --- scores and prior ---
    sc, n_files = read_all(os.path.join(raw["scores"], "*.csv"))
    sc.to_csv(get_scallion_table_path("concatenated"), sep="\t", index=False)
    # a variant is kept when it was scored, its goodness-of-fit P value is at least FIT_ALPHA and no
    # covariance needed material regularization
    sc = apply_scallion_qc(sc, fit_alpha=FIT_ALPHA, max_rel_jitter_thresh=MAX_REL_JITTER)
    qc = {"rows": int(len(sc)), "genes_with_file": int(n_files), "not_scored": int((~sc.qc_scored).sum()),
          "poor_fit": int((sc.qc_scored & ~sc.qc_fit_pass).sum()),
          "numeric_unstable": int((sc.qc_scored & ~sc.qc_numeric_pass).sum()), "pass": int(sc.qc_pass.sum())}
    sc = sc[sc.qc_pass & sc[LOGPDF_COLS].notna().all(axis=1)].reset_index(drop=True)
    assert sc.markerID.is_unique, "a variant is scored under two genes"
    qc["genes_pass"] = int(sc.gene_symbol.nunique())
    print(f"\nscores and QC: {qc}; regularized rows kept: {int(sc.regularized.sum())}")
    L = sc[LOGPDF_COLS].to_numpy(float)
    w_eb = fit_eb(L)
    print("EB prior (delta = +1, +0.5, 0, -0.5, -1):", np.round(w_eb, 5), "mean", round(float(w_eb @ DELTA), 5))

    sc["lr_spread"] = L.max(1) - L.min(1)
    sc["hq"], sc["hq_strict"] = sc.lr_spread >= HQ_LR_SPREAD, sc.lr_spread >= HQ_STRICT_LR_SPREAD
    sc["scallion_llr"] = sc.logpdf_lof - sc.logpdf_null
    sc = add_scores(sc, w_eb, "_eb")
    sc[BASE_COLS + [p + "_eb" for p in PER_PRIOR]].to_csv(
        get_scallion_table_path("concatenated_qc"), sep="\t", index=False)
    with open_file(get_scallion_table_path("priors"), "w") as f:
        json.dump({"delta_order": DELTA.tolist(), "priors": {"eb": w_eb.tolist()},
                   "prior_means": {"eb": float(w_eb @ DELTA)},
                   "hq_filter": f"lr_spread >= {HQ_LR_SPREAD}", "hq_strict_filter": f"lr_spread >= {HQ_STRICT_LR_SPREAD}",
                   "at_prior": f"KL(posterior||prior) < {AT_PRIOR_KL}",
                   "source": get_scallion_run_path(analysis_name),
                   "qc": qc, "n_variants": int(len(sc)), "n_genes": int(sc.gene_symbol.nunique()),
                   "n_informative": int(sc.hq.sum())}, f, indent=2)

    # --- predictors ---
    x = sc.markerID.str.extract(r"(?P<chrom>chr\w+):(?P<pos>\d+)_(?P<ref>[ACGT]+)/(?P<alt>[ACGT]+)")
    assert x.notna().all().all()
    sc[KEY] = x
    sc["pos"] = sc.pos.astype(int)
    sc["ensembl_id"] = sc.gene_symbol.map(VSM_GENE_ID).fillna(sc.gene_symbol.map(genes.set_index("gene_symbol").gene_id))
    print("loading the predictor table ...", flush=True)
    vsm = pd.read_csv(get_processed_path("genebass_vsm"), sep="\t", usecols=KEY + ["ensg"] + VSM_COLS)
    m = sc.merge(vsm.rename(columns={"ensg": "ensembl_id"}), on=KEY + ["ensembl_id"], how="inner")
    assert not m.duplicated(KEY).any()
    m["ensg"] = m.ensembl_id
    m[SCORES_VSM_COLS].to_csv(get_scallion_table_path("scores_vsm"), sep="\t", index=False)
    lost = sc[~sc.markerID.isin(m.markerID)].gene_symbol.value_counts()
    print(f"with predictors under the same gene ID: {len(m)} of {len(sc)} variants, {m.gene_symbol.nunique()} of "
          f"{sc.gene_symbol.nunique()} genes; informative {int(m.hq.sum())}")
    print("genes losing every variant at the predictor match:", sorted(set(sc.gene_symbol) - set(m.gene_symbol)))
    print("largest losses:", lost.head(8).to_dict())


# ---------------------------------------------------------------------------
# annotated table and gene summary
# ---------------------------------------------------------------------------
def annotate():
    df = load_scores()
    qc = pd.read_csv(get_scallion_table_path("concatenated_qc"), sep="\t",
                     usecols=["markerID"] + LOGPDF_COLS).drop_duplicates("markerID")
    n0 = len(df)
    df = df.merge(qc, on="markerID", how="left")
    assert len(df) == n0 and df[LOGPDF_COLS].notna().all().all()
    post = posterior(df[LOGPDF_COLS].to_numpy(float), load_eb_prior())
    # the table's stored score must be reproduced by re-applying the EB prior
    assert np.abs(post @ DELTA - df[SCORE]).max() < 5e-3
    for j, name in enumerate(CLASS_COLS):
        df[name] = post[:, j]
    df["map_class"] = np.array(CLASS)[post.argmax(1)]

    # the bridge has one row per (variant, Genebass gene): take the row of the scored gene, else any
    bridge = pd.read_parquet(get_processed_path("protein_bridge"),
                             columns=KEY + ["gene", "protein_variant", "prot_pos", "uniprot_id"])
    bridge = bridge.merge(df[KEY + ["gene_symbol"]], on=KEY)
    bridge = (bridge.assign(own=bridge.gene.eq(bridge.gene_symbol))
                    .sort_values("own", ascending=False, kind="mergesort").drop_duplicates(KEY))
    df = df.merge(bridge[KEY + ["protein_variant", "prot_pos", "uniprot_id"]], on=KEY, how="left")
    cv = load_clinvar()[["markerID", "CLNSIG_mapped", "CLNREVSTAT_numeric", "y"]]
    df = df.merge(cv, on="markerID", how="left")
    assert len(df) == n0
    print(f"variants {len(df):,}  genes {df.gene_symbol.nunique()}  HQ {df.hq.sum():,}  "
          f"protein-annotated {df.prot_pos.notna().sum():,}  ClinVar-labelled {df.y.notna().sum():,} "
          f"(P/LP {int(df.y.sum()):,})")
    df.to_parquet(get_scallion_table_path("annotated"), index=False)

    gp = pd.read_csv(get_scallion_gene_table_path("gene_pairs"), sep="\t")
    traits = gp.groupby("gene_symbol").agg(
        n_traits=("phenocode", "size"),
        top_trait=("Pvalue_Burden", lambda s: gp.loc[s.idxmin(), "description"]),
        min_p_plof=("Pvalue_Burden", "min"))
    hq = df[df.hq]
    g = df.groupby("gene_symbol").agg(n_variants=("markerID", "size"), frac_hq=("hq", "mean"),
                                      ensg=("ensembl_id", "first"))
    g["n_hq"] = hq.groupby("gene_symbol").size()
    g["mean_score_hq"] = hq.groupby("gene_symbol")[SCORE].mean()
    g["frac_lof_like_hq"] = hq.groupby("gene_symbol")[SCORE].apply(lambda s: (s > PLOF_LIKE).mean())
    g["n_lof_like_hq"] = hq.groupby("gene_symbol")[SCORE].apply(lambda s: (s > PLOF_LIKE).sum())
    g["frac_opposite_hq"] = hq.groupby("gene_symbol")[SCORE].apply(lambda s: (s < GOF_LIKE).mean())
    g["n_opposite_hq"] = hq.groupby("gene_symbol")[SCORE].apply(lambda s: (s < GOF_LIKE).sum())
    g["expected_lof_like_mass"] = df.groupby("gene_symbol").apply(
        lambda x: (x.p_lof + x.p_partial_lof).mean(), include_groups=False)
    g = g.join(traits, how="left")

    con = pd.read_csv(GNOMAD_CONSTRAINT, sep="\t",
                      usecols=["gene", "gene_id", "mane_select", "mis.oe", "mis.z_score", "lof.pLI",
                               "lof.oe_ci.upper"], low_memory=False)
    con = con[con.mane_select.astype(str).str.lower() == "true"].drop_duplicates("gene_id")
    g = g.reset_index().merge(con.rename(columns={"gene_id": "ensg", "mis.oe": "mis_oe", "mis.z_score": "mis_z",
                                                  "lof.pLI": "pLI", "lof.oe_ci.upper": "loeuf"})
                              .drop(columns=["gene", "mane_select"]), on="ensg", how="left")
    g.to_csv(get_scallion_table_path("gene_summary"), sep="\t", index=False)
    print(f"gene summary: {len(g)} genes, {g.n_traits.notna().sum()} with trait list, "
          f"{g.mis_z.notna().sum()} with gnomAD constraint")


# ---------------------------------------------------------------------------
# tables of single figure panels
# ---------------------------------------------------------------------------
def pcsk9_per_trait(analysis_name: str):
    """Fig. 1b: per-trait missense estimates of three PCSK9 variants and the combined pLoF effect, as scored."""
    run = get_scallion_run_path(analysis_name).rstrip("/")
    read = lambda name: pd.read_csv(f"{run}/inputs/PCSK9_{name}.tsv", sep="\t", dtype={"key": str})
    df = load_annotated(columns=["markerID", "gene_symbol", "protein_variant", SCORE, "traits_used", "mean_AC"])
    v = df[(df.gene_symbol == "PCSK9") & df.protein_variant.isin(PCSK9_VARIANTS)]
    assert len(v) == len(PCSK9_VARIANTS)
    gp = pd.read_csv(get_scallion_gene_table_path("gene_pairs"), sep="\t", dtype={"phenocode": str, "coding": str})
    gp = gp[gp.gene_symbol == "PCSK9"].assign(key=lambda d: d.phenocode + "_" + d.coding.fillna(""))
    gp["trait"] = np.where(gp.coding_description.notna(), gp.description + ": " + gp.coding_description.astype(str),
                           gp.description)
    t = (read("missense").merge(v, on="markerID")
         .merge(read("plof")[["key", "BETA_meta", "SE_meta"]], on="key", how="left")
         .merge(gp[["key", "trait", "trait_type"]], on="key", how="left"))
    # as the scorer (run_scallion.compute_scallion_scores): a trait is used when both estimates are finite
    # and both standard errors positive; SE = 0 is Genebass's P value underflow
    t["used"] = (np.isfinite(t.BETA) & np.isfinite(t.SE) & (t.SE > 0) & np.isfinite(t.BETA_meta) & (t.SE_meta > 0))
    t["note"] = np.where(t.SE == 0, "SE = 0, not used by the score", "")
    assert (t.groupby("protein_variant").used.sum() == t.groupby("protein_variant").traits_used.first()).all()
    t = t.assign(order=t.protein_variant.map({p: i for i, p in enumerate(PCSK9_VARIANTS)})).sort_values(["order", "key"])
    cols = ["gene_symbol", "protein_variant", "markerID", SCORE, "traits_used", "mean_AC", "key", "trait",
            "trait_type", "BETA", "SE", "AC", "BETA_meta", "SE_meta", "used", "note"]
    t[cols].to_csv(get_scallion_table_path("pcsk9_per_trait"), sep="\t", index=False, float_format="%.17g")
    print(t[cols].drop(columns=["markerID", "trait"]).round(3).to_string(index=False))


def clinvar_by_am_class():
    """Extended Data Fig. 2c: pathogenic share of classified informative variants within each AlphaMissense class,
    LoF-like (score above PLOF_LIKE) against the other variants, with Wilson intervals."""
    df = load_annotated(columns=["gene_symbol", "hq", SCORE, "AM", "y"])
    d = df[df.hq & df.y.notna() & df.AM.notna()].copy()
    d["am_class"] = np.where(d.AM < AM_BENIGN, "likely benign", np.where(d.AM > AM_PATH, "likely pathogenic", "ambiguous"))
    d["group"] = np.where(d[SCORE] > PLOF_LIKE, "LoF-like", "other")
    rows = []
    for c in ["likely benign", "ambiguous", "likely pathogenic"]:
        for grp in ["LoF-like", "other", "all"]:
            x = d[(d.am_class == c) & ((d.group == grp) | (grp == "all"))]
            k, n = int(x.y.sum()), len(x)
            lo, hi = wilson(k, n)
            rows.append(dict(am_class=c, group=grp, n=n, n_path=k, pct_path=k / n * 100, wilson_lo=lo * 100,
                             wilson_hi=hi * 100, n_genes=x.gene_symbol.nunique(),
                             n_genes_path=x[x.y == 1].gene_symbol.nunique()))
    t = pd.DataFrame(rows)
    t.to_csv(get_scallion_table_path("clinvar_by_am_class"), sep="\t", index=False)
    print(t.round(2).to_string(index=False))


def main(args):
    if args.build_scores:
        build_scores(args.analysis_name, args.overwrite)
    if args.annotate:
        annotate()
    if args.pcsk9_per_trait:
        pcsk9_per_trait(args.analysis_name)
    if args.clinvar_by_am_class:
        clinvar_by_am_class()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scallion score tables.")
    parser.add_argument("--build-scores", action="store_true", help="QC, empirical-Bayes prior, scores, predictors")
    parser.add_argument("--annotate", action="store_true", help="Annotated variant table and gene summary")
    parser.add_argument("--pcsk9-per-trait", action="store_true",
                        help="Fig. 1b table: per-trait estimates of three PCSK9 variants (reads the run inputs)")
    parser.add_argument("--clinvar-by-am-class", action="store_true",
                        help="Extended Data Fig. 2c table: ClinVar share within AlphaMissense classes")
    parser.add_argument("--analysis-name", type=str, default=SCALLION_RUN,
                        help="Name of the scoring run (scallion/runs/{analysis-name}/)")
    parser.add_argument("--overwrite", action="store_true", help="Copy the per-gene files of the run again")
    main(parser.parse_args())
