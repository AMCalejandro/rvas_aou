import hail as hl
import pandas as pd
import numpy as np
import argparse
import hailtop.batch as hb
from numpy.linalg import LinAlgError
from scipy.special import gammaincc

from utils.processing import get_remaining_genes
from utils.resources import (
    GENEBASS_PHENO_COR_HT,
    GENEBASS_VARIANT_MT,
    MAX_REF_MAF,
    REQUESTER_PAYS_PROJECT,
    TMP_BUCKET,
    Z_AT_P0,
    get_scallion_gene_list_path,
    get_scallion_gene_pairs_path,
    get_scallion_gene_table_path,
    get_scallion_run_path,
)

# process_gene and everything it calls run on Hail Batch workers through j.call, which ships only the
# functions defined in this file. They must not use anything imported from utils in their bodies:
# paths and settings reach them as arguments.


# ---------------------------------------------------------------------------
# linear-algebra helpers
# ---------------------------------------------------------------------------
def _nearest_psd(A, eps=1e-12):
    """Project a symmetric matrix to the nearest PSD by clipping eigenvalues."""
    A = (A + A.T) / 2.0
    w, V = np.linalg.eigh(A)
    w = np.clip(w, a_min=eps, a_max=None)
    return (V * w) @ V.T

def _scaled_cov(v, P):
    """diag(v) @ P @ diag(v) without forming the diagonal matrices."""
    v = np.asarray(v, dtype=float)
    return (v[:, None] * P) * v[None, :]

def _chol_logdet(Sigma, abs_ridge=1e-10, rel_ridge=1e-6):
    """
    Robust Cholesky of a (near-)SPD matrix.

    Returns (L, logdet, event, rel_jitter) where event is one of:
        'none'       -> plain Cholesky succeeded, no regularization
        'jitter_abs' -> jitter added and abs_ridge was the binding term
        'jitter_rel' -> jitter added and rel_ridge * mean_diag was binding
        'psd'        -> jitter insufficient; nearest-PSD projection applied
    and rel_jitter = (jitter added) / (mean diagonal variance), i.e. the size of
    the correction relative to the data scale. rel_jitter << 1 is cosmetic;
    values approaching or exceeding ~1e-2 mean regularization is materially
    reshaping Sigma and eating signal.
    """
    k = Sigma.shape[0]
    Sigma = (Sigma + Sigma.T) / 2.0

    try:
        L = np.linalg.cholesky(Sigma)
        return L, 2.0 * np.sum(np.log(np.diag(L))), "none", 0.0
    except LinAlgError:
        pass

    diag = np.diag(Sigma)
    avg_var = np.mean(diag) if np.all(np.isfinite(diag)) else 1.0
    if not np.isfinite(avg_var) or avg_var <= 0:
        avg_var = 1.0
    rel_term = rel_ridge * avg_var
    jitter = max(abs_ridge, rel_term)
    binding = "jitter_abs" if abs_ridge >= rel_term else "jitter_rel"
    rel_jitter = jitter / avg_var

    try:
        L = np.linalg.cholesky(Sigma + jitter * np.eye(k))
        return L, 2.0 * np.sum(np.log(np.diag(L))), binding, rel_jitter
    except LinAlgError:
        Sigma = _nearest_psd(Sigma) + jitter * np.eye(k)
        L = np.linalg.cholesky(Sigma)
        return L, 2.0 * np.sum(np.log(np.diag(L))), "psd", rel_jitter

def _logpdf_quad_from_chol(diff, L, logdet):
    """Return (log-density, Mahalanobis quadratic form) for an MVN via Cholesky."""
    k = diff.shape[0]
    y = np.linalg.solve(L, diff)      # L y = diff
    quad = float(y @ y)
    logpdf = -0.5 * (k * np.log(2.0 * np.pi) + logdet + quad)
    return logpdf, quad

def _robust_maha(diff, w, V, rel_tol=1e-8):
    """
    Mahalanobis distance restricted to the well-supported eigen-subspace of Sigma.

    w, V come from eigh(Sigma). Eigen-directions with eigenvalue below
    rel_tol * max_eigenvalue are dropped (the data cannot constrain the fit
    there), which keeps the distance finite when Sigma is (near-)rank-deficient.
    Returns (quad, effective_rank). Use effective_rank as the chi-square dof.
    """
    wmax = w[-1]
    if not np.isfinite(wmax) or wmax <= 0:
        return np.nan, 0
    keep = w > rel_tol * wmax
    proj = V.T @ diff                 # coordinates in the eigenbasis
    quad = float(np.sum((proj[keep] ** 2) / w[keep]))
    return quad, int(np.count_nonzero(keep))

def _chi2_sf(x, dof):
    """Survival function of chi-square: P(X > x) for X ~ chi2(dof)."""
    if dof <= 0 or not np.isfinite(x):
        return np.nan
    return float(gammaincc(dof / 2.0, x / 2.0))


# ---------------------------------------------------------------------------
# Reference pLoF effect (constants in utils/resources.py)
# ---------------------------------------------------------------------------
#   MAX_REF_MAF  pLoF variants above this minor-allele frequency are left out of the reference. The
#                Genebass burden test that selects the gene-trait pairs used maxMAFforGroupTest = 0.01
#                (Karczewski et al. 2022, STAR Methods), so the reference describes the same variants.
#                Without it one common variant can carry all the weight (LPL S447X, 10%, gain of function).
#   Z_AT_P0      Genebass reports SE = 0 where the P value underflows to 0. Such a variant would get
#                infinite weight and turn the reference into NaN. Its SE is set to |BETA| / Z_AT_P0,
#                the largest SE compatible with P = 0 in double precision. Reference pLoF variants only.


def _trait_key(df):
    return df["phenocode"] + "_" + df["coding"].fillna("")


def bound_zero_se(df, z_at_p0=Z_AT_P0):
    """Replace SE = 0 (P underflowed to 0) by |BETA| / z_at_p0. Adds the flag column `se_bounded`."""
    df = df.copy()
    zero = (df["SE"] == 0) & np.isfinite(df["BETA"]) & (df["BETA"] != 0)
    df["se_bounded"] = zero
    df.loc[zero, "SE"] = df.loc[zero, "BETA"].abs() / z_at_p0
    return df


def build_plof_reference(var_plof, trait_keys, max_ref_maf=MAX_REF_MAF):
    """
    Reference pLoF effect per trait: inverse-variance-weighted mean of the single-variant pLoF effects.

    var_plof    one row per pLoF variant x trait: markerID, key, BETA, SE, AC, AF
    trait_keys  the traits of the gene, in the order the scorer uses; a trait with no usable pLoF
                variant gets NaN and is masked by the scorer
    max_ref_maf frequency ceiling on min(AF, 1 - AF), per trait (0.5 = no ceiling)

    Returns (reference, per_variant): the reference indexed by key with BETA_meta, SE_meta, n_variants
    and audit columns, and the input rows with the flags `above_maf`, `se_bounded`, `used`, `weight`.
    """
    v = var_plof.copy()
    v["maf"] = np.minimum(v["AF"], 1.0 - v["AF"])
    v["above_maf"] = v["maf"] > max_ref_maf
    v = bound_zero_se(v)
    v["used"] = ~v["above_maf"] & np.isfinite(v["BETA"]) & np.isfinite(v["SE"]) & (v["SE"] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        v["weight"] = np.where(v["used"], 1.0 / v["SE"] ** 2, 0.0)

    rows = []
    for key in trait_keys:
        t = v[v["key"] == key]
        u = t[t["used"]]
        row = {"key": key, "BETA_meta": np.nan, "SE_meta": np.nan, "n_variants": len(u),
               "n_variants_all": len(t), "n_above_maf": int(t["above_maf"].sum()),
               "n_se_bounded": int((t["se_bounded"] & t["used"]).sum()),
               "top_weight_share": np.nan, "top_variant": None, "top_AF": np.nan}
        if len(u):
            sw = u["weight"].sum()
            with np.errstate(divide="ignore", invalid="ignore"):
                row["BETA_meta"] = (u["BETA"] * u["weight"]).sum() / sw
                row["SE_meta"] = np.sqrt(1.0 / sw)
                top = u.loc[u["weight"].idxmax()]
                row["top_weight_share"] = top["weight"] / sw
            row["top_variant"], row["top_AF"] = top["markerID"], top["AF"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("key"), v


# ---------------------------------------------------------------------------
# VariantMT and pheno corr processing
# ---------------------------------------------------------------------------
def filter_variant_matrix(var_path: str, gene: str, pheno_coding_keys, save_path: str,
                          region: str = None, aliases=None):
    """
    Single-variant results of one gene for its traits: missense and pLoF variants, one row per
    variant x trait, as two pandas tables.

    region   "chr:start-end" (both ends included): the interval Genebass gives the gene, taken from the
             gene table. Without a region the gene is looked up by symbol in GENCODE v29
             (hl.experimental.get_gene_intervals), which fails for symbols renamed after v29 and returns
             another gene for reused symbols.
    aliases  gene labels accepted in the variant table. Genebass labels some variants with the earlier
             symbol of the gene (VARS for VARS1, HIST1H2BE for H2BC6, H2AFV for H2AZ2). Default: [gene].
    """
    var_mt = hl.read_matrix_table(var_path)
    aliases = list(aliases) if aliases else [gene]

    if region:
        intervals = [hl.parse_locus_interval(f"[{region}]", reference_genome='GRCh38')]
    else:
        intervals = hl.experimental.get_gene_intervals(gene_symbols=[gene], reference_genome='GRCh38')
    var_mt_filtered = hl.filter_intervals(var_mt, intervals)

    var_mt_filtered = var_mt_filtered.filter_cols(
        hl.literal(pheno_coding_keys).contains(
            hl.struct(phenocode=var_mt_filtered.phenocode, coding=var_mt_filtered.coding)
        )
    )

    missense_annots = ["missense"]
    plof_annots = ["pLoF"]
    var_mt_filtered = var_mt_filtered.filter_rows(
        hl.literal(aliases).contains(var_mt_filtered.gene)
        & (hl.literal(missense_annots + plof_annots).contains(var_mt_filtered.annotation))
    )
    var_mt_filtered_ht = var_mt_filtered.entries()
    var_mt_filtered_ht = var_mt_filtered_ht.naive_coalesce(10)
    var_mt_filtered_ht = var_mt_filtered_ht.checkpoint(save_path, overwrite=True)
    var_mt_filtered_ht = var_mt_filtered_ht.key_by()

    fields = ["markerID", "gene", "annotation", "phenocode", "coding", "BETA", "SE", "AC", "AF", "Pvalue"]
    variants = var_mt_filtered_ht.select(*fields).to_pandas()
    variants['key'] = _trait_key(variants)
    var_missense = variants[variants.annotation.isin(missense_annots)].drop(columns="annotation")
    var_plof = variants[variants.annotation.isin(plof_annots)].drop(columns="annotation")

    return var_mt_filtered_ht, var_missense.reset_index(drop=True), var_plof.reset_index(drop=True)

def get_gene_phenotype_correlations(gene_ht_path, phenos_cor_path: str, gene: str):
    """Get phenotype correlations for a given gene."""
    
    phenos_cor = hl.read_table(phenos_cor_path)
    ht = hl.read_table(gene_ht_path)

    # Code below is to work on the single phenotype case
    # phenos_cor = phenos_cor.filter(
    #     (phenos_cor.i_pheno == "2453") & (phenos_cor.i_coding == "") &
    #     (phenos_cor.j_pheno == "2453") & (phenos_cor.j_coding == "") 
    #     )
    # phenos_cor = phenos_cor.filter(
    #     (phenos_cor.i_pheno == "20002") & (phenos_cor.i_coding == "1473") &
    #     (phenos_cor.j_pheno == "20002") & (phenos_cor.j_coding == "1473") 
    # )

    b_plof = ht.filter(ht.gene_symbol == gene).key_by().select(
        "phenocode", "coding", "BETA_Burden"
    )

    pheno_coding_pairs = b_plof.select('phenocode', 'coding').collect()
    pheno_coding_set = {(row.phenocode, row.coding) for row in pheno_coding_pairs}
    phenos_cor = phenos_cor.filter(
        hl.literal(pheno_coding_set).contains((phenos_cor.i_pheno, phenos_cor.i_coding)) &
        hl.literal(pheno_coding_set).contains((phenos_cor.j_pheno, phenos_cor.j_coding))
    )
    
    phenos_cor_pairs_set = phenos_cor.aggregate(
        hl.agg.collect_as_set(
            hl.tuple([phenos_cor.i_pheno, phenos_cor.i_coding])
        ).union(
            hl.agg.collect_as_set(
                hl.tuple([phenos_cor.j_pheno, phenos_cor.j_coding])
            )
        )
    )
    
    missing_pheno_coding_pairs = pheno_coding_set - phenos_cor_pairs_set
    
    if missing_pheno_coding_pairs:
        print(f'There are missing phenotypes in the correlation matrix for {gene}')
        b_plof = b_plof.filter(
            ~hl.literal(missing_pheno_coding_pairs).contains(
                hl.tuple([b_plof.phenocode, b_plof.coding])
            )
        )
        
    pheno_coding_keys = b_plof.aggregate(
        hl.agg.collect_as_set(
            hl.struct(phenocode=b_plof.phenocode, coding=b_plof.coding)
        )
    )
    
    blof_pd = b_plof.to_pandas()
    blof_pd['key'] = blof_pd["phenocode"] + "_" + blof_pd["coding"].fillna("")

    pheno_corr_pd = phenos_cor.to_pandas()
    pheno_corr_pd["i_key"] = pheno_corr_pd["i_pheno"] + "_" + pheno_corr_pd["i_coding"].fillna("")
    pheno_corr_pd["j_key"] = pheno_corr_pd["j_pheno"] + "_" + pheno_corr_pd["j_coding"].fillna("")
    pivot_matrix = pheno_corr_pd.pivot_table(
        index="i_key", columns="j_key", values="entry", fill_value=0
    )
    
    return pheno_coding_keys, blof_pd, pivot_matrix

def compute_scallion_scores(
    gene: str,
    beta_lof: np.ndarray,                 # (T,)
    se_lof: np.ndarray,                   # (T,)
    P: np.ndarray,                        # (T, T) null trait-correlation
    missense_betas,                       # (N, T) DataFrame or ndarray
    missense_ses,                         # (N, T) or (T,)
    mask_missing: bool = True,
    min_traits: int = 3,
    delta_values=(+1.0, 0.0, -1.0, +0.5, -0.5),
    abs_ridge: float = 1e-10,
    rel_ridge: float = 1e-6,
    fit_dof=None,                         # dof for fit_pvalue; default k (traits used)
) -> pd.DataFrame:

    beta_lof = np.asarray(beta_lof, dtype=float)
    se_lof = np.asarray(se_lof, dtype=float)
    P = np.asarray(P, dtype=float)
    delta_values = np.asarray(delta_values, dtype=float)
    n_comp = delta_values.shape[0]

    # grab ids BEFORE converting betas
    if hasattr(missense_betas, "index"):
        snp_id = missense_betas.index.to_numpy()
    else:
        snp_id = np.arange(np.shape(missense_betas)[0])
    missense_betas = np.asarray(missense_betas, dtype=float)

    missense_ses = np.asarray(missense_ses, dtype=float)
    if missense_ses.ndim == 1:
        missense_ses = np.broadcast_to(missense_ses[None, :], missense_betas.shape)

    N, T = missense_betas.shape
    assert beta_lof.shape == (T,)
    assert se_lof.shape == (T,)
    assert P.shape == (T, T)

    # --- mixture prior over components -------------------------------------
    # Uniform: the run writes the five log-likelihoods, and the empirical-Bayes prior is fitted to
    # them and applied afterwards (scallion/build_tables.py).
    log_w = np.zeros(n_comp)

    P = (P + P.T) / 2.0
    gene_P_repaired = False
    
    try:
        np.linalg.cholesky(P + 1e-12 * np.eye(T))
    except LinAlgError:
        P = _nearest_psd(P, eps=1e-8)
        gene_P_repaired = True

    delta2 = delta_values ** 2
    uniq_d2 = np.unique(delta2)

    def _find(d):
        hits = np.where(np.isclose(delta_values, d))[0]
        return int(hits[0]) if hits.size else None

    i_lof, i_null, i_anti = _find(+1.0), _find(0.0), _find(-1.0)
    i_plof, i_panti = _find(+0.5), _find(-0.5)

    out = {
        "markerID": np.full(N, None, dtype=object),
        "gene_symbol": np.full(N, gene, dtype=object),
        "max_logpdf_raw": np.full(N, np.nan),
        "logpdf_lof": np.full(N, np.nan),
        "logpdf_partial_lof": np.full(N, np.nan),
        "logpdf_null": np.full(N, np.nan),
        "logpdf_partial_anti": np.full(N, np.nan),
        "logpdf_anti": np.full(N, np.nan),
        "scallion_llr": np.full(N, np.nan),
        "scallion_prob_lof": np.full(N, np.nan),
        "scallion_prob_lof_signed": np.full(N, np.nan),
        "scallion_prob_mixture": np.full(N, np.nan),
        "scallion_prob_mixture_var": np.full(N, np.nan),
        "alignment": np.full(N, np.nan),
        "traits_used": np.zeros(N, dtype=int),
        # --- QC / diagnostics ---
        "min_mahalanobis": np.full(N, np.nan),
        "fit_pvalue": np.full(N, np.nan),
        "effective_rank": np.zeros(N, dtype=int),
        "reg_abs_fired": np.zeros(N, dtype=int),
        "reg_rel_fired": np.zeros(N, dtype=int),
        "reg_psd_fired": np.zeros(N, dtype=int),
        "regularized": np.zeros(N, dtype=bool),
        "max_rel_jitter": np.zeros(N, dtype=float),
        "gene_P_repaired": np.full(N, gene_P_repaired, dtype=bool),
    }

    for i in range(N):
        out["markerID"][i] = snp_id[i]    # traceable even if skipped

        b = missense_betas[i, :]
        se = missense_ses[i, :]

        ok = (
            np.isfinite(b) & np.isfinite(se)
            & np.isfinite(beta_lof) & np.isfinite(se_lof)
            & (se > 0) & (se_lof > 0)
        )

        if mask_missing:
            idx = np.where(ok)[0]
        else:
            if not np.all(ok):
                continue
            idx = np.arange(T)

        k = idx.size
        if k < min_traits:
            continue

        b_i = b[idx]
        lof_i = beta_lof[idx]
        se_i = se[idx]
        se_lof_i = se_lof[idx]
        P_i = P[np.ix_(idx, idx)]

        # covariance factored once per distinct delta^2; track regularization
        S_miss = _scaled_cov(se_i, P_i)
        chol_cache = {}
        eig_cache = {}
        reg_events = []
        rel_jitters = []

        # Sigma = missense covariance + delta^2 * pLoF covariance: the uncertainty of the
        # reference pLoF effect enters scaled by delta^2
        S_lof = _scaled_cov(se_lof_i, P_i)
        for d2 in uniq_d2:
            Sig = S_miss + d2 * S_lof
            L, logdet, ev, rj = _chol_logdet(Sig, abs_ridge, rel_ridge)
            chol_cache[d2] = (L, logdet)
            eig_cache[d2] = np.linalg.eigh((Sig + Sig.T) / 2.0)  # (w, V)
            reg_events.append(ev)
            rel_jitters.append(rj)

        out["reg_abs_fired"][i] = sum(e == "jitter_abs" for e in reg_events)
        out["reg_rel_fired"][i] = sum(e == "jitter_rel" for e in reg_events)
        out["reg_psd_fired"][i] = sum(e == "psd" for e in reg_events)
        out["regularized"][i] = any(e != "none" for e in reg_events)
        out["max_rel_jitter"][i] = max(rel_jitters) if rel_jitters else 0.0

        # per-component log-density (Cholesky) and robust Mahalanobis (eigen)
        raw_lps = np.empty(n_comp)
        robust_quads = np.empty(n_comp)
        eff_ranks = np.empty(n_comp, dtype=int)
        for j in range(n_comp):
            L, logdet = chol_cache[delta2[j]]
            diff = b_i - delta_values[j] * lof_i
            raw_lps[j], _ = _logpdf_quad_from_chol(diff, L, logdet)
            we, Ve = eig_cache[delta2[j]]
            robust_quads[j], eff_ranks[j] = _robust_maha(diff, we, Ve)

        # goodness-of-fit: closest LoF-concordant hypothesis, on the
        # well-supported subspace (dof = effective rank of that component)
        jmin = int(np.argmin(robust_quads))
        d2_min = float(robust_quads[jmin])
        eff_dof = eff_ranks[jmin] if fit_dof is None else int(fit_dof)
        out["min_mahalanobis"][i] = d2_min
        out["effective_rank"][i] = eff_ranks[jmin]
        out["fit_pvalue"][i] = _chi2_sf(d2_min, eff_dof)

        # posterior over components (prior + likelihood)
        log_post = raw_lps + log_w
        shifted = log_post - np.max(log_post)
        probs = np.exp(shifted)
        probs_sum = probs.sum()
        if probs_sum == 0 or not np.isfinite(probs_sum):
            continue
        probs /= probs_sum

        scallion_i = float(np.sum(probs * delta_values))
        var_scallion_i = float(np.sum(probs * (delta_values - scallion_i) ** 2))

        denom = np.linalg.norm(b_i) * np.linalg.norm(lof_i)
        align = float((b_i @ lof_i) / denom) if denom > 0 else np.nan

        out["max_logpdf_raw"][i] = float(np.max(raw_lps))
        if i_lof is not None:
            out["logpdf_lof"][i] = raw_lps[i_lof]
            out["scallion_prob_lof"][i] = probs[i_lof]
        if i_null is not None:
            out["logpdf_null"][i] = raw_lps[i_null]
        if i_anti is not None:
            out["logpdf_anti"][i] = raw_lps[i_anti]
        if i_plof is not None:
            out["logpdf_partial_lof"][i] = raw_lps[i_plof]
        if i_panti is not None:
            out["logpdf_partial_anti"][i] = raw_lps[i_panti]
        if i_lof is not None and i_null is not None:
            out["scallion_llr"][i] = raw_lps[i_lof] - raw_lps[i_null]
        if i_lof is not None and i_anti is not None:
            out["scallion_prob_lof_signed"][i] = probs[i_lof] - probs[i_anti]

        out["scallion_prob_mixture"][i] = scallion_i
        out["scallion_prob_mixture_var"][i] = var_scallion_i
        out["alignment"][i] = align
        out["traits_used"][i] = k

    return pd.DataFrame(out)



def process_gene(
    gene: str,
    gene_ht_path,
    phenos_cor_path: str,
    var_path: str,
    results_prefix: str,
    rel_ridge: float = 1e-6,
    min_traits: int = 1,
    region: str = None,
    aliases=None,
    gene_id: str = None,
    max_ref_maf: float = MAX_REF_MAF,
):
    """Run full pipeline for a single gene.

    Parameters
    ----------
    rel_ridge : float
        Relative ridge regularization term. Passed through to compute_scallion_scores.
    min_traits : int
        Minimum number of traits required per gene. Passed through to
        compute_scallion_scores.
    region, aliases, gene_id : from the gene table (see filter_variant_matrix).
    max_ref_maf : frequency ceiling of the reference pLoF variants (see build_plof_reference).

    Outputs, under results_prefix
    -----------------------------
    {gene}.csv                       scores (only when the gene could be scored)
    status/{gene}.tsv                one row: what happened to the gene and why
    inputs/{gene}_missense.tsv       missense estimates as scored (variant x trait)
    inputs/{gene}_plof_variants.tsv  every pLoF variant x trait with its flags and weight
    inputs/{gene}_plof.tsv           reference pLoF effect per trait
    inputs/{gene}_pcor.tsv           phenotype correlation, long
    """
    hl.init(
        master='local[4]',
        tmp_dir='gs://aou_tmp',
        gcs_requester_pays_configuration='aou-neale-gwas',
        worker_memory="4g",
        worker_cores=4,
        default_reference="GRCh38",
    )
    base = results_prefix.rstrip('/')
    status = {"gene_symbol": gene, "gene_id": gene_id, "region": region,
              "aliases": ",".join(aliases) if aliases else gene,
              "max_ref_maf": max_ref_maf,
              "status": "started"}

    def write_tsv(df, path, index=False):
        with hl.hadoop_open(path, "w") as f:
            df.to_csv(f, sep="\t", index=index, float_format="%.17g")

    def finish(outcome):
        status["status"] = outcome
        write_tsv(pd.DataFrame([status]), f"{base}/status/{gene}.tsv")
        print(f"[status] {gene}: {outcome}  {status}")

    pheno_coding_keys, blof_pd, pivot_matrix = get_gene_phenotype_correlations(
        gene_ht_path=gene_ht_path,
        phenos_cor_path=phenos_cor_path,
        gene=gene,
    )
    blof_pd = blof_pd.sort_values("key")
    trait_keys = list(blof_pd.key)
    status["n_traits"] = len(trait_keys)
    assert trait_keys == list(pivot_matrix.index) == list(pivot_matrix.columns), \
        "Trait order differs between the selected traits and the correlation matrix."

    save_path = f"{results_prefix}/tmp/{gene}_variants.mt"
    _, var_missense_pd, var_plof_pd = filter_variant_matrix(
        var_path, gene, pheno_coding_keys, save_path, region=region, aliases=aliases
    )
    status["n_missense_variants"] = int(var_missense_pd.markerID.nunique())
    status["n_plof_variants"] = int(var_plof_pd.markerID.nunique())
    status["gene_labels_missense"] = ",".join(sorted(var_missense_pd.gene.unique()))
    status["gene_labels_plof"] = ",".join(sorted(var_plof_pd.gene.unique()))

    # --- reference pLoF effect --------------------------------------------------------------
    plof_ref, plof_variants = build_plof_reference(var_plof_pd, trait_keys, max_ref_maf)
    status["n_plof_variants_used"] = int(plof_variants.loc[plof_variants.used, "markerID"].nunique())
    status["n_plof_variants_above_maf"] = int(plof_variants.loc[plof_variants.above_maf, "markerID"].nunique())
    status["n_plof_se_bounded"] = int((plof_variants.se_bounded & plof_variants.used).sum())
    has_ref = np.isfinite(plof_ref.BETA_meta) & np.isfinite(plof_ref.SE_meta) & (plof_ref.SE_meta > 0)
    status["n_traits_with_reference"] = int(has_ref.sum())
    status["max_top_weight_share"] = float(plof_ref.top_weight_share.max()) if has_ref.any() else np.nan

    pcor_long = pivot_matrix.stack().rename("entry").rename_axis(["i_key", "j_key"]).reset_index()
    write_tsv(pcor_long, f"{base}/inputs/{gene}_pcor.tsv")
    write_tsv(plof_variants, f"{base}/inputs/{gene}_plof_variants.tsv")
    write_tsv(plof_ref.reset_index(), f"{base}/inputs/{gene}_plof.tsv")

    if var_missense_pd.empty:
        return finish("no_missense_variants")
    if var_plof_pd.empty:
        return finish("no_plof_variants")
    if not has_ref.any():
        return finish("no_plof_reference")

    # --- missense estimates -----------------------------------------------------------------
    # A missense estimate with SE = 0 is masked by the scorer (the trait is not used for that variant).
    # Bounding it like the pLoF variants was tried and not adopted: these are
    # common variants with extreme z, which the five values of delta fit poorly (PCSK9 R46L then
    # fails the fit QC, and 19 common variants in UGT1A5, LPA and others enter at +1 or -1).
    status["n_missense_se_zero"] = int((var_missense_pd.SE == 0).sum())
    write_tsv(var_missense_pd[["markerID", "key", "BETA", "SE", "AC", "AF"]],
              f"{base}/inputs/{gene}_missense.tsv")

    ac_mean_missense = (
        var_missense_pd
        .groupby('markerID', as_index=False)['AC']
        .mean()
        .rename(columns={'AC': 'mean_AC'})
    )
    missense_beta_pd = (
        var_missense_pd
        .pivot(index='markerID', columns='key', values='BETA')
        .astype(float)
        .reindex(columns=trait_keys)
    )
    missense_se_pd = (
        var_missense_pd
        .pivot(index='markerID', columns='key', values='SE')
        .astype(float)
        .reindex(columns=trait_keys)
    )

    beta_lof = plof_ref['BETA_meta'].values
    se_lof = plof_ref['SE_meta'].values

    df_scores = compute_scallion_scores(
        gene=gene,
        beta_lof=beta_lof,
        se_lof=se_lof,
        P=pivot_matrix,
        missense_betas=missense_beta_pd,
        missense_ses=missense_se_pd,
        mask_missing=True,
        min_traits=min_traits,
        rel_ridge=rel_ridge,
    )

    df_scores = df_scores.merge(ac_mean_missense, on='markerID', how='left')
    status["n_scored"] = int((df_scores.traits_used > 0).sum())
    status["max_traits_used"] = int(df_scores.traits_used.max())
    print(df_scores)
    out_path = f"{results_prefix}/{gene}.csv"
    df_scores_ht = hl.Table.from_pandas(df_scores)
    try:
        df_scores_ht.export(out_path)
    except:
        out_path = f"{results_prefix}/{gene}_retry.ht"
        df_scores_ht.export(out_path)

    print(f"[✔] Saved results for {gene} → {out_path}")
    finish("scored")

def main(args):
    hl.init(
        app_name='Running scallion',
        idempotent=True,
        tmp_dir=TMP_BUCKET,
        default_reference="GRCh38",
        gcs_requester_pays_configuration=REQUESTER_PAYS_PROJECT,
        log="/run_scallion.log",
    )

    phenos_cor_path         = GENEBASS_PHENO_COR_HT
    var_path                = GENEBASS_VARIANT_MT
    results_prefix          = get_scallion_run_path(args.analysis_name)
    save_out_ht             = get_scallion_gene_pairs_path()

    # --- Gene-trait pairs and gene list: written by scallion/scallion_inputs.py --select-pairs ---
    genes_lof_path = get_scallion_gene_list_path(args.scallion_mode)
    for path in [save_out_ht, genes_lof_path]:
        assert hl.hadoop_exists(path), f"{path} not found: run scallion/scallion_inputs.py --select-pairs first"

    # --- Override gene list from CLI if provided ---
    if args.genes:
        plof_genes = args.genes
        print(f"Using manually specified genes: {plof_genes}")
    else:
        plof_genes = pd.read_csv(genes_lof_path, header=None)[0].tolist()
        print(f"Loaded {len(plof_genes)} genes from {genes_lof_path}.")

    # --- Test mode ---
    if args.test:
        plof_genes = plof_genes[:3]
        print(f"TEST MODE: {len(plof_genes)} genes: {plof_genes}")
    else:
        plof_genes = get_remaining_genes(plof_genes, results_prefix, args.overwrite)

    print(f"Processing {len(plof_genes)} genes.")
    if not plof_genes:
        print("Nothing to do.")
        return

    # --- Gene table: Genebass region, Ensembl ID and accepted gene labels per gene ---
    # Built by scallion/scallion_inputs.py. Genes marked include = False there
    # (read-through genes whose variants belong to other genes) are not run.
    with hl.hadoop_open(args.gene_table) as f:
        gene_table = pd.read_csv(f, sep="\t").set_index("gene_symbol")
    missing = [g for g in plof_genes if g not in gene_table.index]
    assert not missing, f"Genes absent from {args.gene_table}: {missing}"
    excluded = [g for g in plof_genes if not gene_table.loc[g, "include"]]
    for g in excluded:
        print(f"Not run (gene table): {g}: {gene_table.loc[g, 'note']}")
    plof_genes = [g for g in plof_genes if g not in excluded]

    # --- Submit Hail Batch jobs ---
    backend_kwargs = {"remote_tmpdir": f"{TMP_BUCKET}/v8/"}
    if args.billing_project:                 # otherwise the billing project of the Hail config
        backend_kwargs["billing_project"] = args.billing_project
    backend = hb.ServiceBackend(**backend_kwargs)
    b = hb.Batch(
        name=f"scallion run it {args.analysis_name}".strip(),
        requester_pays_project=REQUESTER_PAYS_PROJECT,
        backend=backend,
    )

    for gene in plof_genes:
        j = b.new_python_job(f'run_scallion_{gene}', attributes={"gene": gene})
        j.image("hailgenetics/hail:0.2.133-py3.11")
        j.memory('6Gi')
        j.cpu(4)
        j.env('PYSPARK_SUBMIT_ARGS', '--driver-memory 4g --executor-memory 4g pyspark-shell')
        j.call(
            process_gene,
            gene,
            save_out_ht,
            phenos_cor_path,
            var_path,
            results_prefix,
            rel_ridge=args.rel_ridge,
            min_traits=args.min_traits,
            region=gene_table.loc[gene, "region"],
            aliases=gene_table.loc[gene, "aliases"].split(","),
            gene_id=gene_table.loc[gene, "gene_id"],
            max_ref_maf=args.max_ref_maf,
        )

    b.run(wait=not args.no_wait)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run scallion.')
    
    parser.add_argument('--scallion-mode',
                type=str,
                choices=['multi', 'single'],
                default='single',
                help='Gene list to score, as selected by scallion_inputs.py: every gene with a significant pLoF trait (single, default) or only genes with more than one (multi)')
    
    parser.add_argument('--overwrite',
                        help='Overwrite scallion results', 
                        action='store_true')

    parser.add_argument('--genes',
                    type=lambda s: [g.strip() for g in s.split(',') if g.strip()],
                    default=None,
                    help='Comma-separated list of genes to run (overrides other gene sources)')
    
    parser.add_argument('--analysis-name',
                    type=str,
                    required=True,
                    help='Name of the run; results go to scallion/runs/{analysis-name}/ under ROOT (utils/resources.py)')
    
    parser.add_argument('--test', 
                        action='store_true', 
                        help='Use first 3 genes for testing')
    

    #--- Scallion arguments ---#
    parser.add_argument('--rel-ridge',
                    type=float,
                    default=1e-6,
                    help='Relative ridge regularization for compute_scallion_scores')

    parser.add_argument('--min-traits',
                    type=int,
                    default=1,
                    help='Minimum number of traits required per gene')
    
    #--- Data access and reference pLoF effect ---#
    parser.add_argument('--gene-table',
                    type=str,
                    default=get_scallion_gene_table_path("gene_table"),
                    help='TSV with gene_symbol, gene_id, region, aliases, include, note')

    parser.add_argument('--max-ref-maf',
                    type=float,
                    default=MAX_REF_MAF,
                    help='Frequency ceiling for reference pLoF variants (0.5 = none)')

    parser.add_argument('--billing-project',
                    type=str,
                    default=None,
                    help='Hail Batch billing project (default: the one in the Hail config)')

    parser.add_argument('--no-wait',
                    action='store_true',
                    help='Submit the batch and return without waiting for it')

    args = parser.parse_args()
    main(args)
