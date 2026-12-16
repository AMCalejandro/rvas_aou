import os

##################### ROOT PATHS #####################
ROOT = os.environ.get("RVAS_AOU_ROOT", "gs://aou_amc/scallion_publication/").rstrip("/")
EXTERNAL_ROOT = f"{ROOT}/external"            # raw third-party files
PROCESSED_ROOT = f"{ROOT}/processed"          # written by process_data/
SCALLION_ROOT = f"{ROOT}/scallion"
SCALLIONML_ROOT = f"{ROOT}/scallionML"
WEIGHTED_BURDEN_ROOT = f"{ROOT}/weighted_burden"
AXAOU_ROOT = f"{ROOT}/axaou"                  # report tables and figures of the All of Us runs
# hand-curated input tables kept in the repository (external/ at its top), not in the bucket
CURATED_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "external")
TMP_BUCKET = "gs://aou_tmp"
LOCAL_CACHE = "data"                      # git-ignored; copies of the many small per-gene run files

##################### GENEBASS (public) #####################
GENEBASS_GENE_MT = "gs://ukbb-exome-public/500k/results/results.mt"
GENEBASS_VARIANT_MT = "gs://ukbb-exome-public/500k/results/variant_results.mt"
GENEBASS_PHENO_COR_HT = "gs://ukbb-exome-public/500k/qc/correlation_table_phenos_500k.ht"
REQUESTER_PAYS_PROJECT = "aou-neale-gwas"

##################### SCALLION PARAMETERS #####################
SCALLION_RUN = "scallion_final"           # analysis name of the scoring run the tables are built from
PLOF_PVALUE_THRESHOLD = 2.5e-6            # pLoF burden P value that selects a gene-trait pair
MAX_REF_MAF = 0.01                        # frequency ceiling of the pLoF variants in the reference effect
Z_AT_P0 = 38.47                           # largest |z| with a non-zero P value in double precision

DELTA = (1.0, 0.5, 0.0, -0.5, -1.0)       # missense effect relative to the pLoF effect, per class
LOGPDF_COLS = ["logpdf_lof", "logpdf_partial_lof", "logpdf_null", "logpdf_partial_anti", "logpdf_anti"]
CLASS_COLS = ["p_lof", "p_partial_lof", "p_null", "p_partial_anti", "p_anti"]
SCORE = "scallion_mean_eb"                # the Scallion score: posterior mean of delta, EB prior

FIT_ALPHA = 1e-3                          # QC: goodness-of-fit P value of a scored variant
MAX_REL_JITTER = 1e-2                     # QC: regularization relative to the mean variance
HQ_LR_SPREAD = 1.0                        # informative: largest minus smallest log-likelihood
HQ_STRICT_LR_SPREAD = 2.0
AT_PRIOR_KL = 0.05                        # posterior indistinguishable from the prior below this KL
PLOF_LIKE, GOF_LIKE = 0.5, -0.25          # descriptive cut-offs: LoF-like and opposite direction
AM_PATH, AM_BENIGN = 0.564, 0.34         # AlphaMissense class boundaries (likely pathogenic above, likely benign below)

# Variant effect predictors attached to the score table
VSM_COLS = ["AM", "mcap", "esm1b", "gmvp", "phylop", "sift", "cadd", "cpt", "gpn_msa", "ESM_1v", "EVE",
            "popEVE", "PAI3D", "MisFit_D", "MisFit_S", "mpc", "polyphen"]


##################### RAW SOURCES (public, read in place) #####################
GENEBASS_VEP_HT = "gs://ukbb-exome-public/500k/results/vep.ht"
VSM_PARQUET = ("gs://grohlicek/genetics_gym_vsm_all_content/full_analysis_tables/gene_aggregated/"
               "variant_scores_all_outer_ensg_stats_eval.parquet")     # predictors, one row per (variant, Ensembl gene)
ALPHAMISSENSE_HG38 = "gs://dm_alphamissense/AlphaMissense_hg38.tsv.gz"
GNOMAD_CONSTRAINT = "gs://gcp-public-data--gnomad/release/4.1/constraint/gnomad.v4.1.constraint_metrics.tsv"
CLINVAR_VERSION = "20250504"              # release of the gnomAD ClinVar resource
GENCODE_V29_URL = ("https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_29/"
                   "gencode.v29.annotation.gtf.gz")
UKBBGYM_DATASET = "gagneurlab/ukbbgym"     # UKBBGym benchmark, Genebass setup (Hugging Face dataset, CC BY 4.0)
UKBBGYM_REVISION = "ab93b9f325f50132b1d7b429e0c9d03040cd8330"   # dataset revision the master table is taken from
UKBBGYM_MASTER_URL = (f"https://huggingface.co/datasets/{UKBBGYM_DATASET}/resolve/{UKBBGYM_REVISION}/"
                      "genebass_annotated.parquet")
UKBBGYM_CLINVAR_URL = (f"https://huggingface.co/datasets/{UKBBGYM_DATASET}/resolve/{UKBBGYM_REVISION}/"
                       "other_benchmarks/clinvar_annotated.parquet")

# Ensembl ID of the gene symbols the Genebass VEP table gives none for
MISSING_GENE_IDS = {
    "AC022414.1": "ENSG00000284762", "AC069368.1": "ENSG00000249240", "AC073896.1": "ENSG00000144785",
    "AL136295.3": "ENSG00000259371", "ANGPTL2": "ENSG00000136859", "ANGPTL3": "ENSG00000132855",
    "APBB3": "ENSG00000113108", "APOA1": "ENSG00000118137", "APOA5": "ENSG00000110243",
    "ATP5MGL": "ENSG00000249222", "CAPZA3": "ENSG00000177938", "CCDC157": "ENSG00000187860",
    "CCNA2": "ENSG00000145386", "CHST9": "ENSG00000154080", "CHTF18": "ENSG00000127586",
    "CLIC3": "ENSG00000169583", "CTRL": "ENSG00000141086", "DND1": "ENSG00000256453",
    "E2F4": "ENSG00000205250", "EIF6": "ENSG00000242372", "GP1BA": "ENSG00000185245",
    "GPR151": "ENSG00000173250", "GPT": "ENSG00000167701", "HBA1": "ENSG00000206172",
    "HSF4": "ENSG00000102878", "IFRD2": "ENSG00000214706", "INHBE": "ENSG00000139269",
    "KLF1": "ENSG00000105610", "KLK11": "ENSG00000167757", "LRRC18": "ENSG00000165383",
    "NDUFAF3": "ENSG00000178057", "NEURL2": "ENSG00000124257", "NIT1": "ENSG00000158793",
    "PPP1R3D": "ENSG00000132825", "PSMB11": "ENSG00000222028", "RBM12": "ENSG00000244462",
    "SPHK1": "ENSG00000176170", "STK16": "ENSG00000115661", "THAP11": "ENSG00000168286",
    "TMEM102": "ENSG00000181284", "TNFSF13": "ENSG00000161955", "UGT1A1": "ENSG00000241635",
    "UGT1A4": "ENSG00000244474", "UGT1A5": "ENSG00000288705", "UGT1A7": "ENSG00000244122",
    "UGT1A9": "ENSG00000241119", "WDR6": "ENSG00000178252",
}


##################### EXTERNAL AND PROCESSED PATHS #####################
def get_external_path(name: str):
    """Raw third-party files that are on no public bucket (downloaded by process_data/build_references.py)."""
    files = {
        "gencode_v29_gtf": "gencode.v29.annotation.gtf.gz",
        "ukbbgym_master": "ukbbgym/genebass_annotated.parquet",  # UKBBGym master table (scallionML/benchmark.py)
        "ukbbgym_clinvar": "ukbbgym/clinvar_annotated.parquet",  # UKBBGym ClinVar table (scallionML/benchmark.py)
        # Hawkes et al. 2025 (UKB WGS x Olink, Zenodo 10.5281/zenodo.14203628), EUR single variants: the rows at
        # Genebass variants, and every variant within 1 Mb of the gene (process_data/README.md)
        "hawkes_single_eur_exome": "hawkes_2025/single_eur_exome.tsv",
        "hawkes_single_eur": "hawkes_2025/single_eur.tsv.gz",
    }
    assert name in files, f"Name has to be from {list(files)}"
    return f"{EXTERNAL_ROOT}/{files[name]}"


def get_processed_path(name: str):
    """Tables written by process_data/ and read by the sections."""
    files = {
        "gene_ids": "gene_symbol_to_ensg.tsv",                    # Genebass VEP symbol -> Ensembl ID
        "gencode_v29": "gencode_v29_genes.parquet",               # gene names by Ensembl ID, GENCODE v29
        "genebass_variants": "genebass_variants.tsv.bgz",         # every Genebass variant with its gene
        "genebass_vsm": "genebass_w_vsm.tsv.gz",                  # Genebass missense variants with predictors
        "clinvar_ht": "clinvar.ht",                               # ClinVar P/LP/B/LB, annotated
        "clinvar_variants": "clinvar_variants.tsv.bgz",           # the columns of clinvar.ht used in the merge
        "clinvar_vsm": "clinvar_w_vsm.tsv.gz",                    # ClinVar variants with predictors
        "clinvar_priors": "clinvar_priors.csv",
        "clinvar_high_enrichment": "clinvar_high_enrichment.tsv",
        "clinvar_low_enrichment": "clinvar_low_enrichment.tsv",
        "protein_bridge": "protein_bridge.parquet",               # (variant, gene) -> UniProt residue (AlphaMissense)
        "genebass_variant_annotation": "genebass_variant_annotation.tsv.bgz",  # markerID, gene, annotation
        "hawkes_cis_variants": "hawkes_cis_variants.tsv.gz",      # pLoF, missense, synonymous effects on the own protein
        "hawkes_lead_common": "hawkes_lead_common.tsv",           # strongest common (MAF >= 1%) variant per protein
    }
    assert name in files, f"Name has to be from {list(files)}"
    return f"{PROCESSED_ROOT}/{files[name]}"


##################### SCALLION PATHS #####################
def get_scallion_gene_pairs_path(extension: str = "ht"):
    """Gene-trait pairs with a significant pLoF burden association (written by scallion_inputs.py)."""
    return f"{SCALLION_ROOT}/gene_table/pLoF_genebass_significant.{extension}"


def get_scallion_gene_list_path(mode: str = "single"):
    """Selected gene symbols, one per line: 'single' = every gene, 'multi' = genes with several traits."""
    return f"{SCALLION_ROOT}/gene_table/pLoF_genebass_significant_{mode}.txt"


def get_scallion_gene_table_path(name: str = "gene_table"):
    files = {
        "selected_genes": "selected_genes.tsv",                   # gene, Ensembl ID, Genebass interval
        "region_variants": "region_variants.tsv.bgz",             # single-variant rows in those intervals
        "gene_pairs": "gene_phenotype_pairs.tsv",                 # the gene-trait pairs, as text
        "gene_table": "scallion_gene_table.tsv",                  # read by run_scallion.py
        "label_audit": "gene_label_audit.tsv",
        "frequency_audit": "plof_frequency_audit.tsv",
    }
    assert name in files, f"Name has to be from {list(files)}"
    return f"{SCALLION_ROOT}/gene_table/{files[name]}"


def get_scallion_run_path(analysis_name: str = SCALLION_RUN):
    """Folder of one scoring run: {gene}.csv, status/{gene}.tsv, inputs/{gene}_*.tsv."""
    return f"{SCALLION_ROOT}/runs/{analysis_name}/"


def get_scallion_table_path(name: str):
    files = {
        "run_status": "run_status.tsv",                           # outcome of every selected gene
        "plof_reference": "plof_reference.tsv",                   # reference pLoF effect per gene-trait pair
        "concatenated": "scallion_concatenated.tsv",              # every scored row, before QC
        "concatenated_qc": "scallion_concatenated_qc.tsv",        # variants passing QC, with likelihoods
        "priors": "priors.json",
        "scores_vsm": "scallion_w_vsm_scallion_eb_dedup.tsv.gz",  # scores + predictors
        "annotated": "scallion_annotated.parquet",                # the table every figure reads
        "gene_summary": "gene_summary.tsv",
        "pcsk9_per_trait": "pcsk9_per_trait.tsv",                 # Fig. 1b: three PCSK9 variants, trait by trait
        "clinvar_by_am_class": "clinvar_by_am_class.tsv",         # Extended Data Fig. 2c
    }
    assert name in files, f"Name has to be from {list(files)}"
    return f"{SCALLION_ROOT}/tables/{files[name]}"


def get_scallion_null_path(name: str):
    files = {
        "counts": "null_counts.parquet",                          # gene x permutation x threshold
        "validation": "null_validation.tsv",                      # per gene: agreement with the run
        "by_threshold": "null_by_threshold.tsv",
        "stats": "null_stats.json",
    }
    assert name in files, f"Name has to be from {list(files)}"
    return f"{SCALLION_ROOT}/shuffled_null/{files[name]}"


def get_scallion_results_path(result_type: str, name: str):
    assert result_type in ["figures", "tables"], "Name has to be from ['figures', 'tables']"
    return f"{SCALLION_ROOT}/results/{result_type}/{name}"


##################### SCALLIONML PARAMETERS #####################
# The 16 predictors scallionML uses, oriented so that higher = more deleterious. PAI3D is not used.
SCALLIONML_FEATURES = ["AM", "mcap", "esm1b", "gmvp", "phylop", "sift", "cadd", "cpt", "gpn_msa",
                       "ESM_1v", "EVE", "popEVE", "MisFit_D", "MisFit_S", "mpc", "polyphen"]
CLINVAR_TRAINED = ["gmvp", "mcap", "mpc", "polyphen"]       # trained on ClinVar- or HGMD-type labels
# Model selection. Stage 1 (train.py --search): 12 random settings of each tuned model family, 5-fold CV over all
# genes; per family, the setting with the highest SELECTION_METRIC (get_scallionml_cv_path("search_best_params")).
# Stage 2 (weighted_burden/build_tables.py --model-selection): each family at that setting scored, weighted and
# burden-tested under its own root (get_scallionml_candidate_root); the winner (train.py --select) is scallionML,
# read from get_scallionml_cv_path("selected_model").
SELECTION_METRIC = "rho_hq_within"               # Spearman after subtraction of gene means, informative variants
N_FOLDS = 5                                      # gene-grouped cross-fitting: fold = md5 of the gene symbol mod 5


##################### SCALLIONML PATHS #####################
def get_scallionml_input_path(name: str):
    files = {
        "training_table": "training_table.parquet",              # score table + likelihoods + fold
    }
    assert name in files, f"Name has to be from {list(files)}"
    return f"{SCALLIONML_ROOT}/inputs/{files[name]}"


def get_scallionml_cv_path(name: str):
    files = {
        "search_trials": "search_trials.tsv",                    # stage 1: every setting of every model
        "search_summary": "search_summary.tsv",                  # stage 1: best setting per model
        "search_best_params": "search_best_params.json",         # stage 1: best setting per tuned model family
        "selected_model": "selected_model.json",                 # stage 2: {"model": family, "params": setting}
        "oof_predictions": "oof_predictions.parquet",            # scallionML out-of-fold, every training variant
    }
    assert name in files, f"Name has to be from {list(files)}"
    return f"{SCALLIONML_ROOT}/cv/{files[name]}"


def get_scallionml_candidate_root(model: str, seed: int = 0):
    """Root of one candidate of stage 2 (a full root for RVAS_AOU_ROOT): its Genebass scores (predict.py --genebass
    --model), weights and burden run. seed: a refit with another seed (default 0, the candidate itself)."""
    return f"{SCALLIONML_ROOT}/candidates/{model}{f'_seed{seed}' if seed else ''}"


def get_scallionml_model_path(name: str):
    files = {
        "model": "model.pkl",                                    # the fitted estimator of the selected model
        "metadata": "metadata.json",
    }
    assert name in files, f"Name has to be from {list(files)}"
    return f"{SCALLIONML_ROOT}/model/{files[name]}"


def get_scallionml_prediction_path(name: str):
    files = {
        "genebass_production": "genebass_production.parquet",    # model fitted on all genes
        "genebass_crossfit": "genebass_crossfit.parquet",        # no gene scored by a model trained on it
        "genebass_model": "genebass_model.json",                 # model, setting, seed and library of the two above
        "genebass_weights": "genebass_weights.tsv.gz",           # burden weights (calibrate.py)
        "genebass_predictions": "genebass_scallionML_predictions.tsv.gz",
        "calibration_curves": "calibration_curves.tsv",
        "imputation_summary": "imputation_summary.tsv",
        "all_missense": "all_missense_scallionML.parquet",       # every possible missense variant
        "ukbbgym_scores": "ukbbgym_scores.parquet",              # scores of the UKBBGym variants (benchmark.py)
        "ukbbgym_clinvar_scores": "ukbbgym_clinvar_scores.parquet",   # scores of its ClinVar variants (benchmark.py)
    }
    assert name in files, f"Name has to be from {list(files)}"
    return f"{SCALLIONML_ROOT}/predictions/{files[name]}"


def get_scallionml_results_path(result_type: str, name: str):
    assert result_type in ["figures", "tables"], "Name has to be from ['figures', 'tables']"
    return f"{SCALLIONML_ROOT}/results/{result_type}/{name}"


def get_protein_benchmark_path(name: str):
    """Reference of the protein-level benchmark (Hawkes et al. 2025; scallionML/benchmark.py --protein-score)."""
    files = {
        "references": "plof_references.tsv",          # pLoF reference effect on the protein, per gene x protein
        "scores": "scores.tsv.gz",                    # five log-likelihoods per missense / synonymous variant x protein
        "scores_qc": "scores_qc.tsv.gz",              # the protein score: one protein per gene, QC passed
        "synonymous_qc": "synonymous_qc.tsv.gz",      # the same for synonymous variants (control)
        "summary": "summary.json",
    }
    assert name in files, f"Name has to be from {list(files)}"
    return f"{SCALLIONML_ROOT}/protein_benchmark/{files[name]}"


##################### WEIGHTED BURDEN PATHS #####################
def get_weighted_burden_weights_path(name: str):
    files = {
        "weights": "burden_weights.tsv.gz",                      # every weight column of the burden run (weights.py)
        "weights_ht": "burden_weights.ht",                       # the same, keyed by locus and alleles (burden.py)
        "steep_summary": "steep_weight_summary.tsv",             # shape of the steep weights
        "steep_curves": "steep_weight_curves.tsv",               # Scallion and ClinVar curves per fold
        "threshold_summary": "threshold_weight_summary.tsv",     # size and overlap of the masks
    }
    assert name in files, f"Name has to be from {list(files)}"
    return f"{WEIGHTED_BURDEN_ROOT}/weights/{files[name]}"


def get_weighted_burden_run_path(name: str, test: bool = False):
    """Outputs of burden.py; --test writes under burden/test/."""
    files = {
        "qt_burden_mt": "qt_burden.mt",                          # quantitative: z per gene x trait x weight
        "qt_burden": "qt_burden.parquet",
        "qt_phenos": "qt_phenos.tsv",
        "bin_sums_mt": "bin_sums.mt",                            # binary: T, M1, M2, M3 per gene x trait x weight
        "bin_sums": "bin_sums.parquet",
        "bin_phenos": "bin_phenos.tsv",
        "qt_genebass_gene": "qt_genebass_gene.parquet",          # Genebass pLoF and synonymous burden, quantitative
        "bin_genebass_gene": "bin_genebass_gene.parquet",        # Genebass pLoF, missense|LC, synonymous, binary
    }
    assert name in files, f"Name has to be from {list(files)}"
    return f"{WEIGHTED_BURDEN_ROOT}/burden/{'test/' if test else ''}{files[name]}"


def get_weighted_burden_model_selection_path(name: str):
    """Stage 2 of the model selection (build_tables.py --model-selection), read by scallionML/train.py --select."""
    files = {
        "pergene_qt": "pergene_signal_quantitative.tsv.gz",      # per-gene signal of every candidate and reference
        "pergene_bin": "pergene_signal_binary.tsv.gz",
        "contrasts": "contrasts.tsv",                            # candidates against references, all genes
        "heldout": "heldout_summary.tsv",                        # picked on half of the genes, measured on the other
        "heldout_splits": "heldout_splits.tsv.gz",
        "selection": "model_selection.tsv",                      # one row per candidate, the winner marked
    }
    assert name in files, f"Name has to be from {list(files)}"
    return f"{WEIGHTED_BURDEN_ROOT}/model_selection/{files[name]}"


def get_weighted_burden_results_path(result_type: str, name: str):
    assert result_type in ["figures", "tables"], "Name has to be from ['figures', 'tables']"
    return f"{WEIGHTED_BURDEN_ROOT}/results/{result_type}/{name}"


##################### AXAOU (All of Us) #####################
# The All of Us pipeline reads and writes outside ROOT: its own analysis bucket and the production bucket.
AXAOU_ANALYSIS_BUCKET = "gs://aou_amc_analyses"                  # gene maps, group files, SAIGE results
AXAOU_PRODUCTION_BUCKET = "gs://aou_analysis/v8"                 # production results, null models, pgen (read)
AXAOU_ANCESTRIES = ["AFR", "AMR", "EAS", "EUR", "MID", "SAS"]
AXAOU_GENE_MAP_SOURCES = {"gnomad_context", "brava"}


def get_curated_path(name: str):
    """Hand-curated input tables kept in the repository under external/ (each folder has a README)."""
    files = {
        "axaou_phenotypes": "axaou/axa_300_phenotypes.tsv",          # the 300 phenotypes and their categories
        "axaou_null_phenotypes": "axaou/null_phenotypes.txt",        # the 24 simulated null phenotypes
        "axaou_run_matrix": "axaou/axa_300_run_matrix.tsv",          # phenotype x ancestry cells submitted
    }
    assert name in files, f"Name has to be from {list(files)}"
    return os.path.join(CURATED_ROOT, files[name])


def get_axaou_gene_map_path(ancestry: str, source: str = "gnomad_context", processed: bool = True, tag: str = None):
    """Gene map of one ancestry (create_annot.py); tag: a copy of the processed map with extra weight fields (create_annot.py --add-weights), e.g. 'scallionML'."""
    assert source in AXAOU_GENE_MAP_SOURCES, f"Source has to be from {sorted(AXAOU_GENE_MAP_SOURCES)}"
    name = f"aou_{ancestry.upper()}_gene_map{'_processed' if processed else ''}_v8{f'_{tag}' if tag else ''}.ht"
    return f"{AXAOU_ANALYSIS_BUCKET}/data/utils/gene_map/{source}/{name}"


def get_axaou_ht_results_path(subdir: str, source: str = "gnomad_context"):
    """Loaded gene results of one test, e.g. subdir 'flexRV_native/SCALLIONML_PCT' (run_saige.py)."""
    return f"{AXAOU_ANALYSIS_BUCKET}/results/ht_results/{source}/{subdir}"


def get_axaou_discovery_cache_path(name: str):
    """Cache of the discovery reports of a test, e.g. 'flexRV_native_SCALLIONML_PCT' (run_saige.py --run-discovery)."""
    return f"{AXAOU_ANALYSIS_BUCKET}/results/discovery_cache/{name}"


def get_axaou_report_path(phenotype_set: str, name: str):
    """Discovery report folders of one phenotype set (inputs of build_tables.py, figures.py)."""
    assert phenotype_set in ["s300"], "Name has to be from ['s300']"
    return f"{AXAOU_ROOT}/reports/{phenotype_set}/{name}"


def get_axaou_results_path(result_type: str, name: str):
    assert result_type in ["figures", "tables"], "Name has to be from ['figures', 'tables']"
    return f"{AXAOU_ROOT}/results/{result_type}/{name}"
