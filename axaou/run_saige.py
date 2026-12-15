#!/usr/bin/env python3

__author__ = "wlu"

import hail as hl
import copy
import math
import os
import sys
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import cauchy, norm
import pickle
import argparse
import logging
import hailtop.batch as hb
import hailtop.fs as hfs
from hailtop.batch.resource import Resource, ResourceGroup
from hailtop.batch.job import Job
from hailtop.batch.batch import Batch
import time
from typing import List
from tqdm import tqdm
import warnings

# ---------------------------------------------------------------------------
# paths and docker images
# ---------------------------------------------------------------------------
# The buckets equal AXAOU_ANALYSIS_BUCKET and AXAOU_PRODUCTION_BUCKET of utils/resources.py and the gene map, result
# and cache paths equal its get_axaou_* functions. They are not imported: this script runs as a file, and its
# functions are pickled into Batch jobs whose image does not hold the repository.
TRANCHE = 'v8'
TMP_ROOT = 'gs://aou_tmp'
TMP_BUCKET = f'{TMP_ROOT}/{TRANCHE}'
ANALYSIS_BUCKET = "gs://aou_amc_analyses"
RESULTS_PATH = f'{ANALYSIS_BUCKET}/results'
DATA_PATH = f'{ANALYSIS_BUCKET}/data'

EXTERNAL_ANALYSIS_BUCKET = f"gs://aou_analysis/{TRANCHE}"
EXTERNAL_DATA_PATH = f'{EXTERNAL_ANALYSIS_BUCKET}/data'

BILLING_PROJECT = "all-by-aou-fy27"
REQUESTER_PAYS_PROJECT = "aou-neale-gwas"
BATCH_REGIONS = ['us-central1']

SAIGE_DOCKER_IMAGE = "wzhou88/saige:1.5.1"
SAIGE_SLIM_DOCKER_IMAGE = "us-central1-docker.pkg.dev/aou-neale-gwas/saige/saige-slim:1.5.2-dev-c09b7890"
HAIL_DOCKER_IMAGE = "hailgenetics/hail:0.2.133-py3.11"

# unguided: no weights. weighted: one `weight` line. flexRV_native: saige-slim's built-in FlexRV
# on one `score` line (step 2 on the saige-slim image). Weight / score: --saige-gene-weight.
SAIGE_GENE_MODES = ("unguided", "weighted", "flexRV_native")
GENE_MAP_SOURCES = {'brava', 'gnomad_context'}
MISSENSE_ANNOTATIONS = {'missenseother_missense', 'missenseLC'}


def flexrv_native_calls(groups: str) -> list:
    """saige-slim calls for a flexRV_native --groups value: [(entry, use_flexrv)].

    An entry with a missense annotation is tested with FlexRV, pLoF alone with Beta(1,25).
    FlexRV entries come first, widest first: the merged file takes the first call's columns.
    """
    entries = [g.strip() for g in groups.split(',') if g.strip()]
    if len(set(entries)) != len(entries):
        raise ValueError(f"--groups lists a group twice: {groups!r}")
    calls = []
    for entry in entries:
        annos = set(entry.split(':'))
        if not annos <= MISSENSE_ANNOTATIONS | {'pLoF'}:
            raise ValueError(f"--groups entry {entry!r}: flexRV_native group files hold missense and pLoF "
                             "variants only; use --saige-gene-mode unguided for other annotations")
        calls.append((entry, bool(annos & MISSENSE_ANNOTATIONS)))
    if not any(use_flexrv for _, use_flexrv in calls):
        raise ValueError(f"flexRV_native needs a --groups entry with a missense annotation, got {groups!r}")
    return sorted(calls, key=lambda c: (not c[1], -len(c[0].split(':'))))


def weighted_slim_calls(groups: str) -> list:
    """saige-slim calls for weighted mode on saige-slim: [(entry, False)], widest first."""
    entries = [g.strip() for g in groups.split(',') if g.strip()]
    if len(set(entries)) != len(entries):
        raise ValueError(f"--groups lists a group twice: {groups!r}")
    return sorted(((e, False) for e in entries), key=lambda c: -len(c[0].split(':')))


# Raw step-2 results are plain text or, with --gzip-results, gzipped in the job before the copy to the bucket
RESULT_GZ = '.gz'


def list_result_files(source, suffix: str) -> list:
    """Raw SAIGE result files ending in `suffix`, plain or gzipped, sorted.

    source: a results directory, or the list of its paths. A chunk found in both forms is an error
    (it would be loaded twice).
    """
    if isinstance(source, str):
        source = [m.path for m in hfs.ls(source)] if hfs.exists(source) else []
    paths = sorted(p for p in source if p.endswith(suffix) or p.endswith(suffix + RESULT_GZ))
    plain = {p for p in paths if not p.endswith(RESULT_GZ)}
    both = [p for p in plain if p + RESULT_GZ in set(paths)]
    if both:
        raise ValueError(f"{len(both)} result files exist both plain and gzipped (e.g. {sorted(both)[0]}): "
                         f"remove one form before loading")
    return paths


def read_result_lines(path: str, n: int = None) -> list:
    """The lines (the first n) of a raw result file, plain or gzipped."""
    import gzip
    from itertools import islice

    if path.endswith(RESULT_GZ):
        with hfs.open(path, 'rb') as f, gzip.open(f, 'rt') as g:
            return list(islice(g, n))
    with hfs.open(path) as f:
        return list(islice(f, n))


def read_result_table(path: str, **kw) -> pd.DataFrame:
    """A raw result file, plain or gzipped, as a DataFrame (pd.read_csv arguments in kw)."""
    if path.endswith(RESULT_GZ):
        with hfs.open(path, 'rb') as f:
            return pd.read_csv(f, sep='\t', compression='gzip', **kw)
    with hfs.open(path) as f:
        return pd.read_csv(f, sep='\t', **kw)


def check_result_groups(pheno_results_dir: str, calls: list, paths=None) -> None:
    """Stop if the existing .gene.txt files were made with another --groups (existing intervals are reused)."""
    if paths is None:
        paths = [x["path"] for x in hl.hadoop_ls(pheno_results_dir)]
    expected = {e.replace(':', ';') for e, _ in calls}
    found, n_checked = set(), 0
    for path in list_result_files(paths, '.gene.txt'):
        rows = [line.rstrip('\n').split('\t') for line in read_result_lines(path) if line.strip()]
        if len(rows) < 2:
            continue
        if 'Run_group' in rows[0]:
            k = rows[0].index('Run_group')
            found |= {r[k] for r in rows[1:] if len(r) > k}
        else:
            found.add('(no Run_group column)')
        n_checked += 1
        if n_checked == 5:      # a few intervals: a small one may lack rows for some group
            break
    if n_checked and found != expected:
        raise ValueError(
            f"{pheno_results_dir} was made with --groups {sorted(found)}, not {sorted(expected)}. "
            "Use the original --groups, or --overwrite-results to rerun this phenotype")


THRESHOLD_MODE_DIR = "threshold"


def resolve_mode_subdir(mode: str, weight: str = None, top_pct: float = None) -> str:
    """Path segment under `<map_source>/` for group files, results and hail tables.

    A top-pct threshold run writes under `threshold/` instead of `<mode>/`: its group
    files carry no weight lines, so they must never be mixed up with the weighted ones.
    """
    if top_pct is not None:
        return f"{THRESHOLD_MODE_DIR}/{weight.upper()}/top_pct_{top_pct:g}"
    if weight is None:
        return mode
    return f"{mode}/{weight.upper()}"


logging.basicConfig(
    format="%(levelname)s (%(name)s %(lineno)s): %(message)s",
    level="INFO",
    filename="saige_pipeline.log",
)
logger = logging.getLogger("ALL_x_AoU_SAIGE")
logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# phenotype categories and intervals
# ---------------------------------------------------------------------------
N_GENE_PER_GROUP = {'all': 25, 'eur': 100, 'afr': 100, 'amr': 100, 'eas': 200, 'mid': 200, 'sas': 200}
CHUNK_SIZE = {'all': int(1.6e6),'eur': int(3.125e6), "afr": int(1.25e7), "amr": int(1.25e7), "eas": int(2.5e7), "mid": int(2.5e7), "sas": int(2.5e7)}
PILOT_PHENOTYPES = ['EM_202.2', 'height']
PHENO_CATEGORIES = ['physical_measurement', 'r_drug', 'pfhh_survey', 'random_pheno', 'lab_measurement', 'mcc2_phecode', 'mcc2_phecodex', 'onset', 'progression', 'mhwb_survey']
GATE_CATEGORIES = ['onset', 'progression']
BINARY_CATEGORIES = ['r_drug', 'pfhh_survey', 'mcc2_phecode', 'mcc2_phecodex', 'mhwb_survey']
QUANTITATIVE_CATEGORIES = ['physical_measurement', 'lab_measurement']


# ---------------------------------------------------------------------------
# expected p-values of the loaded tables
# ---------------------------------------------------------------------------
def annotate_expected_pvalue(
        ht: hl.Table, 
        method:str, 
        p_field: str='Pvalue', 
        k:int = 5000,
        quantiles: List[float] = [0.7, 0.5, 0.1, 0.01, 0.001]
    ):
    n = ht.count()
    print(f"Total variants: {n}")
    ht = ht.filter(hl.is_defined(ht[p_field]))
    keys = list(ht.key)
    if method == 'exact':
        ht = ht.key_by()
        ht = ht.order_by(ht[p_field]).add_index()
        ht = ht.annotate(idx = ht.idx+1)
        ht = ht.key_by(*keys)
        ht = ht.annotate(**{f'{p_field}_expected': ht.idx / (n + 1)})
        expected_p = []
        for q in quantiles:
            pos = q * n
            lo = int(math.floor(pos))
            hi = int(math.ceil(pos))
            if lo == hi:
                p_at_q = ht.filter(ht.idx == pos)
            else:
                p_at_q = ht.filter((ht.idx == lo) | (ht.idx == hi))
            p_at_q = p_at_q.aggregate(hl.agg.mean(p_at_q[p_field]))
            expected_p.append(p_at_q)
        quantile_p_dict = dict(zip(quantiles, expected_p))
        quantile_lambda = [hl.eval(hl.qchisqtail(p=p, df=1, ncp=0, lower_tail=False) /
                        hl.qchisqtail(p=q, df=1, ncp=0, lower_tail=True)) for p, q in zip(expected_p, quantiles)]
        lambda_fields = {
            f'lambda_{p_field}_q{quantiles[i]}': quantile_lambda[i]
            for i in range(len(quantiles)) 
        }
        ht = ht.annotate_globals(**lambda_fields)
        ht = ht.drop('idx')

    elif method == 'approx_cdf':
        ht = ht.annotate_globals(ranks=ht.aggregate(hl.agg.approx_cdf(ht[p_field], k=k)))
        ht = ht.annotate(p_rank_upper=hl.enumerate(ht.ranks['values']).find(lambda x: x[1] >= ht[p_field]))
        ht = ht.annotate(p_rank=ht.p_rank_upper[0],
                            upper_pvalue=ht.p_rank_upper[1])
        ht = ht.annotate(lower_pvalue=ht.ranks['values'][ht.p_rank - 1],
                            lower_rank=ht.ranks['ranks'][ht.p_rank - 1],
                            upper_rank=ht.ranks['ranks'][ht.p_rank],
                            )
        ht = ht.annotate(
            rank=hl.int64(hl.floor((ht.upper_rank - ht.lower_rank) / (ht.upper_pvalue - ht.lower_pvalue) * (
                    ht[p_field] - ht.lower_pvalue) + ht.lower_rank)))
        import time
        ht = ht.checkpoint(f'{TMP_ROOT}/{time.time()}.ht')
        top_ht = ht.filter((ht.rank < n * 0.01) | (ht[p_field] < 1e-3))
        rest_ht = ht.filter((ht.rank >= n * 0.01) & (ht[p_field] >= 1e-3))

        top_ht = top_ht.key_by()
        top_ht = top_ht.order_by(top_ht[p_field]).add_index('rank')
        top_ht = top_ht.key_by(*keys)
        ht = top_ht.union(rest_ht)
        ht = ht.annotate(Pvalue_expected=ht.rank / (n + 1))
        ht = ht.drop('p_rank_upper', 'p_rank', 'upper_pvalue', 'lower_pvalue', 'lower_rank', 'upper_rank')

        from bisect import bisect
        quantile_indices = [hl.eval(hl.floor(n * q)) for q in quantiles]
        quantile_upper_idx = [bisect(hl.eval(ht.ranks[1]), idx) for idx in quantile_indices]
        quantile_upper_rank = [hl.eval(ht.ranks[1])[idx] for idx in quantile_upper_idx]
        quantile_lower_rank = [hl.eval(ht.ranks[1])[idx - 1] for idx in quantile_upper_idx]
        quantile_upper_pvalue = [hl.eval(ht.ranks[0])[idx] for idx in quantile_upper_idx]
        quantile_lower_pvalue = [hl.eval(ht.ranks[0])[idx - 1] for idx in quantile_upper_idx]
        quantile_p = [((hl.eval(hl.floor(n * quantile)) - lower_rank) / 
               (upper_rank - lower_rank)) * 
               (upper_pvalue - lower_pvalue) + lower_pvalue 
              for quantile, upper_rank, lower_rank, upper_pvalue, lower_pvalue 
              in zip(quantiles, quantile_upper_rank, quantile_lower_rank, quantile_upper_pvalue, quantile_lower_pvalue)]
        quantile_p_dict = dict(zip(quantiles, quantile_p))
        quantile_lambda = [hl.eval(hl.qchisqtail(p=p, df=1, ncp=0, lower_tail=False) /
                        hl.qchisqtail(p=q, df=1, ncp=0, lower_tail=True)) for p, q in zip(quantile_p, quantiles)]
        lambda_fields = {
            f'lambda_{p_field}_q{quantiles[i]}': quantile_lambda[i]
            for i in range(len(quantiles)) 
        }
        ht = ht.annotate_globals(**lambda_fields)
        ht = ht.drop('ranks', 'rank')

    else:
        raise ValueError("`method` must be 'exact' or 'approx_cdf'")
    
    ht = ht.annotate_globals(**lambda_fields)
    lambda_gc = hl.eval(hl.qchisqtail(p=quantile_p_dict[0.5], df=1, ncp=0, lower_tail=False) /
                        hl.qchisqtail(p=0.5, df=1, ncp=0, lower_tail=True))
    print(f"Lambda GC: {lambda_gc}")

    ht = ht.annotate_globals(**{f'lambda_gc_{p_field}': lambda_gc})
    ht = ht.annotate(**{f'{p_field}': hl.if_else(ht[f'{p_field}'] == 0, 1e-320, ht[f'{p_field}'])}, )
    ht = ht.annotate(**{f'{p_field}_expected_log10': -hl.log10(ht[f'{p_field}_expected'])},)

    return ht

def create_expected_p_ht(pheno:str, ancestry:str, table_name:str, analysis_type:str, method:str, overwrite:bool, misc:bool=False,
                         path: str = None):
    """Expected p-values and lambda GC for a results table (`path`; default: the ht_results/<ANC>/ layout).

    Gene tables: one stratum per max MAF tier plus the Cauchy rows. flexRV_native tables use the
    Cauchy rows only, one stratum per --groups entry (the per-weight-set rows are correlated tests).
    """
    # if ancestry == 'meta':
        # hl.init(backend='batch', app_name=f'expected_p_{pheno}_{ancestry}_{method}_{table_name}_QoBiB')
    if '_to_' in pheno:
        software_type = 'gate_'
    else:
        software_type = ''
    sex_tag = ''
    if pheno.endswith('male') or pheno.endswith('female'):
        sex_tag = f"_{pheno.split('_')[-1]}"
    if path is None:
        path = f'{ANALYSIS_BUCKET}/{software_type}ht_results{sex_tag}{"" if not misc else "_misc"}/{ancestry.upper()}/phenotype_{pheno}/{table_name}.ht'
    success = path.replace('.ht', f'_{method}_expected_p.ht/_SUCCESS')
    if (hl.hadoop_exists(path) and not hl.hadoop_exists(success)) or overwrite:
        overwrite=True
        ht = hl.read_table(path)
        ht.describe()
        if analysis_type == 'variant':
            ht = annotate_expected_pvalue(ht=ht, method=method, p_field='Pvalue')
            ht.describe()
            ht = ht.filter(hl.case()
                            .when(ht.Pvalue > 0.1, hl.rand_bool(0.001))
                            .when(ht.Pvalue > 0.01, hl.rand_bool(0.01))
                            .when(ht.Pvalue > 0.001, hl.rand_bool(0.1))
                            .default(True))
            ht = ht.checkpoint(path.replace('.ht', f'_{method}_expected_p.ht'), overwrite=overwrite,
                            _read_if_exists=not overwrite)
            ht.export(path.replace('.ht', f'_{method}_expected_p.txt.bgz'))
        else:
            ht = ht.key_by('gene_id', 'gene_symbol', 'annotation')
            ht = ht.annotate(max_MAF=hl.if_else(hl.is_missing(ht.max_MAF), -1, ht.max_MAF))
            # Which Pvalue* columns exist depends on --r.corr (Burden-only vs SKAT-O):
            # read them off the table instead of assuming all three are present.
            p_value_fields = [f for f in ht.row_value if f.startswith('Pvalue') and not f.endswith('_log10')]
            if not p_value_fields:
                raise ValueError(f"No Pvalue* column found in {path}")
            tiers = sorted(ht.aggregate(hl.agg.collect_as_set(ht.max_MAF)), reverse=True)
            tiers = [t for t in tiers if t != -1] + ([-1] if -1 in tiers else [])
            if 'Run_group' in ht.row:
                run_groups = sorted(ht.aggregate(hl.agg.filter(ht.max_MAF == -1, hl.agg.collect_as_set(ht.Run_group))))
                strata = [(f"Cauchy_{g.replace(':', '_').replace(';', '_')}", (ht.max_MAF == -1) & (ht.Run_group == g))
                          for g in run_groups]
            else:
                strata = [('Cauchy' if t == -1 else str(t), ht.max_MAF == t) for t in tiers]
            if not strata:
                raise ValueError(f"No rows to compute expected p-values on in {path}")
            print(f"Expected-p strata: {[tag for tag, _ in strata]}")
            for tag, keep in strata:
                sub_ht = ht.filter(keep)
                for p_field in p_value_fields:
                    sub_ht = annotate_expected_pvalue(ht=sub_ht, method=method, p_field=p_field)
                sub_ht.describe()
                sub_ht = sub_ht.transmute_globals(**{f'lambda_gc_maxmaf_{tag}':
                                                    hl.struct(**{f'lambda_gc_{p_field}': sub_ht[f'lambda_gc_{p_field}']
                                                                  for p_field in p_value_fields})})
                sub_ht = sub_ht.checkpoint(path.replace('.ht', f'_{method}_expected_p_{tag}.ht'), overwrite=overwrite,
                                    _read_if_exists=not overwrite)
                sub_ht.export(path.replace('.ht', f'_{method}_expected_p_{tag}.txt.bgz'))
            tags = [tag for tag, _ in strata]
            ht = hl.read_table(path.replace('.ht', f'_{method}_expected_p_{tags[0]}.ht'))
            for tag in tags[1:]:
                tmp_ht = hl.read_table(path.replace('.ht', f'_{method}_expected_p_{tag}.ht'))
                ht = ht.union(tmp_ht)
                ht = ht.annotate_globals(
                    **{f'lambda_gc_maxmaf_{tag}': tmp_ht.index_globals()[f'lambda_gc_maxmaf_{tag}']})
            ht = ht.key_by('gene_id', 'gene_symbol', 'annotation', 'max_MAF')
            ht = ht.checkpoint(path.replace('.ht', f'_{method}_expected_p.ht'), overwrite=overwrite,
                                    _read_if_exists=not overwrite)
    return ht

def discover_pvalue_fields(directory: str) -> list:
    """The Pvalue* columns this run's raw SAIGE output actually contains.

    SAIGE's own column set follows from --r.corr (and from the SAIGE build in
    use) and has changed over time -- e.g. the SKAT-O combined column was
    renamed Pvalue -> Pvalue_ACATO and Pvalue_ACATV was added. Read the header
    instead of hardcoding a mapping that can silently drift out of sync with
    whatever SAIGE build produced these files.
    """
    matches = list_result_files(directory, '.gene.txt')
    if not matches:
        raise ValueError(f"No *.gene.txt files found under {directory}")
    header = read_result_lines(matches[0], 1)[0].strip().split('\t')
    return [c for c in header if c.startswith('Pvalue') and not c.endswith('_log10')]


# --------------------------------------------------------------------------------------------------
# Per-group Cauchy combination
# --------------------------------------------------------------------------------------------------
GROUP_CAUCHY_FILE = 'gene_results_cauchy_by_group.tsv.gz'
CCT_EXCLUDE_FROM_ALL = ('synonymous',)
# Weight label of Beta(1,25) tests (SAIGE writes no Weight column for them)
DEFAULT_SAIGE_WEIGHT = 'Beta_1_25'
# weighted mode on saige-slim (--weighted-slim): one pass runs the group-file weight (a bare `weight`
# line, set WEIGHT) beside these Beta sets. saige-slim composes Beta sets only when more than one pair
# is given, hence Beta_1_1 too. The reported per-group p is the CCT of WEIGHTED_SLIM_CCT_SETS.
WEIGHTED_SLIM_BETA_SETS = '1,25;1,1'
# Results tree of --weighted-slim: step 2 also writes nEff_Burden (--is_output_nEff) for every
# set, so the same nEff >= 10 floor as FlexRV applies.
WEIGHTED_SLIM_DIR = 'weighted_slim_nEff'
WEIGHTED_SLIM_CUSTOM_SET = 'WEIGHT'
WEIGHTED_SLIM_CCT_SETS = (WEIGHTED_SLIM_CUSTOM_SET, DEFAULT_SAIGE_WEIGHT)
SIGN_P = 0.05
GROUP_CAUCHY_REQUIRED_COLS = ('Pvalue_cct_pos', 'Pvalue_cct_neg', 'n_pos_nom', 'n_neg_nom')


def _cauchy_t(p):
    """Per-test Cauchy contribution tan((0.5-p)pi), with the 1/(p pi) small-p limit."""
    p = np.clip(np.asarray(p, dtype=float), 1e-300, 1 - 1e-15)
    small = p < 1e-16
    return np.where(small, 1 / (np.where(small, p, 1) * np.pi), np.tan((0.5 - p) * np.pi))


def _cauchy_p(T):
    """Equal-weight CCT p from the mean Cauchy statistic."""
    T = np.asarray(T, dtype=float)
    return np.where(T > 1e15, 1 / (np.where(T > 1e15, T, 1) * np.pi), cauchy.sf(T))


def read_gene_txt_tests(paths, p_field: str = 'Pvalue_Burden') -> pd.DataFrame:
    """Per-test rows (Cauchy rows dropped) of SAIGE *.gene.txt files, tagged with their chunk.

    Read sequentially: hailtop.fs binds its client session to one asyncio loop, so calling hfs.open
    from worker threads fails on gs:// paths ("ClientSession must be created and used in same loop").
    """
    cols = ['Region', 'Group', 'Weight', 'max_MAF', p_field, 'BETA_Burden', 'SE_Burden', 'MAC', 'Number_rare']

    def _read(path):
        d = read_result_table(path, dtype={'max_MAF': str, 'Weight': str, p_field: str})
        d = d.loc[d.Group != 'Cauchy', [c for c in cols if c in d.columns]]
        d['chunk'] = os.path.basename(path)
        return d

    d = pd.concat([_read(p) for p in paths], ignore_index=True)
    if 'Weight' not in d.columns:
        d['Weight'] = DEFAULT_SAIGE_WEIGHT
    d['p'] = pd.to_numeric(d[p_field], errors='coerce')
    d['_tier'] = pd.to_numeric(d.max_MAF, errors='coerce')
    return d[d.p.notna() & d._tier.notna()].drop(columns=p_field)


def dedup_tests(tests: pd.DataFrame, drop_duplicate_tiers: bool = True) -> pd.DataFrame:
    """The per-test rows that enter the per-group CCTs (one copy of each gene, unique tiers).

    1. Genes split across overlapping interval chunks: keep the chunk carrying the most alleles,
       so a CCT never pools tests from two partial copies of a gene.
    2. drop_duplicate_tiers (U3): within (gene, group, weight), a tier with the same MAC and
       Number_rare as a lower tier is the same variant set (tiers are nested), so it enters once.
    """
    d = tests.copy()
    best = (d.groupby(['Region', 'chunk']).MAC.max().reset_index()
              .sort_values('MAC', ascending=False).drop_duplicates('Region'))
    d = d.merge(best[['Region', 'chunk']], on=['Region', 'chunk'])
    if drop_duplicate_tiers:
        d = d.sort_values('_tier').drop_duplicates(['Region', 'Group', 'Weight', 'MAC', 'Number_rare'])
    return d


def _add_test_columns(d: pd.DataFrame) -> pd.DataFrame:
    """Cauchy statistic and direction flags of each test; one-sided p = p/2 if sign(BETA) agrees, else 1 - p/2."""
    p = d.p.to_numpy()
    sg = np.sign(d.BETA_Burden.to_numpy())
    nom = p < SIGN_P
    d['_t'] = _cauchy_t(p)
    d['_pos'], d['_neg'] = sg > 0, sg < 0
    d['_pos_nom'], d['_neg_nom'] = (sg > 0) & nom, (sg < 0) & nom
    d['_t_pos'] = _cauchy_t(np.where(sg > 0, p / 2, 1 - p / 2))
    d['_t_neg'] = _cauchy_t(np.where(sg < 0, p / 2, 1 - p / 2))
    return d


def _summarise_tests(d: pd.DataFrame, keys: list) -> pd.DataFrame:
    """CCT, direction summaries and most significant test (*_top) per `keys`."""
    g = d.groupby(keys)
    out = g.agg(cct_stat=('_t', 'mean'), n_tests=('_t', 'size'), n_tiers=('_tier', 'nunique'),
                n_weights=('Weight', 'nunique'), MAC=('MAC', 'max'), min_p=('p', 'min'),
                n_pos=('_pos', 'sum'), n_neg=('_neg', 'sum'),
                n_pos_nom=('_pos_nom', 'sum'), n_neg_nom=('_neg_nom', 'sum'),
                t_pos=('_t_pos', 'mean'), t_neg=('_t_neg', 'mean'))
    out['Pvalue_cct'] = _cauchy_p(out.cct_stat)
    out['Pvalue_cct_pos'] = _cauchy_p(out.t_pos)
    out['Pvalue_cct_neg'] = _cauchy_p(out.t_neg)
    top = d.loc[g.p.idxmin()].set_index(keys)
    for c in ['BETA_Burden', 'SE_Burden', 'max_MAF', 'Weight']:
        out[f"{c.replace('_Burden', '')}_top"] = top[c]
    return out.drop(columns=['cct_stat', 't_pos', 't_neg'])


def _split_region(res: pd.DataFrame) -> pd.DataFrame:
    """Region (<gene_id>_<symbol>) -> gene_id, gene_symbol (NA when the gene has no symbol)."""
    parts = res.Region.str.split('_', n=1)
    res.insert(0, 'gene_symbol', parts.str[1].where(~parts.str[1].isin(['', '_'])))
    res.insert(0, 'gene_id', parts.str[0])
    return res.drop(columns='Region').sort_values(['gene_id', 'Group']).reset_index(drop=True)


def group_cauchy_table(tests: pd.DataFrame, drop_duplicate_tiers: bool = True) -> pd.DataFrame:
    """One row per (gene, group), plus ALL (non-synonymous groups): Pvalue_cct is the CCT over the max MAF tiers.

    Direction summaries (used by axaou/discovery.py): n_pos / n_neg, the same among tests with
    p < SIGN_P (*_nom), and Pvalue_cct_pos / _neg, the CCT of the one-sided p in each direction.
    """
    d = _add_test_columns(dedup_tests(tests, drop_duplicate_tiers))
    per_group = _summarise_tests(d, ['Region', 'Group']).reset_index()
    all_groups = _summarise_tests(d[~d.Group.isin(CCT_EXCLUDE_FROM_ALL)], ['Region']).reset_index()
    all_groups.insert(1, 'Group', 'ALL')
    return _split_region(pd.concat([per_group, all_groups], ignore_index=True))


def read_flexrv_native_gene_txt(paths, p_field: str = 'Pvalue_Burden') -> pd.DataFrame:
    """All rows (per weight set and Cauchy) of flexRV_native *.gene.txt files, tagged with their chunk."""
    cols = ['Region', 'Group', 'Run_group', 'Weight', 'max_MAF', p_field, 'BETA_Burden', 'SE_Burden',
            'nEff_Burden', 'MAC', 'Number_rare']

    def _read(path):
        d = read_result_table(path, dtype={'max_MAF': str, 'Weight': str, p_field: str}, na_values=['NA'])
        d = d[[c for c in cols if c in d.columns]]
        d['chunk'] = os.path.basename(path)
        return d

    d = pd.concat([_read(p) for p in paths], ignore_index=True)
    d['p'] = pd.to_numeric(d[p_field], errors='coerce')
    return d[d.p.notna()].drop(columns=p_field)


def _best_chunk(d: pd.DataFrame) -> pd.DataFrame:
    """(Region, chunk) of the chunk carrying the most alleles of each gene (genes split across overlapping intervals)."""
    return (d.groupby(['Region', 'chunk']).MAC.max().reset_index()
              .sort_values('MAC', ascending=False).drop_duplicates('Region'))[['Region', 'chunk']]


def flexrv_native_group_cauchy_table(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per (gene, --groups entry) from read_flexrv_native_gene_txt() rows.

    Pvalue_cct is saige-slim's own Cauchy row for FlexRV groups and the burden p for Beta(1,25)
    groups (pLoF, a single test); Pvalue_cct_recomputed is the equal-weight CCT over the weight sets.
    """
    is_cauchy = (rows.Group == 'Cauchy').to_numpy()
    d = rows[~is_cauchy].copy()
    best = _best_chunk(d)
    d = d.merge(best, on=['Region', 'chunk'])
    slim = (rows[is_cauchy].merge(best, on=['Region', 'chunk'])
            .drop_duplicates(['Region', 'Run_group']).set_index(['Region', 'Run_group']).p)

    d['Group'] = d.Run_group
    d['_tier'] = pd.to_numeric(d.max_MAF, errors='coerce')
    out = _summarise_tests(_add_test_columns(d), ['Region', 'Group'])
    recomputed = out.Pvalue_cct.to_numpy()
    slim_p = slim.reindex(out.index).to_numpy()
    is_beta = out.index.get_level_values('Group').map(
        (d.Weight == DEFAULT_SAIGE_WEIGHT).groupby(d.Group).all()).to_numpy(dtype=bool)
    i = out.columns.get_loc('Pvalue_cct')
    out.insert(i, 'Pvalue_cct_slim', slim_p)
    out.insert(i, 'Pvalue_cct_recomputed', recomputed)
    out['Pvalue_cct'] = np.where(is_beta | np.isnan(slim_p), recomputed, slim_p)

    # weighted mode on saige-slim: Pvalue_cct = CCT of {WEIGHT, Beta_1_25} (Beta_1_1 and slim's own
    # Cauchy row, which pools all three sets, stay out of it); Pvalue_<set> = each set's burden p
    # (min over max MAF tiers).
    wgroups = set(d.loc[d.Weight == WEIGHTED_SLIM_CUSTOM_SET, 'Group'])
    if wgroups:
        dw = d[d.Group.isin(wgroups)]
        cct2 = _summarise_tests(_add_test_columns(dw[dw.Weight.isin(WEIGHTED_SLIM_CCT_SETS)].copy()),
                                ['Region', 'Group']).Pvalue_cct.reindex(out.index)
        per_set = dw.pivot_table(index=['Region', 'Group'], columns='Weight', values='p', aggfunc='min')
        for w in per_set.columns:
            out[f'Pvalue_{w}'] = per_set[w].reindex(out.index)
        in_w = out.index.get_level_values('Group').isin(wgroups)
        out['Pvalue_cct'] = np.where(in_w, cct2, out.Pvalue_cct)
    return _split_region(out.reset_index())


# --------------------------------------------------------------------------------------------------
# Cross-ancestry meta-analysis of flexRV_native results
# --------------------------------------------------------------------------------------------------
FLEXRV_META_FILE = 'gene_results_flexrv_meta.tsv.gz'
FLEXRV_META_PER_SET_FILE = 'gene_results_flexrv_meta_per_set.tsv.gz'
FLEXRV_META_MIN_NEFF = 10.0
FLEXRV_META_PLOF_GROUP = 'pLoF'
FLEXRV_META_PLOF_MIN_MAC = 5.0


def flexrv_meta_tests(rows: pd.DataFrame, n_cases: float, n_controls: float = None,
                      min_neff: float = FLEXRV_META_MIN_NEFF) -> pd.DataFrame:
    """One ancestry's per-weight-set burden tests as signed Z and Stouffer weight.

    rows: read_flexrv_native_gene_txt() output. Z = sign(BETA_Burden) * qnorm(1 - p/2); weight =
    sqrt(Neff * 2 CAF (1 - CAF)) with Neff = 4 n_cases n_controls / (n_cases + n_controls) (N for a
    quantitative trait: n_controls missing) and CAF = MAC / 2N. Tests with nEff_Burden < min_neff
    (a weight set resting on a handful of carriers) are dropped; a test without nEff_Burden
    (Beta(1,25) calls do not write it) is kept.
    """
    d = rows[rows.Group != 'Cauchy']
    d = d.merge(_best_chunk(d), on=['Region', 'chunk'])
    has_controls = n_controls is not None and not pd.isna(n_controls) and n_controls > 0
    n = n_cases + (n_controls if has_controls else 0)
    n_eff_samples = 4.0 * n_cases * n_controls / n if has_controls else float(n)
    caf = d.MAC.to_numpy(dtype=float) / (2.0 * n)
    neff = (pd.to_numeric(d.nEff_Burden, errors='coerce') if 'nEff_Burden' in d.columns
            else pd.Series(np.nan, index=d.index)).to_numpy()
    out = pd.DataFrame({
        'Region': d.Region.to_numpy(), 'Run_group': d.Run_group.to_numpy(), 'Weight': d.Weight.to_numpy(),
        'MAC': d.MAC.to_numpy(),
        'z': np.sign(d.BETA_Burden.to_numpy(dtype=float)) * norm.isf(np.clip(d.p.to_numpy(), 1e-300, 1) / 2),
        'w': np.sqrt(n_eff_samples * 2 * caf * (1 - caf)),
        'nEff_Burden': neff,
    })
    usable = out.z.notna() & (out.w > 0)
    sparse = usable & (out.nEff_Burden < min_neff)
    print(f'  {len(out)} tests, {int((~usable).sum())} without a signed Z or weight, '
          f'{int(sparse.sum())} dropped at nEff_Burden < {min_neff:g}, '
          f'{int((usable & out.nEff_Burden.isna()).sum())} kept without nEff_Burden')
    return out[usable & ~sparse]


def flexrv_meta_table(tests_by_ancestry: dict, cct_sets: tuple = None) -> tuple:
    """Cross-ancestry FlexRV p per (gene, --groups entry) from flexrv_meta_tests() frames keyed by ancestry.

    Each weight set is meta-analysed across the ancestries that tested it (signed Stouffer; the
    ancestries are independent samples), then the weight sets, which are correlated tests of the
    same data, are Cauchy-combined once. cct_sets (weighted_slim: WEIGHT and Beta_1_25) limits the
    Cauchy to those sets and adds each set's meta p as Pvalue_meta_<set>; the per-weight-set table
    keeps every set. Returns (gene x group table, per-weight-set table).
    """
    names = sorted(a.upper() for a in tests_by_ancestry)
    d = pd.concat([t.assign(ancestry=a.upper(), _bit=1 << names.index(a.upper()))
                   for a, t in tests_by_ancestry.items()], ignore_index=True)
    d['_wz'], d['_w2'] = d.w * d.z, d.w ** 2
    keys = ['Region', 'Run_group', 'Weight']
    per_set = d.groupby(keys, sort=False).agg(
        _wz=('_wz', 'sum'), _w2=('_w2', 'sum'), MAC=('MAC', 'sum'), n_ancestries=('ancestry', 'size'),
        _mask=('_bit', 'sum')).reset_index()
    # one test per (gene, group, weight set, ancestry), so the bit sum is the set of ancestries
    per_set['ancestries'] = per_set.pop('_mask').map(
        {m: ','.join(n for i, n in enumerate(names) if m >> i & 1) for m in range(1 << len(names))})
    per_set['Z_meta'] = per_set._wz / np.sqrt(per_set._w2)
    per_set['Pvalue_meta'] = 2 * norm.sf(per_set.Z_meta.abs())
    per_set = per_set.drop(columns=['_wz', '_w2'])

    in_cct = per_set.Weight.isin(cct_sets) if cct_sets else pd.Series(True, index=per_set.index)
    out = flexrv_meta_summary(per_set[in_cct], ['Region', 'Run_group'])
    out.insert(out.columns.get_loc('Pvalue_meta_cct') + 1, 'n_ancestries',
               d[d.Weight.isin(cct_sets) if cct_sets else slice(None)].groupby(['Region', 'Run_group']).ancestry.nunique())
    if cct_sets:
        by_set = per_set.pivot_table(index=['Region', 'Run_group'], columns='Weight', values='Pvalue_meta', aggfunc='min')
        for w in by_set.columns:
            out[f'Pvalue_meta_{w}'] = by_set[w].reindex(out.index)
    out = out.reset_index().rename(columns={'Run_group': 'Group'})
    per_set = per_set.rename(columns={'Run_group': 'Group'})
    return _split_region(out), _split_region(per_set)


def flexrv_meta_summary(per_set: pd.DataFrame, keys: list) -> pd.DataFrame:
    """Per `keys` (gene, group): the CCT over the weight sets of the per-weight-set Stouffer results.

    per_set: one row per (gene, group, weight set) with MAC, Z_meta, Pvalue_meta, Weight, ancestries.
    Besides Pvalue_meta_cct and the most significant weight set (*_top), writes the direction
    summaries axaou/discovery.py reads, defined as in the per-ancestry per-group table but on the
    meta-analysed weight sets: n_pos / n_neg (sign of Z_meta), the same among sets with
    Pvalue_meta < SIGN_P (*_nom), and Pvalue_meta_cct_pos / _neg, the CCT of the one-sided p.
    """
    p = per_set.Pvalue_meta.to_numpy()
    sg = np.sign(per_set.Z_meta.to_numpy())
    nom = p < SIGN_P
    t = pd.DataFrame({
        '_t': _cauchy_t(p),
        '_pos': sg > 0, '_neg': sg < 0, '_pos_nom': (sg > 0) & nom, '_neg_nom': (sg < 0) & nom,
        '_t_pos': _cauchy_t(np.where(sg > 0, p / 2, 1 - p / 2)),
        '_t_neg': _cauchy_t(np.where(sg < 0, p / 2, 1 - p / 2)),
        'MAC': per_set.MAC.to_numpy(), 'Pvalue_meta': p,
    }, index=per_set.index)
    g = t.groupby([per_set[k] for k in keys])
    out = g.agg(n_sets=('_t', 'size'), MAC=('MAC', 'max'), cct_stat=('_t', 'mean'),
                n_pos=('_pos', 'sum'), n_neg=('_neg', 'sum'),
                n_pos_nom=('_pos_nom', 'sum'), n_neg_nom=('_neg_nom', 'sum'),
                t_pos=('_t_pos', 'mean'), t_neg=('_t_neg', 'mean'))
    out.insert(2, 'Pvalue_meta_cct', _cauchy_p(out.cct_stat))
    out['Pvalue_meta_cct_pos'] = _cauchy_p(out.t_pos)
    out['Pvalue_meta_cct_neg'] = _cauchy_p(out.t_neg)
    top = per_set.loc[g.Pvalue_meta.idxmin()].set_index(keys)
    out['Weight_top'], out['Z_top'], out['Pvalue_top'] = top.Weight, top.Z_meta, top.Pvalue_meta
    out['ancestries_top'] = top.ancestries
    return out.drop(columns=['cct_stat', 't_pos', 't_neg'])


def flexrv_meta_plof_floor(res: pd.DataFrame, min_mac: float = FLEXRV_META_PLOF_MIN_MAC) -> pd.DataFrame:
    """Blank the meta p-values of pLoF tests on fewer than `min_mac` minor alleles pooled over ancestries.

    The pLoF group is one Beta(1,25) burden test without nEff_Burden, so the nEff floor never reaches
    it, and on a real quantitative trait a test on one to four alleles can pass the exome-wide
    threshold on a single outlying carrier. Such rows keep their MAC and *_top columns; Pvalue_meta_cct
    and its one-sided versions are set to missing. Pvalue_meta_cct_unfiltered (added for every row)
    holds Pvalue_meta_cct as it was before this rule. min_mac = 0 keeps all.
    """
    res = res.copy()
    res.insert(res.columns.get_loc('Pvalue_meta_cct') + 1, 'Pvalue_meta_cct_unfiltered', res.Pvalue_meta_cct)
    low = ((res.Group == FLEXRV_META_PLOF_GROUP) & (res.MAC < min_mac)).to_numpy()
    res.loc[low, ['Pvalue_meta_cct', 'Pvalue_meta_cct_pos', 'Pvalue_meta_cct_neg']] = np.nan
    print(f'  {int(low.sum())} of {int((res.Group == FLEXRV_META_PLOF_GROUP).sum())} pLoF tests blanked at '
          f'pooled MAC < {min_mac:g}')
    return res


def export_flexrv_meta(directories: dict, group_cauchy_paths: dict, output_directory: str, phenoname: str,
                       min_neff: float = FLEXRV_META_MIN_NEFF, write_per_set: bool = False,
                       plof_min_mac: float = FLEXRV_META_PLOF_MIN_MAC, cct_sets: tuple = None):
    """Write the cross-ancestry FlexRV table of one phenotype (and, with write_per_set, the
    Stouffer result of every weight set: a large diagnostic file).

    directories: ancestry -> directory of that ancestry's flexRV_native *.gene.txt;
    group_cauchy_paths: ancestry -> its gene_results_cauchy_by_group.tsv.gz, read for the case and
    control counts and for the per-ancestry Pvalue_cct columns. An ancestry without results is
    skipped; one with results but no per-group table is an error (load its results first).
    pLoF tests below plof_min_mac pooled alleles get a missing p (flexrv_meta_plof_floor); the
    per-weight-set file is not filtered. cct_sets: see flexrv_meta_table (weighted_slim results).
    """
    import gzip

    tests, per_ancestry_p, sizes, trait_types = {}, {}, {}, set()
    for ancestry, directory in directories.items():
        paths = list_result_files(directory, '.gene.txt')
        if not paths:
            print(f'[{ancestry.upper()}: {phenoname}] no *.gene.txt under {directory}; ancestry skipped')
            continue
        rows = read_flexrv_native_gene_txt(paths)
        if rows.empty:
            # step 2 ran but tested nothing: with N < 1 / (2 * maxMAF) samples a single allele is
            # already above the MAF ceiling, so no marker is admitted and every row is NA
            print(f'[{ancestry.upper()}: {phenoname}] every test under {directory} is NA (no marker admitted: '
                  f'sample too small for the MAF ceiling); ancestry skipped')
            continue
        if not hfs.exists(group_cauchy_paths[ancestry]):
            raise ValueError(f'[{ancestry.upper()}: {phenoname}] {group_cauchy_paths[ancestry]} is missing: '
                             f'load the results of this ancestry before the meta-analysis')
        with hfs.open(group_cauchy_paths[ancestry], 'rb') as f:
            cct = pd.read_csv(f, sep='\t', compression='gzip', na_values=['NA'])
        n_cases, n_controls = cct.n_cases.iloc[0], cct.n_controls.iloc[0]
        if pd.isna(n_cases) or (cct.trait_type.iloc[0] == 'binary' and not n_controls > 0):
            # tables loaded before the saige-slim log parsing was fixed hold n_cases = N, n_controls = NA
            raise ValueError(f'[{ancestry.upper()}: {phenoname}] {group_cauchy_paths[ancestry]} has n_cases={n_cases}, '
                             f'n_controls={n_controls} for a {cct.trait_type.iloc[0]} trait: reload this '
                             f'ancestry (--overwrite-hail-results) before the meta-analysis')
        if 'Run_group' not in rows.columns:
            raise ValueError(f'{directory} holds no flexRV_native results (no Run_group column)')
        print(f'[{ancestry.upper()}: {phenoname}] n_cases={n_cases}, n_controls={n_controls}')
        tests[ancestry] = flexrv_meta_tests(rows, n_cases, n_controls, min_neff)
        sizes[ancestry.upper()] = (n_cases, n_controls)
        trait_types.add(cct.trait_type.iloc[0])
        per_ancestry_p[ancestry.upper()] = cct.set_index(['gene_id', 'Group']).Pvalue_cct
    if not tests:
        raise ValueError(f'[{phenoname}] no flexRV_native results in any of {sorted(directories)}')
    if len(tests) == 1:
        print(f'[{phenoname}] WARNING: one ancestry only ({next(iter(tests)).upper()}); the meta-analysis is that ancestry')

    res, per_set = flexrv_meta_table(tests, cct_sets)
    res = flexrv_meta_plof_floor(res, plof_min_mac)
    index = pd.MultiIndex.from_frame(res[['gene_id', 'Group']])
    for ancestry, p in per_ancestry_p.items():
        res[f'Pvalue_cct_{ancestry}'] = p.reindex(index).to_numpy()
    for table in (res, per_set):
        table.insert(0, 'phenoname', phenoname)
    if len(trait_types) > 1:
        raise ValueError(f'[{phenoname}] trait_type differs between ancestries: {sorted(map(str, trait_types))}')
    # trait type and total sample sizes over the ancestries run, for axaou/discovery.py (as in the
    # per-ancestry table: n_controls is NA for a quantitative trait)
    trait_type = next(iter(trait_types))
    res.insert(1, 'trait_type', trait_type)
    res.insert(2, 'n_cases', sum(n for n, _ in sizes.values()))
    res.insert(3, 'n_controls', sum(c for _, c in sizes.values()) if trait_type == 'binary' else np.nan)
    res.insert(4, 'min_nEff', min_neff)
    res.insert(5, 'min_MAC_pLoF', plof_min_mac)
    res.insert(6, 'ancestries_run', ','.join(sorted(sizes)))
    outputs = [(res, FLEXRV_META_FILE)] + ([(per_set, FLEXRV_META_PER_SET_FILE)] if write_per_set else [])
    for table, name in outputs:
        with hfs.open(f'{output_directory}/{name}', 'wb') as f:
            f.write(gzip.compress(table.to_csv(sep='\t', index=False, na_rep='NA').encode()))
    print(f'FlexRV meta-analysis: {len(res)} gene x group rows, {len(per_set)} weight-set rows -> {output_directory}')
    return res


def export_group_cauchy(directory: str, output_path: str, phenoname: str, trait_type: str = None,
                        n_cases=None, n_controls=None, drop_duplicate_tiers: bool = True) -> pd.DataFrame:
    """Write the per-group CCT table (with direction summaries) for one phenotype's SAIGE gene results.

    trait_type ('binary' / 'continuous'), n_cases and n_controls are written as constant columns so the
    discovery report can classify the phenotype without a separate manifest.
    """
    import gzip

    paths = list_result_files(directory, '.gene.txt')
    if not paths:
        raise ValueError(f"No *.gene.txt files found under {directory}")
    flexrv_native = 'Run_group' in read_result_lines(paths[0], 1)[0].rstrip('\n').split('\t')
    if flexrv_native:
        res = flexrv_native_group_cauchy_table(read_flexrv_native_gene_txt(paths))
    else:
        res = group_cauchy_table(read_gene_txt_tests(paths), drop_duplicate_tiers)
    res.insert(0, 'phenoname', phenoname)
    if trait_type == 'continuous':
        n_controls = None
    for i, (col, val) in enumerate([('trait_type', trait_type), ('n_cases', n_cases), ('n_controls', n_controls)]):
        res.insert(1 + i, col, val)
    with hfs.open(output_path, 'wb') as f:
        f.write(gzip.compress(res.to_csv(sep='\t', index=False, na_rep='NA').encode()))
    print(f'Per-group Cauchy: {len(res)} gene x group rows -> {output_path}')
    return res


def group_cauchy_is_current(path: str) -> bool:
    """True if the per-group CCT table exists and has the direction-summary columns."""
    import gzip

    if not hfs.exists(path):
        return False
    with hfs.open(path, 'rb') as f, gzip.open(f, 'rt') as g:
        header = g.readline().rstrip('\n').split('\t')
    return all(c in header for c in GROUP_CAUCHY_REQUIRED_COLS)


def backfill_group_cauchy(directory: str, output_ht_directory: str, phenoname: str, trait_type: str):
    """Write gene_results_cauchy_by_group.tsv.gz for a phenotype whose gene_results.ht already exists.

    Case / control counts come from the existing HT's globals; the CCT itself only reads *.gene.txt.
    """
    hl.init(master='local[2]', tmp_dir=TMP_BUCKET, default_reference="GRCh38")
    g = hl.eval(hl.read_table(f'{output_ht_directory}/gene_results.ht').globals)
    export_group_cauchy(directory, f'{output_ht_directory}/{GROUP_CAUCHY_FILE}', phenoname, trait_type,
                        n_cases=g.get('n_cases'), n_controls=g.get('n_controls'))


# ---------------------------------------------------------------------------
# load SAIGE outputs into Hail tables
# ---------------------------------------------------------------------------
def load_gene_data(directory: str,
                   output_ht_directory: str,
                   phenoname, 
                   ancestry,
                   gene_ht_map_path: str, 
                   quantitative_trait:bool,
                   null_glmm_log: str,
                   overwrite: bool = False,
                   misc: bool = False,
                   export_cauchy_by_group: bool = True,
                   cauchy_phenoname: str = None,
                   flexrv_native: bool = False):
    """Import SAIGE *.gene.txt into gene_results.ht (+ expected-p HT).

    export_cauchy_by_group: also write gene_results_cauchy_by_group.tsv.gz (per-group CCTs and
    direction summaries; input of axaou/discovery.py). cauchy_phenoname: phenotype label written in that
    table (defaults to phenoname; pass the sex-tagged name for sex-specific runs).
    flexrv_native: saige-slim FlexRV results; also exports one text file per max MAF tier and one
    for the Cauchy rows.
    """

    if flexrv_native:
        # Step 2 can finish with every test NA: with N < 1 / (2 * maxMAF) samples a single allele is
        # above the MAF ceiling and no marker is admitted. There is nothing to load then. The first
        # file is read alone so that a normal phenotype pays for one file, not for all of them.
        paths = list_result_files(directory, '.gene.txt')
        if paths and read_flexrv_native_gene_txt(paths[:1]).empty and read_flexrv_native_gene_txt(paths).empty:
            print(f'[{ancestry.upper()}: {phenoname}] every test under {directory} is NA (no marker admitted: '
                  f'sample too small for the MAF ceiling); nothing loaded')
            return

    hl.init(
        master='local[8]',
        tmp_dir=TMP_BUCKET,
        default_reference="GRCh38",
    )

    def get_heritability_from_log(log_file, quantitative_trait: bool = False):
        import math
        heritability = -1
        with hfs.open(log_file) as f:
            for line in f:
                if line.startswith('Final'):
                    fields = line.strip().split()
                    if len(fields) == 4:
                        try:
                            tau = float(fields[2])
                            if quantitative_trait:
                                tau1 = float(fields[1])
                                heritability = tau / (tau1 + tau)
                            else:
                                heritability = tau / (tau + math.pi ** 2 / 3)
                            break
                        except:
                            logger.warn(f'Could not load heritability from {line}.')
        return heritability

    def get_saige_version_from_log(null_glmm_log):
        version = 'NA'
        with hfs.open(null_glmm_log) as f:
            for line in f:
                if line.startswith('other attached packages:'):
                    try:
                        line2 = f.readline()
                        packages = line2.strip().split()
                        version = [x for x in packages if 'SAIGE' in x][0]
                    except:
                        logger.warning(f'Could not load version number from {line2} in {null_glmm_log}.')
        return version

    def get_inverse_normalize_status(null_glmm_log):
        status = 'Unknown'
        with hfs.open(null_glmm_log) as f:
            for line in f:
                if line.startswith('$invNormalize'):
                    try:
                        status = f.readline().strip().split()[1]
                    except:
                        logger.warning(f'Could not load inv_norm status from {line} in {null_glmm_log}.')
        return status.capitalize()

    def parse_log_p_value(x):
        log_x = hl.if_else(x.contains('E'), -hl.int(x.split("E")[1]) - hl.log10(hl.float64(x.split("E")[0])), -hl.log10(hl.float64(x)))
        return log_x

    heritability = get_heritability_from_log(null_glmm_log,
                                             quantitative_trait) if null_glmm_log else -1.0
    inv_normalized = get_inverse_normalize_status(null_glmm_log) if null_glmm_log else 'NA'
    saige_version = get_saige_version_from_log(null_glmm_log) if null_glmm_log else 'NA'
    output_ht_path = f'{output_ht_directory}/gene_results.ht'
    print(f'Loading: {directory}/*.gene.txt ...')

    p_value_fields = discover_pvalue_fields(directory)
    if not p_value_fields:
        raise ValueError(f"No Pvalue* column found in {directory}/*.gene.txt")
    print(f'P-value columns found in {directory}: {p_value_fields}')

    types = {x: hl.tint32 for x in ('MAC',	'Number_rare', 'Number_ultra_rare')}
    types.update({x: hl.tfloat64 for x in ('max_MAF', 'BETA_Burden', 'SE_Burden')})
    types.update({x: hl.tstr for x in p_value_fields})
    if flexrv_native:
        single_assoc = list_result_files(directory, '.result.singleAssoc.txt')
        if not single_assoc:
            raise ValueError(f"No *.result.singleAssoc.txt files found under {directory}")
        single_variant_ht = hl.import_table(single_assoc[0], delimiter='\t', impute=True, types = {'p.value':hl.tstr},
                                            force=single_assoc[0].endswith(RESULT_GZ))
    elif not phenoname.endswith('male'):
        single_variant_ht = hl.import_table(f'{directory}/result_{phenoname}_chr1_000065419.result.singleAssoc.txt', delimiter='\t', impute=True, types = {'p.value':hl.tstr})
    else:
        single_variant_ht = hl.import_table(f'{directory}/result_*_chrX_000276322.result.singleAssoc.txt', delimiter='\t', impute=True, types = {'p.value':hl.tstr})
    if 'N' in list(single_variant_ht.row_value):
        n_cases = list(single_variant_ht.aggregate(hl.agg.collect_as_set(single_variant_ht.N)))[0]
        n_controls = 0
        N = n_cases
    else:
        n_cases = list(single_variant_ht.aggregate(hl.agg.collect_as_set(single_variant_ht.N_case)))[0]
        n_controls = list(single_variant_ht.aggregate(hl.agg.collect_as_set(single_variant_ht.N_ctrl)))[0]
        N = n_cases + n_controls

    # gzipped chunks (--gzip-results) are small and read whole: force=True
    gene_paths = list_result_files(directory, '.gene.txt')
    ht = hl.import_table(gene_paths, delimiter='\t', impute=True, types=types,
                         force=any(p.endswith(RESULT_GZ) for p in gene_paths))
    ht.describe()
    if heritability == -1.0: heritability = hl.null(hl.tfloat)
    if saige_version == 'NA': saige_version = hl.null(hl.tstr)
    if inv_normalized == 'NA': inv_normalized = hl.null(hl.tstr)

    ht = ht.annotate(**{f'{p_field}_log10': parse_log_p_value(ht[p_field]) for p_field in p_value_fields})
    ht = ht.annotate(**{f'{p_field}': hl.float64(ht[p_field]) for p_field in p_value_fields})
    fields = ht.Region.split('_')
    gene_ht = hl.read_table(gene_ht_map_path).select('interval').distinct()
    ht = ht.key_by(gene_id=fields[0], gene_symbol=fields[1], annotation=ht.Group, phenoname=phenoname, max_MAF=ht.max_MAF).drop('Region', 'Group').naive_coalesce(10).annotate_globals(
        heritability=heritability, saige_version=saige_version, inv_normalized=inv_normalized)
    ht = ht.annotate(total_variants= ht.Number_rare + ht.Number_ultra_rare,
                     interval=gene_ht.key_by('gene_id')[ht.gene_id].interval)
    ht = ht.annotate(CHR= ht.interval.start.contig, POS=ht.interval.start.position)
    ht = ht.annotate_globals(n_cases=n_cases, n_controls=n_controls, N=N)
    ht.describe()
    ht = ht.checkpoint(output_ht_path, overwrite=overwrite, _read_if_exists=not overwrite)

    if export_cauchy_by_group:
        export_group_cauchy(directory, f'{output_ht_directory}/{GROUP_CAUCHY_FILE}',
                            cauchy_phenoname or phenoname,
                            trait_type='continuous' if quantitative_trait else 'binary',
                            n_cases=n_cases, n_controls=n_controls)

    if flexrv_native:
        # The Cauchy rows (missing max_MAF) get no text export of their own: they are in the
        # expected-p exports below and in the per-group table.
        max_maf_tiers = ht.aggregate(hl.agg.filter(hl.is_defined(ht.max_MAF), hl.agg.collect_as_set(ht.max_MAF)))
        print(f'max_MAF tiers found: {sorted(max_maf_tiers)}')
        for max_MAF in sorted(max_maf_tiers, reverse=True):
            ht.filter(ht.max_MAF == max_MAF).export(output_ht_path.replace('.ht', f'_{max_MAF}.txt.bgz'))
    if flexrv_native or not phenoname.endswith('male') or phenoname.startswith('EM_202.2') or phenoname.startswith('EM_236.1') or phenoname.startswith('A10BJ'):
        method = 'exact'
        success = output_ht_path.replace('.ht', f'_{method}_expected_p.ht/_SUCCESS')
        if not hl.hadoop_exists(output_ht_path):
            sys.exit(f'Output HT {output_ht_path} does not exist.')
        elif (hl.hadoop_exists(output_ht_path) and not hl.hadoop_exists(success)) or overwrite:
            ht = create_expected_p_ht(pheno=phenoname, ancestry=ancestry, table_name='gene_results', analysis_type='gene', method='exact', overwrite=True, misc=misc,
                                      path=output_ht_path)
        else:
            ht = hl.read_table(output_ht_path.replace('.ht', f'_{method}_expected_p.ht'))
    ht.show()
    print(ht.count())
    # print(ht.aggregate(hl.agg.counter(ht.annotation)))
    return ht

def load_variant_data(directory: str,
                      output_ht_directory: str,
                      phenoname: str,
                      ancestry: str,
                      quantitative_trait:bool,
                      null_glmm_log: str,
                      extension: str = 'single.txt',
                      overwrite: bool = False,
                      variant_type: str = 'genome',
                      num_partitions: int = 1000,
                      misc: bool = False):
    hl.init(
        master='local[32]',
        tmp_dir=TMP_BUCKET,
        gcs_requester_pays_configuration=REQUESTER_PAYS_PROJECT,
        worker_memory="highmem",
        worker_cores=8,
        default_reference="GRCh38",
    )
    ## Changelog: removed functions  get_cases_and_controls_from_log(log_format) and get_heritability_from_log(log_file, quantitative_trait: bool = False)
    ## and related lines, since saige log has changed and does not contain those information
    ## Example: gsutil cat gs://aou_analysis/v8/variant_results/result/SAS/phenotype_height/result_height_chr1_000000001.variant.log

    def get_heritability_from_log(log_file, quantitative_trait: bool = False):
        import math
        heritability = -1
        with hfs.open(log_file) as f:
            for line in f:
                if line.startswith('Final'):
                    fields = line.strip().split()
                    if len(fields) == 4:
                        try:
                            tau = float(fields[2])
                            if quantitative_trait:
                                tau1 = float(fields[1])
                                heritability = tau / (tau1 + tau)
                            else:
                                heritability = tau / (tau + math.pi ** 2 / 3)
                            break
                        except:
                            logger.warn(f'Could not load heritability from {line}.')
        return heritability

    def get_saige_version_from_log(null_glmm_log):
        version = 'NA'
        with hfs.open(null_glmm_log) as f:
            for line in f:
                if line.startswith('other attached packages:'):
                    try:
                        line2 = f.readline()
                        packages = line2.strip().split()
                        version = [x for x in packages if 'SAIGE' in x][0]
                    except:
                        logger.warning(f'Could not load version number from {line2} in {null_glmm_log}.')
        return version

    def get_inverse_normalize_status(null_glmm_log):
        status = 'Unknown'
        with hfs.open(null_glmm_log) as f:
            for line in f:
                if line.startswith('$invNormalize'):
                    try:
                        status = f.readline().strip().split()[1]
                    except:
                        logger.warning(f'Could not load inv_norm status from {line} in {null_glmm_log}.')
        return status.capitalize()

    def parse_log_p_value(x):
        log_x = hl.if_else(x.contains('E'), -hl.int(x.split("E")[1]) - hl.log10(hl.float64(x.split("E")[0])), -hl.log10(hl.float64(x)))
        return log_x

    heritability = get_heritability_from_log(null_glmm_log,
                                             quantitative_trait) if null_glmm_log else -1.0
    inv_normalized = get_inverse_normalize_status(null_glmm_log) if null_glmm_log else 'NA'
    saige_version = get_saige_version_from_log(null_glmm_log) if null_glmm_log else 'NA'
    output_ht_path = f'{output_ht_directory}/{variant_type}_variant_results.ht'
    if not hfs.exists(f'{output_ht_path}/_SUCCESS') or overwrite:
        ht = hl.import_table(f'{directory}/*.{extension}', delimiter='\t', impute=True, types = {'p.value':hl.tstr})
        print(f'Loading: {directory}/*.{extension} ...')
        if heritability == -1.0: heritability = hl.null(hl.tfloat)
        if saige_version == 'NA': saige_version = hl.null(hl.tstr)
        if inv_normalized == 'NA': inv_normalized = hl.null(hl.tstr)

        if 'N' in list(ht.row_value):
            n_cases = list(ht.aggregate(hl.agg.collect_as_set(ht.N)))[0]
            n_controls = 0
            N = n_cases
            ht = ht.annotate(
                **{'p.value.NA': hl.missing(hl.tfloat64),
                'Is.SPA': hl.missing(hl.tbool),
                'AF_case': hl.missing(hl.tfloat64),
                'AF_ctrl': hl.missing(hl.tfloat64),
                }
            )
        elif 'N_event' in list(ht.row_value):
            n_cases = list(ht.aggregate(hl.agg.collect_as_set(ht.N_event)))[0]
            n_controls = list(ht.aggregate(hl.agg.collect_as_set(ht.N_censor)))[0]
            N = n_cases + n_controls
            ht = ht.annotate(
                AF_case = ht.AF_event,
                AF_ctrl = ht.AF_censor,
            )
        else:
            n_cases = list(ht.aggregate(hl.agg.collect_as_set(ht.N_case)))[0]
            n_controls = list(ht.aggregate(hl.agg.collect_as_set(ht.N_ctrl)))[0]
            N = n_cases + n_controls

        ht = ht.key_by(locus=hl.locus(ht.CHR, ht.POS, reference_genome = 'GRCh38'), alleles=[ht.Allele1, ht.Allele2],
                    phenoname=phenoname).distinct().naive_coalesce(num_partitions)
        ht = ht.transmute(Pvalue=ht['p.value']).annotate_globals(
            heritability=heritability, saige_version=saige_version,
            inv_normalized=inv_normalized)
        ht = ht.drop('Allele1', 'Allele2')
        ht = ht.annotate(Pvalue_log10 = parse_log_p_value(ht.Pvalue))
        ht = ht.annotate(Pvalue = hl.float64(ht.Pvalue))
        ht = ht.select('CHR', 'POS', 'MarkerID', 'AC_Allele2', 'AF_Allele2', 'MissingRate', 'BETA', 'SE', 'Tstat', 'var', 
        'Pvalue', 'Pvalue_log10', 'p.value.NA', 'Is.SPA', 'AF_case', 'AF_ctrl')
        ht = ht.annotate_globals(n_cases=n_cases, n_controls=n_controls, N=N)
        ht = ht.checkpoint(output_ht_path, overwrite=overwrite, _read_if_exists=not overwrite)
    ht = hl.read_table(output_ht_path)
    ht.describe()
    ht.show()
    if not phenoname.endswith('male') or phenoname.startswith('EM_202.2') or phenoname.startswith('EM_236.1') or phenoname.startswith('A10BJ'):
        overflow_ht = ht.filter(hl.is_nan(ht.Pvalue) | (ht.Pvalue < 1e-1000))
        if overflow_ht.count() > 0:
            warnings.warn(f'Overflowed p-value found in {overflow_ht.count()} variants.')
        print(ht.count())

        rsid_ht = hl.experimental.load_dataset(name='dbSNP', version='154',
                                        reference_genome='GRCh38')
        
        method = 'approx_cdf'
        success = output_ht_path.replace('.ht', f'_{method}_expected_p.ht/_SUCCESS')
        if not hl.hadoop_exists(output_ht_path):
            sys.exit(f'Output HT {output_ht_path} does not exist.')
        elif (hl.hadoop_exists(output_ht_path) and not hl.hadoop_exists(success)) or overwrite:
            ht = create_expected_p_ht(pheno=phenoname, ancestry=ancestry, table_name=f'{variant_type}_variant_results', analysis_type='variant', method='approx_cdf', overwrite=True, misc=misc,
                                      path=output_ht_path)
            ht = ht.annotate(rsID=rsid_ht[ht.locus, ht.alleles].rsid)
        else:
            ht = hl.read_table(output_ht_path.replace('.ht', f'_{method}_expected_p.ht'))
        ht.show()
    print(ht.count())
    return ht


# ---------------------------------------------------------------------------
# SAIGE step 2 and null model
# ---------------------------------------------------------------------------
def run_saige(
    p: Batch,
    phenoname: str,
    ancestry:str,
    output_root: str,
    model_file: str,
    variance_ratio_file: str,
    sparse_grm_file: str,
    geno_file: ResourceGroup,
    samples_file: ResourceGroup,
    docker_image: str,
    group_file: str,
    groups: str,
    trait_type: str,
    chrom: str,
    max_maf_for_group: str,
    variant_type:str,
    min_mac: int = 1,
    min_maf: float = 0,
    memory: str = "",
    storage: str = "10Gi",
    add_suffix: str = "",
    pgen: bool = False,
    r_corr: float = 1.0,
):
    """
    Change log:
    use_bgen and log_pvalue are defaults now
    - Removed --IsOutputlogPforSingle, --sparseSigmaFile, --IsOutputPvalueNAinGroupTestforBinary, IsOutputBETASEinBurdenTest, IsOutputAFinCaseCtrl
    - Added --sparseGRMFile, --sparseGRMSampleIDFile, --is_fastTest, --is_output_markerList_in_groupTest
    - Changed --maxMAFforGroupTest to --maxMAF_in_groupTest, --IsSingleVarinGroupTest to --is_single_in_groupTest
    :param p:
    :param output_root:
    :param model_file:
    :param variance_ratio_file:
    :param sparse_grm_file:
    :param bgen_file:
    :param samples_file:
    :param docker_image:
    :param group_file:
    :param use_bgen:
    :param trait_type:
    :param chrom:
    :param min_mac:
    :param min_maf:
    :param max_maf_for_group:
    :param memory:
    :param storage:
    :param add_suffix:
    :return:
    """
    MKL_OFF = "export MKL_NUM_THREADS=1; export MKL_DYNAMIC=false; export OMP_NUM_THREADS=1; export OMP_DYNAMIC=false; "
    analysis_type = "gene" if group_file is not None else "variant"
    run_saige_task: Job = (
        p.new_job(name=f"run_saige{'' if analysis_type=='variant' else '_gene'}_{phenoname}_{ancestry}", attributes={"analysis_type": analysis_type, "ancestry": ancestry})
        .cpu(1)
        .storage(storage)
        .image(docker_image)
        .memory(memory)
    )  # Step 2 is single-threaded only

    if analysis_type == "gene":
        run_saige_task.declare_resource_group(
            result={
                f"{add_suffix}gene.txt": "{root}",
                f"result.singleAssoc.txt": "{root}.singleAssoc.txt",
            }
        )
    else:
        run_saige_task.declare_resource_group(result={"single_variant.txt": "{root}"})
    command = (
        f"set -o pipefail; {MKL_OFF} pixi run --manifest-path /app/pixi.toml Rscript /usr/local/bin/step2_SPAtests.R "
        # f"set -o pipefail; {MKL_OFF} Rscript /usr/local/bin/step2_SPAtests.R "
        f"--vcfField=GT "
        f"--maxMissing=0.2 "
        f"--minMAF={min_maf} " 
        f"--minMAC={min_mac} " 
        f"--sampleFile={samples_file} " 
        f"--GMMATmodelFile={model_file} " 
        f"--varianceRatioFile={variance_ratio_file} " 
        f"--AlleleOrder=ref-first " 
        f"--SAIGEOutputFile={run_saige_task.result} "
        f"--is_fastTest=FALSE "
        f"--is_noadjCov=FALSE "
    )
    if analysis_type == "gene":
        # Only meaningful for set-based tests: selects Burden-only vs SKAT-O in
        # step2_SPAtests.R. Whatever Pvalue_* columns that produces are discovered
        # from the output header in load_gene_data() rather than hardcoded here.
        command += f"--r.corr={r_corr} "
    if not pgen:
        command += f"--bgenFile={geno_file.bgen} " 
        command += f'--bgenFileIndex={geno_file["bgen.bgi"]} '
        command += f"--chrom={chrom} "  
    else:
        command += f"--pgenPrefix={geno_file} " 
        command += f"--chrom={chrom} "  

    if variant_type == 'exome':
        command += (f"--cateVarRatioMinMACVecExclude=0.5,1.5,2.5,3.5,4.5,5.5,10.5,15.5,20.5 " 
                    f"--cateVarRatioMaxMACVecInclude=1.5,2.5,3.5,4.5,5.5,10.5,15.5,20.5 " )
    if analysis_type == "gene":
        if trait_type == "binary":
            command += (
                f"--is_output_moreDetails=TRUE "
            )
        command += (
            f"--groupFile={group_file} " 
            f"--annotation_in_groupTest={groups} "
            f"--is_output_markerList_in_groupTest=TRUE "
            f"--maxMAF_in_groupTest={max_maf_for_group} "
            f"--is_single_in_groupTest=TRUE "
            f"--sparseGRMFile={sparse_grm_file} "
            f"--sparseGRMSampleIDFile={sparse_grm_file}.sampleIDs.txt "
        )
    command += f"--LOCO=FALSE 2>&1 | tee {run_saige_task.stdout}; "
    if analysis_type == "gene":
        command += (
            f"input_length=$(wc -l {group_file} | awk '{{print $1}}'); "
            f"output_length=$(wc -l {run_saige_task.result[f'{add_suffix}gene.txt']} | awk '{{print $1}}'); "
            f"echo 'Got input:' $input_length 'output:' $output_length | tee -a {run_saige_task.stdout}; "
            f"if [[ $input_length > 0 ]]; then echo 'got input' | tee -a {run_saige_task.stdout}; "
            f"if [[ $output_length == 1 ]]; then echo 'but not enough output' | tee -a {run_saige_task.stdout}; "
            f"rm -f {run_saige_task.result[f'{add_suffix}gene.txt']} exit 1; fi; fi"
        )
    run_saige_task.command(command)
    # Check paths:
    if analysis_type == "gene":
        run_saige_task.command(f'dir={run_saige_task.result[f"{add_suffix}gene.txt"]}')
        run_saige_task.command(f'parentdir="$(dirname "$dir")"')
        run_saige_task.command(f'ls -lh $parentdir')

    p.write_output(run_saige_task.result, output_root)
    p.write_output(run_saige_task.stdout, f"{output_root}.{analysis_type}.log")
    return run_saige_task

# Merges the per-call gene outputs: the first file's columns (NA where a call lacks one) plus
# Run_group, the call a row came from. Tests of the Beta(1,25) calls (`betas`) get Weight `betaw`.
MERGE_GROUP_CALLS_AWK = (
    'BEGIN {FS="\t"; OFS="\t"; split(labs, lab, "|"); nb=split(betas, bl, "|"); '
    'for (i=1; i<=nb; i++) isb[bl[i]]=1} '
    'FNR==1 {fi++; for (k in m) delete m[k]; for (i=1; i<=NF; i++) m[$i]=i; '
    'if (fi==1) {n=NF; for (i=1; i<=NF; i++) h[i]=$i; print $0, "Run_group"} next} '
    '{line=""; for (i=1; i<=n; i++) {v=(h[i] in m) ? $(m[h[i]]) : "NA"; '
    'if (h[i]=="Weight" && (lab[fi] in isb) && $(m["Group"])!="Cauchy") v=betaw; '
    'line=line v OFS} print line lab[fi]}'
)


def run_saige_slim(
    p: Batch,
    phenoname: str,
    ancestry: str,
    output_root: str,
    model_file: str,
    variance_ratio_file: str,
    sparse_grm_file: str,
    geno_file: ResourceGroup,
    group_file: str,
    calls: list,
    flexrv_score: str,
    trait_type: str,
    chrom: str,
    max_maf: str,
    memory: str = "10G",
    storage: str = "10Gi",
    r_corr: float = 1.0,
    min_case_count: int = 0,
    separation_check: str = "warn",
    weight_sets: str = None,
    gzip_results: bool = False,
):
    """Gene-based step 2 on saige-slim (PGEN input) for flexRV_native and weighted mode.

    One saige-slim call per (group, use_flexrv) in `calls` (see flexrv_native_calls), all on the
    same scored group file, merged into one .gene.txt with a Run_group column. A call without
    FlexRV is the default Beta(1,25) burden, unless weight_sets is given (weighted mode, see
    WEIGHTED_SLIM_BETA_SETS): then each call runs the group-file weight set and these Beta sets in
    one pass, and the Weight column is saige-slim's own.
    gzip_results: the merged .gene.txt and the .result.singleAssoc.txt are gzipped in the job, so the
    bucket holds <root>.gene.txt.gz and <root>.result.singleAssoc.txt.gz (the log stays plain).
    """
    MKL_OFF = "export MKL_NUM_THREADS=1; export MKL_DYNAMIC=false; export OMP_NUM_THREADS=1; export OMP_DYNAMIC=false; "
    j: Job = (
        p.new_job(name=f"run_saige_gene_{phenoname}_{ancestry}", attributes={"analysis_type": "gene", "ancestry": ancestry})
        .cpu(1)
        .storage(storage)
        .image(SAIGE_SLIM_DOCKER_IMAGE)
        .memory(memory)
    )
    gz = RESULT_GZ if gzip_results else ""
    j.declare_resource_group(result={f"gene.txt{gz}": "{root}" + gz,
                                     f"result.singleAssoc.txt{gz}": "{root}.singleAssoc.txt" + gz})
    # with gzip_results the merged table is written plain to the job's scratch, checked, then gzipped
    gene_out = "${BATCH_TMPDIR}/merged.gene.txt" if gzip_results else j.result["gene.txt"]

    # The pvar IDs are rewritten to the group files' CHROM:POS:REF:ALT, and plink2's chrPAR1/2 to
    # chrX (otherwise the pseudoautosomal genes are dropped).
    pvar = "pvar_chr_pos_ref_alt.pvar"
    command = (
        f"set -o pipefail; "
        f"awk 'BEGIN {{OFS=\"\\t\"}} /^#/ {{print; next}} "
        f"{{sub(/^chrPAR[12]$/, \"chrX\", $1); $3=$1\":\"$2\":\"$4\":\"$5; print}}' "
        f"{geno_file.pvar} > {pvar}; "
        f": > {j.stdout}; "
        f"if [[ ! -s {group_file} ]]; then echo 'group file is empty: no gene of this ancestry in this interval. "
        f"Rerun the launcher: intervals with an empty group file get no step-2 job.' | tee -a {j.stdout}; exit 1; fi; "
    )
    shared_flags = (
        f"--GMMATmodelFile={model_file} --varianceRatioFile={variance_ratio_file} "
        f"--pgenFile={geno_file.pgen} --pvarFile={pvar} --psamFile={geno_file.psam} --chrom={chrom} "
        f"--groupFile={group_file} "
        f"--sparseGRMFile={sparse_grm_file} --sparseGRMSampleIDFile={sparse_grm_file}.sampleIDs.txt "
        f"--maxMissing=0.2 --minMAF=0 --minMAC=1 --r.corr={r_corr} "
        f"--is_fastTest=FALSE --is_noadjCov=FALSE --LOCO=FALSE "
        f"--is_output_markerList_in_groupTest=TRUE "
        f"--cateVarRatioMinMACVecExclude=0.5,1.5,2.5,3.5,4.5,5.5,10.5,15.5,20.5 "
        f"--cateVarRatioMaxMACVecInclude=1.5,2.5,3.5,4.5,5.5,10.5,15.5,20.5 "
        f"--minCaseCount={min_case_count} --separationCheck={separation_check} "
        + ("--is_output_moreDetails=TRUE " if trait_type == "binary" else "")
    )
    flexrv_flags = (f"--flexRV_score={flexrv_score} --flexRV_maxMAF={max_maf} --flexRV_lofAnno=pLoF "
                    f"--is_output_nEff=TRUE ")
    plain_flags = f"--maxMAF_in_groupTest={max_maf} " + (
        f'--weights.beta="{weight_sets}" --is_output_weight_column=TRUE --is_output_nEff=TRUE '
        if weight_sets else "")
    parts, labels = [], []
    single_src = f"${{BATCH_TMPDIR}}/group_call_0"
    if weight_sets:
        # saige-slim c09b7890 bug: with --r.corr=1 (BURDEN) the C++ side returns no MAFVec, and with
        # --is_single_in_groupTest=TRUE region_postprocess then calls dbeta(NULL, a, b) for every Beta
        # set ("Non-numeric argument to mathematical function"). The multi-set calls therefore run
        # without single-variant tests, and the single-variant file comes from an extra pass with
        # the group-file weight alone (K = 1 custom set: no dbeta). Its gene output is not used.
        single_src = f"${{BATCH_TMPDIR}}/single_variant_pass"
        command += (
            f"echo '===== single-variant pass, group {calls[0][0]} =====' | tee -a {j.stdout}; "
            f"{MKL_OFF} Rscript /usr/local/bin/step2_SPAtests.R "
            f"--SAIGEOutputFile={single_src} --annotation_in_groupTest={calls[0][0]} {shared_flags}"
            f"--is_single_in_groupTest=TRUE --maxMAF_in_groupTest={max_maf} 2>&1 | tee -a {j.stdout}; "
        )
    for k, (entry, use_flexrv) in enumerate(calls):
        parts.append(f"${{BATCH_TMPDIR}}/group_call_{k}")
        labels.append(entry.replace(':', ';'))
        command += (
            f"echo '===== step 2, group {labels[-1]} =====' | tee -a {j.stdout}; "
            f"{MKL_OFF} Rscript /usr/local/bin/step2_SPAtests.R "
            f"--SAIGEOutputFile={parts[-1]} --annotation_in_groupTest={entry} {shared_flags}"
            # single-variant tests do not depend on the group: run them in the first call only
            + f"--is_single_in_groupTest={'TRUE' if k == 0 and not weight_sets else 'FALSE'} "
            + (flexrv_flags if use_flexrv else plain_flags)
            + f"2>&1 | tee -a {j.stdout}; "
        )
    beta_labels = "" if weight_sets else "|".join(
        lab for lab, (_, use_flexrv) in zip(labels, calls) if not use_flexrv)
    command += (
        f"awk -v 'labs={'|'.join(labels)}' -v 'betas={beta_labels}' -v 'betaw={DEFAULT_SAIGE_WEIGHT}' "
        f"'{MERGE_GROUP_CALLS_AWK}' {' '.join(parts)} > {gene_out}; "
        + (f"cp {single_src}.singleAssoc.txt {j.result['result.singleAssoc.txt']}; " if not gzip_results else "")
        + f"if [[ $(wc -l < {group_file}) -gt 0 && $(wc -l < {gene_out}) -le 1 ]]; then "
        f"echo 'group file not empty but no gene tested' | tee -a {j.stdout}; exit 1; fi"
    )
    if gzip_results:
        # -n: no name or timestamp in the header, so the same table gives the same bytes
        command += (
            f"; gzip -nc {gene_out} > {j.result[f'gene.txt{gz}']} && "
            f"gzip -nc {single_src}.singleAssoc.txt > {j.result[f'result.singleAssoc.txt{gz}']}"
        )
    j.command(command)

    p.write_output(j.result, output_root)
    p.write_output(j.stdout, f"{output_root}.gene.log")
    return j


def fit_null_glmm(
    p: Batch,
    ancestry:str,
    output_root: str,
    phenoname: str,
    pheno_file: Resource,
    sex_tag: str,
    trait_type: str,
    covariates: str,
    plink_file_root: str,
    docker_image: str,
    variant_type:str,
    sparse_grm: Resource = None,
    sparse_grm_extension: str = None,
    inv_normalize: bool = True,
    skip_model_fitting: bool = False,
    n_threads: int = 16,
    storage: str = "10Gi",
    memory: str = "60G",
    non_pre_emptible: bool = False,
):
    """
    Change log:
    - Removed --minCovariateCount, sparseSigma output
    - Added --useSparseGRMforVarRatio, --useSparseGRMtoFitNULL
    :param p:
    :param output_root:
    :param phenoname:
    :param pheno_file:
    :param sex_tag:
    :param trait_type:
    :param covariates:
    :param plink_file_root:
    :param docker_image:
    :param sparse_grm:
    :param sparse_grm_extension:
    :param inv_normalize:
    :param skip_model_fitting:
    :param n_threads:
    :param storage:
    :param memory:
    :param non_pre_emptible:
    :return:
    """

    pheno_col = "value" if trait_type != 'survival' else "secondEvent"
    user_id_col = "userId" if phenoname.startswith('random') else "person_id"
    if trait_type == 'survival': user_id_col = "s"
    in_bfile = p.read_input_group(
        **{ext: f"{plink_file_root}.{ext}" for ext in ("bed", "bim", "fam")}
    )
    fit_null_task = (
        p.new_job(
            name=f"fit_null_model_{phenoname}_{ancestry}",
            attributes={ "ancestry": ancestry},
        )
        .storage(storage)
        .image(docker_image)
    )
    if non_pre_emptible:
        fit_null_task._cpu = None
        fit_null_task._memory = None
        fit_null_task._machine_type = "n1-highmem-32"
        fit_null_task._preemptible = True
    else:
        fit_null_task = fit_null_task.cpu(n_threads).memory(memory)
    output_files = {
        ext: f'{{root}}{ext if ext.startswith("_") else "." + ext}'
        for ext in (
            "rda",
            f"varianceRatio.txt",
        )
    }

    fit_null_task.declare_resource_group(null_glmm=output_files)
    bim_fix_command = f"perl -pi -e s/^chr// {in_bfile.bim}"

    command = (
        f"set -o pipefail; pixi run --manifest-path /app/pixi.toml Rscript /usr/local/bin/step1_fitNULLGLMM.R "
        # f"set -o pipefail; Rscript /usr/local/bin/step1_fitNULLGLMM.R "
        f"--sparseGRMFile={sparse_grm[sparse_grm_extension]} "
        f'--sparseGRMSampleIDFile={sparse_grm[f"{sparse_grm_extension}.sampleIDs.txt"]} '
        f"--plinkFile={in_bfile} "
        f"--useSparseGRMtoFitNULL=TRUE "
        f"--phenoFile={pheno_file} "
        f"--covarColList={covariates} "
        f"--phenoCol={pheno_col} "
        f"--sampleIDColinphenoFile={user_id_col} "
        f"--traitType={trait_type} "
        f"--isCateVarianceRatio=TRUE "
        f"--useSparseGRMforVarRatio=TRUE "
        f"--outputPrefix={fit_null_task.null_glmm} "
        f"--outputPrefix_varRatio={fit_null_task.null_glmm} "
        f"--skipModelFitting={str(skip_model_fitting).upper()} "
        f"--usePCGwithSparseGRM=TRUE "
    )
    if sex_tag != '':
        command += f"--sexCol=sex "
        command += "--FemaleCode=0 "
        command += "--MaleCode=1 "
        if sex_tag == '_male':
            command += "--MaleOnly=TRUE "
        elif sex_tag == '_female':
            command += "--FemaleOnly=TRUE "
    if inv_normalize:
        command += "--invNormalize=TRUE "
    if variant_type == 'exome':
        command += (f"--cateVarRatioMinMACVecExclude=0.5,1.5,2.5,3.5,4.5,5.5,10.5,15.5,20.5 " 
                    f"--cateVarRatioMaxMACVecInclude=1.5,2.5,3.5,4.5,5.5,10.5,15.5,20.5 " )
    if trait_type == 'survival':
        command += f"--eventTimeCol=TTE "
        command += f"--eventTimeBinSize=1 "
        command += f"--traceCVcutoff=0.0025 "
        command += f"--ratioCVcutoff=0.001 "
    command += f"--nThreads={n_threads} --LOCO=FALSE 2>&1 | tee {fit_null_task.stdout}"
    command = "; ".join([bim_fix_command, command])
    fit_null_task.command(command)
    # Check paths:
    # fit_null_task.command(f'dir={fit_null_task.null_glmm[f"rda"]}')
    # fit_null_task.command(f'parentdir="$(dirname "$dir")"')
    # fit_null_task.command(f'ls -lh $parentdir')

    p.write_output(fit_null_task.null_glmm, output_root)
    p.write_output(fit_null_task.stdout, f"{output_root}.log")
    # Runtimes: 8 threads: ~5 minutes of 100% CPU (~3G RAM), followed by ~9 minutes of 800% (~6G RAM)
    return fit_null_task


# ---------------------------------------------------------------------------
# group files: one .gene.txt per interval, with the score or the weight line
# ---------------------------------------------------------------------------
def export_gene_group_file(interval, ancestry, mode, target_col, gene_map_source, output_dir,
                           top_pct=None, gene_map_tag=None):
    MIN_VARIANTS = 2


    if gene_map_source not in GENE_MAP_SOURCES:
        raise ValueError(f"gene_map_source must be one of {sorted(GENE_MAP_SOURCES)}, got '{gene_map_source}'")
    if top_pct is not None and mode != 'weighted':
        raise ValueError(f"top_pct is only supported in 'weighted' mode, got mode '{mode}'")

    hl.init(
        master='local[*]',
        tmp_dir=TMP_BUCKET,
        default_reference="GRCh38",
        spark_conf={
            "spark.driver.memory":          "20g",
            "spark.executor.memory":        "20g",
        }
    )

    def gene_label(ht):
        return (
            hl.if_else(hl.is_missing(ht.gene_id), '_', ht.gene_id)
            + '_'
            + hl.if_else(hl.is_missing(ht.gene_symbol), '_', ht.gene_symbol)
        )

    def repeat_annotation(ht):
        return ht.annotate(annotation=(ht.annotation + ' ') * hl.len(ht.variants))

    def finalize_and_export(var_ht, anno_ht, weight_ht, output_path):
        if weight_ht is None:
            group_ht = var_ht.union(anno_ht)
        else:
            group_ht = var_ht.union(anno_ht).union(weight_ht)

        group_ht = group_ht.group_by('gene', 'tag').aggregate(
            info=hl.agg.collect(group_ht.info)
        )
        group_ht = group_ht.annotate(info=hl.str(' ').join(group_ht.info))

        # Split on ',' instead of ':'
        tag_base = hl.if_else(
            group_ht.tag.contains(','),
            group_ht.tag.split(',')[0],
            group_ht.tag,
        )
        tag_suffix_str = hl.if_else(
            group_ht.tag.contains(','),
            group_ht.tag.split(',')[1],
            '',
        )
        # saige-slim needs the score line right after anno
        base_order = hl.dict({'var': 0, 'anno': 1, 'score': 2, 'weight': 3})
        group_ht = group_ht.annotate(
            tag_rank=base_order[tag_base],
            tag_suffix=tag_suffix_str,
        )
        group_ht = group_ht.order_by(group_ht.gene, group_ht.tag_rank, group_ht.tag_suffix)
        group_ht = group_ht.drop('tag_rank', 'tag_suffix')

        group_ht.export(output_path, header=False, delimiter=' ')

    def group_by_gene(ht, extra_aggs=None):
        aggs = dict(
            variants=hl.flatten(hl.agg.collect(ht.variants)),
            annotation=hl.agg.take(ht.annotation, 1)[0],
        )
        if extra_aggs:
            aggs.update(extra_aggs)
        return ht.group_by(gene=gene_label(ht)).aggregate(**aggs)

    def resolve_weight_array_expr(ht, target_col):
        if target_col is None:
            raise ValueError(f"target_col must be specified for '{mode}' mode")
        pred_fields = set(ht.preds_missense.dtype.element_type.fields)
        if target_col not in pred_fields:
            raise ValueError(
                f"target_col '{target_col}' not found in 'preds_missense' "
                f"(fields: {sorted(pred_fields)})"
            )
        return lambda h: h.preds_missense

    def compute_gene_missense_mean(ht, weight_array_expr, target_col):
        # Gene-level mean of the *non-missing* raw missense scores, used to
        # mean-impute variants whose score is missing. Genes with no scored
        # missense variants at all get a mean of 0 (nothing to impute from).
        missense_ht = ht.filter(is_missense_annotation_expr(ht))
        scores_ht = missense_ht.select(
            gene=gene_label(missense_ht),
            raw_score=weight_array_expr(missense_ht).map(lambda w: hl.float64(w[target_col])),
        ).explode('raw_score')
        mean_ht = scores_ht.group_by('gene').aggregate(gene_mean=hl.agg.mean(scores_ht.raw_score))
        return mean_ht.annotate(
            gene_mean=hl.if_else(
                hl.is_missing(mean_ht.gene_mean) | hl.is_nan(mean_ht.gene_mean),
                hl.float64(0),
                mean_ht.gene_mean,
            )
        )

    def group_all_annotations(ht, weight_expr=None):
        # Repeat each row's annotation label once per its own variant *before*
        # grouping, since a gene can span several annotation categories here
        # (unlike the flexRV branch, which groups missense/pLoF separately).
        ht = ht.annotate(annotation_repeated=hl.map(lambda _: ht.annotation, ht.variants))
        if weight_expr is not None:
            ht = ht.annotate(weights=weight_expr(ht))
        # Build agg exprs off the final `ht` only -- each `.annotate()` above
        # returns a new table, and Hail requires agg exprs to share its source.
        extra_aggs = {'annotation_repeated': hl.flatten(hl.agg.collect(ht.annotation_repeated))}
        if weight_expr is not None:
            extra_aggs['weights'] = hl.flatten(hl.agg.collect(ht.weights))
        grouped = group_by_gene(ht, extra_aggs=extra_aggs)
        return grouped.filter(hl.len(grouped.variants) >= MIN_VARIANTS)

    def is_missense_annotation_expr(ht) -> hl.expr.BooleanExpression:
        return hl.literal(MISSENSE_ANNOTATIONS).contains(ht.annotation)

    def _hl_round(x: hl.expr.Float64Expression, ndigits: int = 3) -> hl.expr.Float64Expression:
        factor = hl.float64(10 ** ndigits)
        return hl.floor(x * factor + 0.5) / factor


    # --gene-map-tag: a copy of the processed map with extra weight fields (e.g. 'scallionML',
    # written by create_annot.py --add-weights); same rows and variants as the untagged map.
    tag_suffix = f'_{gene_map_tag}' if gene_map_tag else ''
    gene_ht_path = f'{ANALYSIS_BUCKET}/data/utils/gene_map/{gene_map_source}/aou_{ancestry.upper()}_gene_map_processed_{TRANCHE}{tag_suffix}.ht'
    gene_ht = hl.read_table(gene_ht_path)
    gene_ht = hl.filter_intervals(gene_ht, [interval])

    if mode == 'flexRV_native':
        # One `score,<NAME>` line for saige-slim's FlexRV; missense + pLoF variants only.
        # Score: target_col for missense (gene mean where missing), 1.0 for pLoF.
        weight_array_expr = resolve_weight_array_expr(gene_ht, target_col)
        gene_mean_ht = compute_gene_missense_mean(gene_ht, weight_array_expr, target_col)

        gene_ht = gene_ht.filter(is_missense_annotation_expr(gene_ht) | (gene_ht.annotation == 'pLoF'))
        gene_ht = gene_ht.annotate(
            gene_mean_score=hl.or_else(gene_mean_ht[gene_label(gene_ht)].gene_mean, hl.float64(0))
        )
        raw = weight_array_expr(gene_ht).map(
            lambda w: hl.or_else(hl.float64(w[target_col]), gene_ht.gene_mean_score)
        )
        unit = gene_ht.variants.map(lambda _: hl.float64(1.0))
        gene_ht = gene_ht.annotate(
            annotation_repeated=hl.map(lambda _: gene_ht.annotation, gene_ht.variants),
            score=hl.if_else(is_missense_annotation_expr(gene_ht), raw, unit),
        )
        grouped_ht = group_by_gene(
            gene_ht,
            extra_aggs={
                'annotation_repeated': hl.flatten(hl.agg.collect(gene_ht.annotation_repeated)),
                'score': hl.flatten(hl.agg.collect(gene_ht.score)),
            },
        )
        grouped_ht = grouped_ht.filter(hl.len(grouped_ht.variants) >= MIN_VARIANTS)

        var_ht = (grouped_ht
            .select(tag='var', info=hl.delimit(grouped_ht.variants, ' '))
            .key_by())
        anno_ht = (grouped_ht
            .select(tag='anno', info=hl.delimit(grouped_ht.annotation_repeated, ' '))
            .key_by())
        score_ht = (grouped_ht
            .select(tag=f'score,{target_col.upper()}',
                    info=hl.delimit(grouped_ht.score.map(hl.str), ' '))
            .key_by())

        finalize_and_export(
            var_ht,
            anno_ht,
            weight_ht=score_ht,
            output_path=output_dir,
        )

    elif mode == 'weighted' and top_pct is not None:
        # Threshold variant of 'weighted': target_col only *selects* missense variants,
        # it is not written out, so the group file has var/anno lines and no weight line.
        #
        # Thresholding is per gene. The *_pct columns are already within-gene percentile
        # ranks in [0, 1] (utils/percentiles.py, ranked over every scored missense variant
        # of the gene), so "top `top_pct` of the gene" is a fixed cut on the value:
        # pct > 1 - top_pct. No ranking or aggregation is needed here, and the cut does
        # not depend on how the interval chunking splits genes.
        #
        # Missense variants with no score are dropped rather than gene-mean-imputed: an
        # imputed score carries no evidence of being in the top tail. Every
        # non-missense annotation (pLoF, synonymous, ...) is kept unconditionally.
        weight_array_expr = resolve_weight_array_expr(gene_ht, target_col)
        min_pct = round(1.0 - top_pct, 12)

        def keep_mask(ht):
            passes = weight_array_expr(ht).map(lambda w: hl.or_else(hl.float64(w[target_col]) > min_pct, False))
            keep_all = ht.variants.map(lambda _: True)
            return hl.if_else(
                is_missense_annotation_expr(ht),
                hl.or_else(passes, ht.variants.map(lambda _: False)),
                keep_all,
            )

        gene_ht = gene_ht.annotate(
            variants=hl.zip(gene_ht.variants, keep_mask(gene_ht))
                       .filter(lambda vk: vk[1])
                       .map(lambda vk: vk[0])
        )
        gene_ht = gene_ht.filter(hl.len(gene_ht.variants) > 0)

        grouped_ht = group_all_annotations(gene_ht, weight_expr=None)

        var_ht = (grouped_ht
            .select(tag='var', info=hl.delimit(grouped_ht.variants, ' '))
            .key_by())

        anno_ht = (grouped_ht
            .select(tag='anno', info=hl.delimit(grouped_ht.annotation_repeated, ' '))
            .key_by())

        finalize_and_export(
            var_ht,
            anno_ht,
            weight_ht=None,
            output_path = output_dir
        )

    elif mode == 'weighted':
        # No flexRV calibration: use the input weight directly for missense
        # variants (mean-imputed at the gene level where missing and gene percentile transformed),
        # and a fixed weight of 1 for every other annotation.
        weight_array_expr = resolve_weight_array_expr(gene_ht, target_col)
        gene_mean_ht = compute_gene_missense_mean(gene_ht, weight_array_expr, target_col)

        gene_ht = gene_ht.annotate(
            gene_mean_score=hl.or_else(gene_mean_ht[gene_label(gene_ht)].gene_mean, hl.float64(0))
        )

        def per_variant_weight(ht):
            raw_weight = weight_array_expr(ht).map(
                lambda w: hl.or_else(hl.float64(w[target_col]), ht.gene_mean_score)
            )
            unit_weight = ht.variants.map(lambda _: hl.float64(1.0))
            weight = hl.if_else(is_missense_annotation_expr(ht), raw_weight, unit_weight)
            return weight.map(_hl_round)

        grouped_ht = group_all_annotations(gene_ht, weight_expr=per_variant_weight)

        var_ht = (grouped_ht
            .select(tag='var', info=hl.delimit(grouped_ht.variants, ' '))
            .key_by())

        anno_ht = (grouped_ht
            .select(tag='anno', info=hl.delimit(grouped_ht.annotation_repeated, ' '))
            .key_by())

        weight_ht = (grouped_ht
            .select(tag='weight', info=hl.delimit(grouped_ht.weights.map(hl.str), ' '))
            .key_by())

        finalize_and_export(
            var_ht,
            anno_ht,
            weight_ht=weight_ht,
            output_path = output_dir
        )

    elif mode == 'unguided':
        # No weights at all: group files carry only var and anno lines.
        grouped_ht = group_all_annotations(gene_ht, weight_expr=None)

        var_ht = (grouped_ht
            .select(tag='var', info=hl.delimit(grouped_ht.variants, ' '))
            .key_by())

        anno_ht = (grouped_ht
            .select(tag='anno', info=hl.delimit(grouped_ht.annotation_repeated, ' '))
            .key_by())

        finalize_and_export(
            var_ht,
            anno_ht,
            weight_ht=None,
            output_path = output_dir
        )

    else:
        raise ValueError(
            f"Unknown mode '{mode}'. Expected one of {SAIGE_GENE_MODES}."
        )


# ---------------------------------------------------------------------------
# pickles
# ---------------------------------------------------------------------------
def read_pickle_dict(dict_path: str):
    dict = pd.read_pickle(dict_path)
    return dict

def main(args):
    hl.init(
        tmp_dir=TMP_BUCKET,
        driver_memory="highmem",
        driver_cores=8,
        worker_memory="highmem",
        worker_cores=1,
        default_reference="GRCh38",
        app_name=f'aou_SAIGE_{args.ancestries.replace(",","_")}' if not args.export_phenos else "aou_export_phenos"
    )

    num_pcs = 20
    start_time = time.time()
    n_threads = 8
    ancestries = args.ancestries.split(",")
    PC_fields = [f"PC{x}" for x in range(1, num_pcs + 1)]
    basic_covars = [
        "sex",
        "age",
        "age2",
        "age_sex",
        "age2_sex",
    ]  
    basic_covariates = basic_covars + PC_fields
    basic_covariates = ",".join(basic_covariates)
    

    if args.export_phenos or (not args.skip_saige) or (not args.skip_any_null_models) or (not args.skip_load_hail_results) or (not args.skip_bgen):
        all_phenos_by_group = read_pickle_dict(f'{EXTERNAL_DATA_PATH}/phenotype/summary/pheno_dict_raw.dict')
        print(f'----------Number of phenotypes per category (RAW): --------------')
        print([(category, len(all_phenos_by_group[category])) for category in all_phenos_by_group.keys()])

        quantitative_traits = []
        binary_traits = []
        gate_traits = []
        if 'random_pheno' in all_phenos_by_group.keys():
            quantitative_traits = [pheno for pheno in all_phenos_by_group['random_pheno'] if 'continuous' in pheno]
            binary_traits = [pheno for pheno in all_phenos_by_group['random_pheno'] if 'continuous' not in pheno]
        for category in QUANTITATIVE_CATEGORIES:
            quantitative_traits = quantitative_traits + list(all_phenos_by_group[category])
        for category in BINARY_CATEGORIES:
            binary_traits = binary_traits + list(all_phenos_by_group[category])
        for category in GATE_CATEGORIES:
            gate_traits = gate_traits + list(all_phenos_by_group[category])
        print(f'Number of quantitative traits: {len(quantitative_traits)}\nNumber of binary traits: {len(binary_traits)}\nNumber of gate traits: {len(gate_traits)}')

        phenos_to_run_by_ancestry = {}
        phenos_to_run_by_ancestry_by_group = {}
        if args.pilot or (args.phenos is not None):
            phenos_to_run = list(PILOT_PHENOTYPES) if args.pilot else args.phenos.split(",")
            print(phenos_to_run)
            category_lst = []
            for phenoname in phenos_to_run:
                for category in PHENO_CATEGORIES:
                    if phenoname in all_phenos_by_group[category]:
                        category_lst.append(category)
            print(category_lst)
            category_dict = dict(zip(phenos_to_run, category_lst))
            print(category_dict)

            for ancestry in ancestries:
                phenos_to_run_by_ancestry_by_group[ancestry] = {}
                for category in set(category_lst):
                    if category in GATE_CATEGORIES:
                        phenos_to_run_by_ancestry_by_group[ancestry][category] = [k for k, v in category_dict.items() if v == category and ancestry in k]
                    else:
                        phenos_to_run_by_ancestry_by_group[ancestry][category] = [k for k, v in category_dict.items() if v == category]
                phenos_to_run_by_ancestry[ancestry] = phenos_to_run
            if len(phenos_to_run) < 20:
                print(phenos_to_run_by_ancestry)
        else: 
            phenos_to_run_by_ancestry = read_pickle_dict(f'{EXTERNAL_DATA_PATH}/phenotype/summary/pheno_by_ancestry_dict_{args.sex}.dict')
            phenos_to_run_by_ancestry_by_group = read_pickle_dict(f'{EXTERNAL_DATA_PATH}/phenotype/summary/pheno_by_ancestry_by_group_dict_{args.sex}.dict')
            if 'all' not in ancestries:
                print(f'----------Number of phenotypes per category per ancestry for {args.sex} (filtered to n_cases >= 200): --------------')
                print([f"{ancestry.upper()}-{category}: {len(phenos_to_run_by_ancestry_by_group[ancestry][category])}" for ancestry in ancestries for category in list(all_phenos_by_group.keys())])
                print([f"{ancestry.upper()}: {len(phenos_to_run_by_ancestry[ancestry])}" for ancestry in ancestries])
    else:
        phenos_to_run_by_ancestry = {}
        for ancestry in ancestries:
            phenos_to_run_by_ancestry[ancestry] = None
        phenos_to_run_by_ancestry_by_group = None

    if not args.dataproc:
        backend = hb.ServiceBackend(
            billing_project=BILLING_PROJECT, remote_tmpdir=TMP_BUCKET
        )

    if args.run_pipeline:
        analysis_type = "variant" if args.single_variant_only else "gene"
        software_type = "gate_" if args.gate_only else ""
        variant_type = 'genome' if analysis_type == 'variant' else 'exome'
        sex_to_run = args.sex
        sex_tag = '' if sex_to_run == 'both' else f"_{sex_to_run}"
        print(f'Analysis type: {analysis_type}')
        print(f'Variant_type: {variant_type}')

        flexrv_native = args.saige_gene_mode == 'flexRV_native' and analysis_type == 'gene'
        if args.weighted_slim and args.saige_gene_mode != 'weighted':
            raise ValueError("--weighted-slim needs --saige-gene-mode weighted")
        weighted_slim = args.weighted_slim and analysis_type == 'gene'
        # step 2 on saige-slim (PGEN, Run_group-merged .gene.txt, single-variant tests in the same job)
        slim_step2 = flexrv_native or weighted_slim
        if args.gzip_results and not slim_step2:
            raise ValueError("--gzip-results is for step 2 on saige-slim only "
                             "(--saige-gene-mode flexRV_native, or weighted with --weighted-slim)")
        saige_docker_image = SAIGE_SLIM_DOCKER_IMAGE if slim_step2 else SAIGE_DOCKER_IMAGE
        print(f"Docker image: {saige_docker_image}...")
        if analysis_type == 'gene':
            print(f"Set-based test: --r.corr={args.r_corr} "
                  f"(p-value columns discovered from output header at load time)")

        if args.groups is None:
            args.groups = "pLoF:missenseLC" if flexrv_native else "pLoF,missenseLC,synonymous,pLoF:missenseLC"
        if args.max_maf_group is None:
            args.max_maf_group = "0.001" if slim_step2 else "0.01,0.001,0.0001"
        if args.saige_gene_mode == 'weighted' and args.saige_gene_weight is None:
            raise ValueError("--saige-gene-mode weighted needs --saige-gene-weight")
        native_calls = None
        if flexrv_native:
            if args.saige_gene_weight is None:
                raise ValueError("--saige-gene-mode flexRV_native needs --saige-gene-weight (the score)")
            if args.sex != 'both' or args.gate_only:
                raise ValueError("flexRV_native supports neither sex-specific nor time-to-event runs "
                                 "(saige-slim: binary and quantitative traits only)")
            # FlexRV's MAF weights are scaled to one cut-off (--flexRV_maxMAF)
            if args.max_maf_group.strip() != "0.001":
                raise ValueError(f"flexRV_native runs at max MAF 0.001 only; got --max-maf-group {args.max_maf_group!r}")
            if not args.pgen:
                print("flexRV_native: saige-slim reads PGEN only, switching --pgen on")
                args.pgen = True
            native_calls = flexrv_native_calls(args.groups)
            print("flexRV_native groups: "
                  + ", ".join(f"{e} ({'FlexRV' if fx else 'Beta(1,25)'})" for e, fx in native_calls))
        if weighted_slim:
            if args.sex != 'both' or args.gate_only:
                raise ValueError("--weighted-slim supports neither sex-specific nor time-to-event runs "
                                 "(saige-slim: binary and quantitative traits only)")
            if args.saige_gene_top_pct is not None:
                raise ValueError("--weighted-slim needs weight lines; --saige-gene-top-pct group files have none")
            if not args.pgen:
                print("--weighted-slim: saige-slim reads PGEN only, switching --pgen on")
                args.pgen = True
            native_calls = weighted_slim_calls(args.groups)
            print(f"weighted on saige-slim, groups {[e for e, _ in native_calls]}: weight sets "
                  f"{WEIGHTED_SLIM_CUSTOM_SET} + Beta {WEIGHTED_SLIM_BETA_SETS!r}; "
                  f"reported p = CCT of {WEIGHTED_SLIM_CCT_SETS}")

        if args.saige_gene_top_pct is not None:
            if args.saige_gene_mode != 'weighted':
                raise ValueError(
                    f"--saige-gene-top-pct is only supported with --saige-gene-mode weighted, "
                    f"got '{args.saige_gene_mode}'"
                )
            if args.saige_gene_weight is None:
                raise ValueError("--saige-gene-top-pct needs --saige-gene-weight to threshold on")
            if not 0 < args.saige_gene_top_pct <= 1:
                raise ValueError(f"--saige-gene-top-pct must be in (0, 1], got {args.saige_gene_top_pct}")
            print(f"Thresholding: keeping missense variants in the top {args.saige_gene_top_pct:g} "
                  f"of their gene by {args.saige_gene_weight}; group files carry no weight lines")

        group_file_subdir = result_subdir = resolve_mode_subdir(
            args.saige_gene_mode, args.saige_gene_weight, args.saige_gene_top_pct)
        if weighted_slim:
            # same group files as weighted mode; results apart from the legacy weighted step 2
            result_subdir = resolve_mode_subdir(WEIGHTED_SLIM_DIR, args.saige_gene_weight)
        if args.results_tag:
            # results and hail tables apart from the untagged run; same group files, null models and pgen
            result_subdir = f"{result_subdir}_{args.results_tag}"
            print(f"--results-tag: results and hail tables under {result_subdir}")

        RESULT_ROOT = f'{RESULTS_PATH}/{software_type}{analysis_type}_results{"" if not args.misc_test else "_misc"}'
        EXTERNAL_RESULT_ROOT = f'{EXTERNAL_ANALYSIS_BUCKET}/{software_type}{analysis_type}_results{"" if not args.misc_test else "_misc"}'

        for ancestry in ancestries:
            if not args.skip_bgen or not args.skip_saige:
                size = CHUNK_SIZE[ancestry] if analysis_type == 'variant' else N_GENE_PER_GROUP[ancestry]
                interval_ht_path = f'{EXTERNAL_DATA_PATH}/utils/intervals/aou_{analysis_type}_interval_size_{size}.ht'
                if not hfs.exists(interval_ht_path.replace('ht', 'pickle')):
                    # the pickle lives in the production bucket: it is read when there, never written from here
                    interval_ht = hl.read_table(interval_ht_path)
                    interval_ht = interval_ht.filter(interval_ht.interval.start.contig != "chrM")
                    intervals = interval_ht.aggregate(hl.agg.collect(interval_ht.interval))
                else:
                    intervals = read_pickle_dict(
                        interval_ht_path.replace('ht', 'pickle'))
                print(intervals[0:3])
                print(f'---------Number of intervals [{ancestry.upper()}]: {len(intervals)}---------')   
            if args.category is not None:
                category = args.category
                if args.category == 'small':
                    phenos_to_run = set(phenos_to_run_by_ancestry_by_group[ancestry]["lab_measurement"] + phenos_to_run_by_ancestry_by_group[ancestry]['random_pheno'] + \
                                    phenos_to_run_by_ancestry_by_group[ancestry]['pfhh_survey_table']+ phenos_to_run_by_ancestry_by_group[ancestry]["physical_measurement"])
                elif args.category == 'quantitative':
                    phenos_to_run = set(
                        phenos_to_run_by_ancestry_by_group[ancestry]["lab_measurement"] + phenos_to_run_by_ancestry_by_group[ancestry]["physical_measurement"])
                elif args.category == 'binary':
                    phenos_to_run = set(
                        phenos_to_run_by_ancestry_by_group[ancestry]["r_drug"] + phenos_to_run_by_ancestry_by_group[ancestry]["pfhh_survey_table"])
                elif args.category == 'gate':
                    phenos_to_run = []
                    for sex_group in ['both', 'male', 'female']:
                        for category in GATE_CATEGORIES:
                            phenos_to_run_by_ancestry_by_group = read_pickle_dict(f'{DATA_PATH}/phenotype/summary/pheno_by_ancestry_by_group_dict_{sex_group}.dict')
                            phenos_to_run = phenos_to_run + phenos_to_run_by_ancestry_by_group[ancestry][category]
                else:
                    category = args.category
                    phenos_to_run = phenos_to_run_by_ancestry_by_group[ancestry][category]
                print(list(phenos_to_run)[0:5])
            else:
                category = 'full'
                phenos_to_run_by_ancestry['full'] = None
                phenos_to_run = phenos_to_run_by_ancestry[ancestry.lower()]

            b = hb.Batch(
                name=f"saige_{analysis_type}_aou_{ancestry}{sex_tag}",
                backend=backend,
                default_image=SAIGE_DOCKER_IMAGE,
                default_storage="500Mi",
                default_cpu=n_threads,
                default_regions=BATCH_REGIONS
            )

            # Obtain Sparse GRMs
            relatedness_cutoff = "0.125"
            num_markers = 2000
            n_threads = 8
            if ancestry.lower() != 'all':
                sparse_grm_root = f"{EXTERNAL_DATA_PATH}/utils/grm/aou_{ancestry}"
                sparse_grm_extension = f"_relatednessCutoff_{relatedness_cutoff}_{num_markers}_randomMarkersUsed.sparseGRM.mtx"
            else:
                sparse_grm_root = f"{EXTERNAL_ANALYSIS_BUCKET}/fastGRM/ALL_ACAF"
                sparse_grm_extension = "sGRM.mtx"
            sparse_grm = b.read_input_group(
                **{ext: f"{sparse_grm_root}.{ext}"
                   for ext in (sparse_grm_extension, f"{sparse_grm_extension}.sampleIDs.txt",)}
            )

            overwrite_null_models = args.overwrite_null_models
            if overwrite_null_models and not args.allow_null_model_fit:
                raise ValueError("--overwrite-null-models refits the null models into the production bucket: "
                                 "pass --allow-null-model-fit to do so")
            null_model_dir = f'{EXTERNAL_RESULT_ROOT}/null_glmm/{ancestry.upper()}'
            null_models_already_created = {}
            null_models = {}
            pheno_exports = {}
            if phenos_to_run is not None and not args.skip_any_null_models:
                print(phenos_to_run[0:5])
                print(f"------------{ancestry.upper()} {analysis_type} analysis null models: {len(phenos_to_run)} phenotypes------------")
                print(f'Null model directory: {null_model_dir}')
                if (not overwrite_null_models) and hfs.exists(null_model_dir):
                    null_models_already_created = {
                        x["path"] for x in hl.hadoop_ls(null_model_dir)
                    }
                print(f'Found {int(len(null_models_already_created) / 3)} Null models in directory...')
                for i in tqdm(range(len(phenos_to_run))):
                    phenoname = list(phenos_to_run)[i]
                    null_glmm_root = f"{null_model_dir}/phenotype_{phenoname}{sex_tag}"
                    model_file_path = f"{null_glmm_root}.rda"
                    variance_ratio_file_path =  f"{null_glmm_root}.varianceRatio.txt"
                    current_trait_type = None
                    if (phenoname in gate_traits) or ('_to_' in phenoname):
                        if not args.gate_only:
                            continue
                        if not ancestry in phenoname:
                            continue
                        current_trait_type = 'survival'
                        covariates = PC_fields + ['birth_year']
                        if not phenoname.startswith('Birth'):
                            covariates = covariates + ['age_at_first_event']
                        if phenoname.endswith('_ALL'):
                            covariates = covariates + ['sex']
                        covariates = ",".join(covariates)
                    elif phenoname in quantitative_traits or phenoname.endswith('_median'):
                        current_trait_type = 'quantitative'
                        covariates = basic_covariates
                    elif (phenoname in binary_traits) or (phenoname == 'C01AB'):
                        current_trait_type = 'binary'
                        covariates = basic_covariates
                    else:
                        raise ValueError(f"Unknown trait type for {phenoname}")

                    pheno_file = b.read_input(f'{EXTERNAL_ANALYSIS_BUCKET}/pheno_file/{ancestry.upper()}/phenotype_{phenoname}.tsv')
                    pheno_exports[phenoname] = pheno_file

                    if (
                        not overwrite_null_models
                        and model_file_path in null_models_already_created
                        and variance_ratio_file_path in null_models_already_created
                    ):
                        model_file = b.read_input(model_file_path)
                        variance_ratio_file = b.read_input(variance_ratio_file_path)
                    else:
                        if not args.allow_null_model_fit:
                            raise ValueError(
                                f"[{ancestry.upper()}: {phenoname}{sex_tag}] no null model under {null_model_dir}; "
                                f"fitting one writes into the production bucket: pass --allow-null-model-fit to do so")
                        print(f'Running null model for {ancestry.upper()} {phenoname} : {current_trait_type}')
                        if category in GATE_CATEGORIES:
                            sex_arg = ''
                        else:
                            sex_arg = sex_tag
                        fit_null_task = fit_null_glmm(
                            b,
                            ancestry=ancestry,
                            output_root=null_glmm_root,
                            phenoname=f'{phenoname}{sex_tag}',
                            pheno_file=pheno_exports[phenoname],
                            sex_tag=sex_arg,
                            trait_type=current_trait_type,
                            covariates=covariates,
                            plink_file_root=f'{EXTERNAL_DATA_PATH}/utils/grm/{ancestry.upper()}_grm_plink',
                            docker_image=SAIGE_DOCKER_IMAGE,
                            variant_type=variant_type,
                            sparse_grm=sparse_grm,
                            sparse_grm_extension=sparse_grm_extension,
                            inv_normalize=True,
                            skip_model_fitting=False,
                            n_threads=n_threads,
                            storage="100Gi",
                            memory="60Gi", 
                            non_pre_emptible=True
                        )
                        fit_null_task.attributes.update(
                            {"phenotype": copy.deepcopy(phenoname),
                            "pheno_sex": copy.deepcopy(sex_to_run),
                            "analysis_type": copy.deepcopy(analysis_type),
                            "trait_type": copy.deepcopy(current_trait_type)}
                        )
                        model_file = fit_null_task.null_glmm.rda
                        variance_ratio_file = fit_null_task.null_glmm[f"varianceRatio.txt"]

                    null_models[f'{phenoname}{sex_tag}'] = (model_file, variance_ratio_file)
                else:
                    print('No phenotype loaded...')

            if not args.skip_bgen or not args.skip_saige:
                folder  = 'pgen' if args.pgen else 'bgen'
                print(f"------------{ancestry.upper()} {analysis_type} analysis {folder} files------------")
                geno_dir = f'{EXTERNAL_RESULT_ROOT.replace("gate_", "")}/{folder}/{ancestry.upper()}'
                bgen_dir = f'{EXTERNAL_RESULT_ROOT.replace("gate_", "")}/bgen/{ancestry.upper()}'

                amc_bgen_dir = f"{RESULT_ROOT}/bgen/{args.saige_gene_map_source}/{group_file_subdir}/{ancestry.upper()}"

                pgen_dir = f'{EXTERNAL_RESULT_ROOT.replace("gate_", "")}/pgen/{ancestry.upper()}'
                print(f'{folder} directory: {geno_dir}')
                print(f'amc group files directory: {amc_bgen_dir}')
                overwrite_groupfile = args.overwrite_gene_txt
                groupfile_already_created = {}

                if not overwrite_groupfile and hfs.exists(amc_bgen_dir):
                    groupfile_already_created = {x["path"] for x in hl.hadoop_ls(amc_bgen_dir) if x["path"].endswith(".txt")}
                print(f'Found {len(groupfile_already_created)} groupFiles in directory...')
                # An interval with no gene of this ancestry (e.g. AMR chrY: no gene-map rows) gets a 0-byte
                # group file, which saige-slim cannot read ("has no score line"): such intervals get no step-2
                # job, unless the group file is rebuilt in this batch (run_saige_slim then stops with a clear message).
                empty_group_files = set()
                if analysis_type == 'gene' and not overwrite_groupfile and hfs.exists(amc_bgen_dir):
                    empty_group_files = {x["path"] for x in hl.hadoop_ls(amc_bgen_dir)
                                         if x["path"].endswith(".gene.txt") and x["size_bytes"] == 0}
                if empty_group_files:
                    print(f'Empty groupFiles (no step 2): {sorted(empty_group_files)}')

                genos = {}
                gene_txt_tasks = {}
                if args.test:
                    if ancestry.lower() == 'eur':
                        intervals = [hl.Interval(
                            hl.Locus('chr2', 169791933, reference_genome='GRCh38'),
                            hl.Locus('chr2', 190371665, reference_genome='GRCh38'), 
                            includes_start=True,
                            includes_end=True  
                            )] # TTN
                    print(intervals)

            if not args.skip_bgen:
                for interval in intervals:
                    bgen_root = f"{bgen_dir}/{analysis_type}_{interval.start.contig}_{str(interval.start.position).zfill(9)}_{interval.end.position}"
                    amc_group_file_root = f"{amc_bgen_dir}/{analysis_type}_{interval.start.contig}_{str(interval.start.position).zfill(9)}_{interval.end.position}"

                    pgen_root = f"{pgen_dir}/{analysis_type}_{interval.start.contig}_{str(interval.start.position).zfill(9)}_{interval.end.position}"
                    if ((f"{amc_group_file_root}.gene.txt" not in groupfile_already_created)  or args.overwrite_gene_txt) and analysis_type=='gene':
                        gene_txt_task = b.new_python_job(
                            name=f"{analysis_type}_analysis_export_{str(interval)}_gene_txt_{ancestry}"
                        )
                        gene_txt_task.image(HAIL_DOCKER_IMAGE)
                        gene_txt_task.call(
                            export_gene_group_file,
                            interval=interval,
                            ancestry=ancestry,
                            mode = args.saige_gene_mode,
                            target_col = args.saige_gene_weight,
                            gene_map_source = args.saige_gene_map_source,
                            output_dir=f"{amc_group_file_root}.gene.txt",
                            top_pct=args.saige_gene_top_pct,
                            gene_map_tag=args.gene_map_tag,
                        )
                        gene_txt_task.attributes["ancestry"] = ancestry
                        gene_txt_task.attributes["analysis_type"] = analysis_type
                        gene_txt_tasks[str(interval)] = gene_txt_task

                    if not args.pgen:
                        geno_file = b.read_input_group(
                            **{
                                "bgen": f"{bgen_root}.bgen",
                                "bgen.bgi": f"{bgen_root}.bgen.bgi",
                                "sample": f"{bgen_root}.sample",
                            }
                        )
                    else:
                        geno_file = b.read_input_group(
                            **{
                                "pgen": f"{pgen_root}.pgen",
                                "pvar": f"{pgen_root}.pvar",
                                "psam": f"{pgen_root}.psam",
                            }
                        )

                    if analysis_type == 'gene':
                        group_file = b.read_input(f"{amc_group_file_root}.gene.txt")
                        genos[str(interval)] = (geno_file, group_file)
                    else:
                        genos[str(interval)] = geno_file

            elif not args.skip_saige:
                for interval in intervals:
                    amc_group_file_root = f"{amc_bgen_dir}/{analysis_type}_{interval.start.contig}_{str(interval.start.position).zfill(9)}_{interval.end.position}"
                    if not args.pgen:
                        geno_root = f"{geno_dir}/{analysis_type}_{interval.start.contig}_{str(interval.start.position).zfill(9)}_{interval.end.position}"
                        geno_file = b.read_input_group(
                            **{
                                "bgen": f"{geno_root}.bgen",
                                "bgen.bgi": f"{geno_root}.bgen.bgi",
                                "sample": f"{geno_root}.sample",
                            }
                        )
                    else:
                        geno_root = f"{geno_dir}/{analysis_type}_{interval.start.contig}_{str(interval.start.position).zfill(9)}_{interval.end.position}"
                        geno_file = b.read_input_group(
                            **{
                                "pgen": f"{geno_root}.pgen",
                                "pvar": f"{geno_root}.pvar",
                                "psam": f"{geno_root}.psam",
                            }
                        )
                    if analysis_type == 'gene':
                        group_file = b.read_input(f"{amc_group_file_root}.gene.txt")
                        genos[str(interval)] = (geno_file, group_file)
                    else:
                        genos[str(interval)] = geno_file


            result_dir = f"{RESULT_ROOT}/result/{args.saige_gene_map_source}/{result_subdir}/{ancestry.upper()}"
            print(f'result directory: {result_dir}')
            overwrite_results = args.overwrite_results
            saige_tasks = {}
            saige_ur_tasks = {}
            if not args.skip_saige:
                storage = None
                memory = '6.5G' if args.highmem else 'standard'
                if ancestry == 'all' and args.highmem:
                    storage = '20G'
                if args.highhighmem:
                    memory = '26G'
                    storage = '100G'
                
                groups=None
                if analysis_type == "gene":
                    if args.groups is None:
                        groups = ','.join(["pLoF", "missenseLC", "synonymous"])
                    else:
                        groups = args.groups
                    print(f'Groups to run: {groups}')
                print(f"------------{ancestry.upper()} {analysis_type} analysis step 2: {len(phenos_to_run)} phenotypes------------")
                for i in tqdm(range(len(phenos_to_run))):
                    phenoname = list(phenos_to_run)[i]
                    if (phenoname in gate_traits) or ('_to_' in phenoname):
                        if not args.gate_only:
                            continue
                        current_trait_type = 'survival'
                    elif phenoname in quantitative_traits:
                        current_trait_type = 'quantitative'
                    elif (phenoname in binary_traits) or (phenoname == 'C01AB'):
                        current_trait_type = 'binary'
                    else:
                        raise ValueError(f"Unknown trait type for {phenoname}")

                    saige_tasks[f'{phenoname}{sex_tag}'] = []
                    if analysis_type == 'gene':
                        saige_ur_tasks[f'{phenoname}{sex_tag}'] = []
                    if f'{phenoname}{sex_tag}' not in null_models.keys():
                        continue

                    model_file, variance_ratio_file = null_models[f'{phenoname}{sex_tag}']

                    if not i % 10:
                        n_jobs = dict(Counter(map(lambda x: x.name, b.select_jobs("")))).get("run_saige", 0)
                        logger.info(f"Read {i} phenotypes ({n_jobs} new to run so far)...")

                    pheno_results_dir = f"{result_dir}/phenotype_{phenoname}{sex_tag}"
                    results_already_created = {}
                    exome_results_already_created = {}

                    if (
                        not overwrite_results
                        and hfs.exists(pheno_results_dir)
                    ):
                        results_already_created = {x["path"] for x in hl.hadoop_ls(pheno_results_dir)}
                        if native_calls is not None:
                            check_result_groups(pheno_results_dir, native_calls, results_already_created)
                    if (
                            not args.overwrite_exome_results
                            and hfs.exists(pheno_results_dir) and analysis_type == 'gene'
                    ):
                        exome_results_already_created = {x["path"] for x in hl.hadoop_ls(pheno_results_dir) if
                                                        x["path"].endswith('_exome.single_variant.txt')}
                        print(
                            f'-------------- Found {int(len(exome_results_already_created))} exome results in [{ancestry}: {phenoname}{sex_tag}] directory...')
                    factor = 2 if analysis_type == 'variant' else 5
                    print(f'-------------- Found {int(len(results_already_created) / factor)} {analysis_type} results in [{ancestry}: {phenoname}{sex_tag}] directory...')

                    for interval in intervals:
                        if (sex_tag != '') and (interval.start.contig != 'chrX') and (phenoname not in ['EM_202.2', 'EM_236.1', 'A10BJ', 'A10BJ06']):
                            continue
                        results_path = f"{pheno_results_dir}/result_{phenoname}_{interval.start.contig}_{str(interval.start.position).zfill(9)}"
                        if (analysis_type == 'gene' and str(interval) not in gene_txt_tasks and
                                f"{amc_bgen_dir}/{analysis_type}_{interval.start.contig}_{str(interval.start.position).zfill(9)}_{interval.end.position}.gene.txt"
                                in empty_group_files):
                            continue
                        group_file = None
                        max_maf_for_group_test = None
                        sparse_grm_file = None
                        suffix = ''
                        if analysis_type == "gene":
                            geno_file, group_file = genos[str(interval)]
                            max_maf_for_group_test = args.max_maf_group
                            sparse_grm_file = sparse_grm[sparse_grm_extension]
                        else:
                            geno_file = genos[str(interval)]
                        samples_file = b.read_input(f'{EXTERNAL_DATA_PATH}/utils/grm/{ancestry.upper()}_grm_plink.samples')

                        run_interval = (
                            overwrite_results
                            or not any(f"{results_path}.{'gene' if analysis_type == 'gene' else 'single_variant'}.txt{z}"
                                       in results_already_created for z in ("", RESULT_GZ))
                        )
                        if run_interval and slim_step2:
                            saige_task = run_saige_slim(
                                p=b,
                                phenoname=phenoname,
                                ancestry=ancestry,
                                output_root=results_path,
                                model_file=model_file,
                                variance_ratio_file=variance_ratio_file,
                                sparse_grm_file=sparse_grm_file,
                                geno_file=geno_file,
                                group_file=group_file,
                                calls=native_calls,
                                flexrv_score=args.saige_gene_weight.upper(),
                                trait_type=current_trait_type,
                                chrom=interval.start.contig,
                                max_maf=max_maf_for_group_test,
                                memory='26G' if args.highhighmem else '10G',
                                r_corr=args.r_corr,
                                min_case_count=args.slim_min_case_count,
                                separation_check=args.slim_separation_check,
                                weight_sets=WEIGHTED_SLIM_BETA_SETS if weighted_slim else None,
                                gzip_results=args.gzip_results,
                            )
                            saige_task.attributes.update(
                                {"interval": str(interval), "ancestry": ancestry, 'name': 'saigeTrue',
                                 "phenotype": copy.deepcopy(phenoname), "pheno_sex": copy.deepcopy(sex_to_run)}
                            )
                            saige_tasks[phenoname].append(saige_task)
                            if str(interval) in gene_txt_tasks:
                                saige_task.depends_on(gene_txt_tasks[str(interval)])
                        elif run_interval:
                            saige_task = run_saige(
                                p=b,
                                phenoname=f'{phenoname}{sex_tag}',
                                ancestry=ancestry,
                                output_root=results_path,
                                model_file=model_file,
                                variance_ratio_file=variance_ratio_file,
                                sparse_grm_file=sparse_grm_file,
                                geno_file=geno_file,
                                samples_file=samples_file,
                                docker_image=saige_docker_image,
                                group_file=group_file,
                                groups=groups,
                                trait_type=current_trait_type,
                                chrom=interval.start.contig,
                                min_mac=1,
                                min_maf=0,
                                max_maf_for_group=max_maf_for_group_test,
                                add_suffix=suffix,
                                variant_type=variant_type,
                                memory=memory,
                                storage=storage,
                                pgen=args.pgen,
                                r_corr=args.r_corr,
                            )
                            saige_task.attributes.update(
                                {"interval": str(interval), "ancestry": ancestry, 'name': f'saige{analysis_type == "gene"}'}
                            )
                            saige_task.attributes.update(
                                {"phenotype": copy.deepcopy(phenoname), "pheno_sex": copy.deepcopy(sex_to_run)}
                            )
                            saige_tasks[f'{phenoname}{sex_tag}'].append(saige_task)
                            if str(interval) in gene_txt_tasks:
                                saige_task.depends_on(gene_txt_tasks[str(interval)])

                        # saige-slim step 2 already writes the single-variant results
                        if analysis_type == 'gene' and not slim_step2:
                            if (
                                    args.overwrite_exome_results
                                    or (f"{results_path}_exome.single_variant.txt" not in exome_results_already_created)
                            ):
                                memory = '6.5G' if args.highmem else 'standard'
                                if args.highhighmem:
                                    memory = '13G'
                                saige_ur_task = run_saige(
                                    p=b,
                                    phenoname=f'{phenoname}{sex_tag}',
                                    ancestry=ancestry,
                                    output_root=f'{results_path}_exome',
                                    model_file=model_file,
                                    variance_ratio_file=variance_ratio_file,
                                    sparse_grm_file=None,
                                    geno_file=geno_file,
                                    samples_file=samples_file,
                                    docker_image=saige_docker_image,
                                    group_file=None,
                                    groups=None,
                                    trait_type=current_trait_type,
                                    chrom=interval.start.contig,
                                    min_mac=1,
                                    min_maf=0,
                                    memory=memory,
                                    max_maf_for_group=None,
                                    add_suffix=suffix,
                                    variant_type=variant_type,
                                    pgen=args.pgen,
                                )
                                saige_ur_task.attributes.update(
                                    {"interval": str(interval), "ancestry": ancestry}
                                )
                                saige_ur_task.attributes.update(
                                    {"phenotype": copy.deepcopy(phenoname), "pheno_sex": copy.deepcopy(sex_to_run)}
                                )
                                saige_ur_tasks[f'{phenoname}{sex_tag}'].append(saige_ur_task)
                    # if args.test:
                    #     break

            if not args.skip_load_hail_results:
                results_type = 'ACAF' if analysis_type == 'variant' else 'Exome'
                root = f"{RESULTS_PATH}/ht_results/{args.saige_gene_map_source}/{result_subdir}/{ancestry.upper()}"

                print(f'--------------Loading results from {results_type} analysis [{ancestry.upper()}]: {root}------------')
                for i in tqdm(range(len(phenos_to_run))):
                    phenoname = list(phenos_to_run)[i]
                    if phenoname in gate_traits and not ancestry in phenoname:
                        continue
                    directory = f"{RESULT_ROOT}/result/{args.saige_gene_map_source}/{result_subdir}/{ancestry.upper()}/phenotype_{phenoname}{sex_tag}"
                    output_ht_directory = f'{root}/phenotype_{phenoname}{sex_tag}'
                    null_glmm_log = f'{EXTERNAL_RESULT_ROOT}/null_glmm/{ancestry.upper()}/phenotype_{phenoname}{sex_tag}.log'

                    quantitative_trait = phenoname in quantitative_traits
   
                    if native_calls is not None and args.skip_saige:
                        if not hfs.exists(directory):
                            logger.warning(f"[{ancestry.upper()}: {phenoname}] no SAIGE results under {directory}; nothing loaded")
                            continue
                        check_result_groups(directory, native_calls)

                    if not args.skip_load_gene_results and analysis_type == 'gene':
                        ht_done = hfs.exists(f'{output_ht_directory}/gene_results_exact_expected_p.ht/_SUCCESS')
                        cct_done = args.skip_group_cauchy or group_cauchy_is_current(
                            f'{output_ht_directory}/{GROUP_CAUCHY_FILE}')
                        if ht_done and not cct_done and not args.overwrite_hail_results:
                            # gene_results.ht exists from an earlier run: only add the per-group CCT table
                            print(f'[{ancestry.upper()}: {phenoname}{sex_tag}] Per-group Cauchy table (backfill)')
                            j = b.new_python_job(
                                name=f'group_cauchy_{phenoname}{sex_tag}_{ancestry}',
                                attributes={"analysis_type": analysis_type, "ancestry": ancestry,
                                            "phenotype": copy.deepcopy(phenoname), "pheno_sex": copy.deepcopy(sex_to_run)})
                            j.image(HAIL_DOCKER_IMAGE)
                            j.memory('standard')
                            j.cpu(4)
                            j.call(backfill_group_cauchy,
                                   directory=directory,
                                   output_ht_directory=output_ht_directory,
                                   phenoname=f'{phenoname}{sex_tag}',
                                   trait_type='continuous' if quantitative_trait else 'binary')
                        elif (not ht_done) or args.overwrite_hail_results:
                            print(f'[{ancestry.upper()}: {phenoname}{sex_tag}] Gene table')
                            j = b.new_python_job(
                                name=f'sync_saige_{analysis_type}_gene_HT_{phenoname}{sex_tag}_{ancestry}',
                                attributes={"analysis_type": analysis_type, "ancestry": ancestry,
                                            "phenotype": copy.deepcopy(phenoname), "pheno_sex": copy.deepcopy(sex_to_run)})
                            j.image(HAIL_DOCKER_IMAGE)
                            j.memory('standard')
                            j.cpu(16)
                            j.env('PYSPARK_SUBMIT_ARGS', '--driver-memory 8g --executor-memory 8g pyspark-shell')
                            gene_ht_map_path = f'{ANALYSIS_BUCKET}/data/utils/gene_map/{args.saige_gene_map_source}/aou_{ancestry.upper()}_gene_map_v8.ht'
                            j.call(load_gene_data,
                                   directory=directory,
                                   output_ht_directory=output_ht_directory,
                                   phenoname=phenoname,
                                   ancestry=ancestry,
                                   gene_ht_map_path=gene_ht_map_path,
                                   quantitative_trait=quantitative_trait,
                                   null_glmm_log=null_glmm_log,
                                   overwrite=True,
                                   misc=args.misc_test,
                                   export_cauchy_by_group=not args.skip_group_cauchy,
                                   cauchy_phenoname=f'{phenoname}{sex_tag}',
                                   flexrv_native=slim_step2,
                                   )
                            if phenoname in list(saige_tasks.keys()) and not args.skip_saige:
                                j.depends_on(*saige_tasks[f'{phenoname}{sex_tag}'])
                            j.always_run()

                    if not args.skip_load_variant_results and not slim_step2:
                        extension = 'single_variant.txt'
                        variant_type = 'genome' if analysis_type == 'variant' else 'exome'
                        SUCCESS = hfs.exists(f'{output_ht_directory}/{variant_type}_variant_results.ht/_SUCCESS') and hfs.exists(f'{output_ht_directory}/{variant_type}_variant_results_approx_cdf_expected_p.txt.bgz')
                        if args.overwrite_hail_results or not SUCCESS:
                            print(f'[{ancestry.upper()}: {phenoname}{sex_tag}] {variant_type} variant table')
                            j = b.new_python_job(
                                name=f'sync_saige_{variant_type}_variant_HT_{phenoname}{sex_tag}_{ancestry}',
                                attributes={"analysis_type": analysis_type, "ancestry": ancestry, "phenotype": copy.deepcopy(phenoname), "pheno_sex": copy.deepcopy(sex_to_run)})
                            j.image(HAIL_DOCKER_IMAGE)
                            j.memory('highmem')
                            j.cpu(16)
                            j.env('PYSPARK_SUBMIT_ARGS', '--driver-memory 16g --executor-memory 16g pyspark-shell')
                            j.call(load_variant_data,
                                    directory=directory,
                                    output_ht_directory=output_ht_directory,
                                    phenoname=f'{phenoname}{sex_tag}',
                                    ancestry=ancestry,
                                    quantitative_trait=quantitative_trait,
                                    null_glmm_log=null_glmm_log,
                                    extension=extension,
                                    overwrite=True,
                                    variant_type = variant_type,
                                    misc=args.misc_test
                                    )
                            j.always_run()
                        if variant_type == 'genome':
                            if phenoname in list(saige_tasks.keys()) and not args.skip_saige:
                                j.depends_on(*saige_tasks[f'{phenoname}{sex_tag}'])
                        else:
                            if phenoname in list(saige_ur_tasks.keys()) and not args.skip_saige:
                                j.depends_on(*saige_ur_tasks[f'{phenoname}{sex_tag}'])                      
                    if args.test:
                        break

            def get_tasks_from_pipeline(p):
                return dict(Counter(map(lambda x: x.name, p.select_jobs(""))))

            logger.info(
                f'Setup took: {time.strftime("%H:%M:%S", time.gmtime(time.time() - start_time))}'
            )
            logger.info(f"Submitting: {get_tasks_from_pipeline(b)}")
            logger.info(f"Total size: {sum([len(x._pretty()) for x in b.select_jobs('')])}")
            logger.info(f"Finished: {get_tasks_from_pipeline(b)}")
            b.run(delete_scratch_on_exit=False)

    if args.create_flexrv_meta:
        meta_weighted_slim = args.saige_gene_mode == 'weighted' and args.weighted_slim
        if not (args.saige_gene_mode == 'flexRV_native' or meta_weighted_slim) or args.saige_gene_weight is None:
            raise ValueError("--create-flexrv-meta needs --saige-gene-weight and --saige-gene-mode flexRV_native "
                             "(or weighted with --weighted-slim)")
        if args.pilot:
            meta_phenos = list(PILOT_PHENOTYPES)
        elif args.phenos is not None:
            meta_phenos = args.phenos.split(',')
        else:
            raise ValueError("--create-flexrv-meta needs --phenos (or --pilot)")
        meta_ancestries = [a for a in args.ancestries.split(',') if a.strip() and a.lower() != 'all']
        if not meta_ancestries:
            raise ValueError(f"--create-flexrv-meta: no ancestries in --ancestries {args.ancestries!r}")
        meta_mode = WEIGHTED_SLIM_DIR if meta_weighted_slim else args.saige_gene_mode
        subdir = f"{args.saige_gene_map_source}/{resolve_mode_subdir(meta_mode, args.saige_gene_weight)}"
        if args.results_tag:
            subdir = f"{subdir}_{args.results_tag}"
        meta_cct_sets = WEIGHTED_SLIM_CCT_SETS if meta_weighted_slim else None
        if meta_cct_sets:
            print(f'weighted_slim META: Pvalue_meta_cct = CCT over {list(meta_cct_sets)} (per-set meta p kept)')
        result_root = f'{RESULTS_PATH}/gene_results{"" if not args.misc_test else "_misc"}/result/{subdir}'
        ht_root = f'{RESULTS_PATH}/ht_results/{subdir}'
        print(f'FlexRV meta-analysis over {meta_ancestries}: {ht_root}/META (nEff_Burden >= {args.meta_min_neff:g}, '
              f'pLoF pooled MAC >= {args.meta_plof_min_mac:g})')
        if not args.dataproc:
            b = hb.Batch(
                name=f"aou_flexrv_meta_{args.saige_gene_weight.upper()}",
                backend=hb.ServiceBackend(billing_project=BILLING_PROJECT, remote_tmpdir=TMP_BUCKET),
                default_regions=BATCH_REGIONS,
            )
        for pheno in meta_phenos:
            output_directory = f'{ht_root}/META/phenotype_{pheno}'
            if hfs.exists(f'{output_directory}/{FLEXRV_META_FILE}') and not args.overwrite_meta:
                print(f'[META: {pheno}] exists, skipped (--overwrite-meta to redo)')
                continue
            kwargs = dict(
                directories={a: f'{result_root}/{a.upper()}/phenotype_{pheno}' for a in meta_ancestries},
                group_cauchy_paths={a: f'{ht_root}/{a.upper()}/phenotype_{pheno}/{GROUP_CAUCHY_FILE}'
                                    for a in meta_ancestries},
                output_directory=output_directory,
                phenoname=pheno,
                min_neff=args.meta_min_neff,
                write_per_set=args.meta_per_set,
                plof_min_mac=args.meta_plof_min_mac,
                cct_sets=meta_cct_sets,
            )
            if args.dataproc:
                export_flexrv_meta(**kwargs)
            else:
                j = b.new_python_job(name=f'flexrv_meta_{pheno}', attributes={"phenotype": pheno})
                j.image(HAIL_DOCKER_IMAGE)
                j.memory('highmem')
                j.cpu(4)
                j.call(export_flexrv_meta, **kwargs)
        if not args.dataproc:
            b.run(delete_scratch_on_exit=False)


# ---------------------------------------------------------------------------
# discovery report cache (--run-discovery)
# ---------------------------------------------------------------------------
# repo root, and the two files each job lays out under /work in the same layout
DISCOVERY_REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DISCOVERY_STAGED_FILES = ('axaou/discovery.py', 'utils/null_calibration.py')


def submit_discovery_cache(args):
    """Hail Batch: one `axaou.discovery --cache-only` job per phenotype x ancestry without a cache entry.

    A cell is submitted when <weighted-root>/<ANC>/phenotype_<X> exists and
    <cache-root>/<ANC>/production_001/<X>.json does not, so a rerun submits only what is missing.
    Lists with hailtop.fs only (no Hail Query).
    """
    slim = args.saige_gene_mode == 'weighted' and args.weighted_slim
    if slim and args.discovery_plof_weight is None:
        raise ValueError("--run-discovery with --weighted-slim needs --discovery-plof-weight (the flexRV_native "
                         "score whose pLoF-only results are used, e.g. scallionML_pct): weighted_slim results "
                         "have no pLoF-only group")
    ms = None
    if (args.saige_gene_mode == 'flexRV_native' or slim) and args.saige_gene_weight is not None:
        ms = resolve_mode_subdir(WEIGHTED_SLIM_DIR if slim else args.saige_gene_mode, args.saige_gene_weight)
    if ms is None and (args.discovery_weighted_root is None or args.discovery_cache_root is None):
        raise ValueError("--run-discovery needs --saige-gene-weight and --saige-gene-mode flexRV_native (or "
                         "weighted with --weighted-slim), or both --discovery-weighted-root and "
                         "--discovery-cache-root")
    map_source = args.saige_gene_map_source
    weighted_root = args.discovery_weighted_root or f'{RESULTS_PATH}/ht_results/{map_source}/{ms}'
    # the cache folder name leaves out the map source: safe, the key stored with each entry holds the full roots
    cache_root = args.discovery_cache_root or f'{RESULTS_PATH}/discovery_cache/{ms.replace("/", "_")}'
    production_root = f'{EXTERNAL_ANALYSIS_BUCKET}/ht_results'
    plof_root = (f'{RESULTS_PATH}/ht_results/{map_source}/flexRV_native/{args.discovery_plof_weight.upper()}'
                 if args.discovery_plof_weight else None)
    cct_sets = ','.join(WEIGHTED_SLIM_CCT_SETS) if slim else None
    weighted_root, cache_root = weighted_root.rstrip('/'), cache_root.rstrip('/')

    if args.pilot:
        phenos = list(PILOT_PHENOTYPES)
    elif args.phenos is not None:
        ph = args.phenos
        if os.path.exists(ph):      # a file holding a comma- or newline-separated list
            with open(ph) as f:
                ph = f.read().strip()
        phenos = [p.strip() for p in ph.replace('\n', ',').split(',') if p.strip()]
    else:
        raise ValueError("--run-discovery needs --phenos (or --pilot)")
    if not phenos:
        raise ValueError(f"--run-discovery: no phenotypes in --phenos {args.phenos!r}")
    ancestries = list(dict.fromkeys([a.strip().upper() for a in args.ancestries.split(',') if a.strip()] + ['META']))

    print(f'discovery cache: weighted root {weighted_root}\n'
          f'                 cache root    {cache_root}\n'
          f'                 production    {production_root}\n'
          f'                 pLoF root     {plof_root}\n'
          f'                 cct sets      {cct_sets}\n'
          f'                 {len(phenos)} phenotypes x {ancestries}', flush=True)

    def names(directory: str) -> set:
        try:
            return {os.path.basename(e.path.rstrip('/')) for e in hfs.ls(directory)}
        except FileNotFoundError:
            return set()

    cells, absent, cached = [], 0, 0
    for anc in ancestries:
        have = {n[len('phenotype_'):] for n in names(f'{weighted_root}/{anc}') if n.startswith('phenotype_')}
        # an entry is complete when the .json of the last method is there (it is written last)
        done = {n[:-len('.json')] for n in names(f'{cache_root}/{anc}/production_001') if n.endswith('.json')}
        for p in phenos:
            if p not in have:
                absent += 1
            elif p in done:
                cached += 1
            else:
                cells.append((anc, p))
        print(f'{anc}: {sum(a == anc for a, _ in cells)} to build', flush=True)
    print(f'{len(cells)} jobs; {cached} cells already in the cache; {absent} cells with no FlexRV results (skipped)',
          flush=True)

    def command(anc, p):
        return (
            # the image has NumPy 1.26 and no pyarrow; pyarrow 17 is the last line that runs on NumPy 1
            "set -e; python3 -c 'import pyarrow' 2>/dev/null || python3 -m pip install -q 'pyarrow==17.0.0'; "
            f"cd /work && python3 -m axaou.discovery --weighted-root {weighted_root}/{anc} "
            f"--production-root {production_root}/{anc} --min-neff {args.discovery_min_neff:g} "
            + (f"--plof-root {plof_root}/{anc} " if plof_root else "")
            + (f"--cct-sets {cct_sets} " if cct_sets else "") +
            f"--phenotypes '{p}' --cache {cache_root}/{anc} --cache-only --out /tmp/out")

    cpu, memory = 2, 'standard'     # standard memory: 3.75 GB per core
    if args.discovery_dry_run or not cells:
        for anc, p in cells[:10]:
            print(f'  {anc} {p}')
        if cells:
            print('job command (first cell):\n  ' + command(*cells[0]))
            print(f'image {HAIL_DOCKER_IMAGE}, {cpu} cpu, memory {memory}; billing project {BILLING_PROJECT}')
        return

    stage = f'{TMP_BUCKET}/discovery_cache_scripts'
    for f in DISCOVERY_STAGED_FILES:
        hfs.copy(f'{DISCOVERY_REPO_DIR}/{f}', f'{stage}/{os.path.basename(f)}')
    backend = hb.ServiceBackend(billing_project=BILLING_PROJECT, remote_tmpdir=TMP_BUCKET)
    b = hb.Batch(name=f'discovery_cache_{len(cells)}_cells', backend=backend, default_image=HAIL_DOCKER_IMAGE,
                 default_cpu=cpu, default_memory=memory, default_storage='5Gi', default_regions=BATCH_REGIONS)
    disc, nullcal = (b.read_input(f'{stage}/{os.path.basename(f)}') for f in DISCOVERY_STAGED_FILES)
    for anc, p in cells:
        j = b.new_job(name=f'discovery_cache_{anc}_{p}', attributes={'ancestry': anc, 'pheno': p})
        # the repo layout under /work, with its own __init__.py so nothing in the image can shadow the packages
        j.command(f'mkdir -p /work/axaou /work/utils && cp {disc} /work/axaou/discovery.py '
                  f'&& cp {nullcal} /work/utils/null_calibration.py '
                  f'&& touch /work/axaou/__init__.py /work/utils/__init__.py')
        j.command(command(anc, p))
    b.run(wait=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--single-variant-only", help="Run single variant SAIGE", action="store_true"
    )

    parser.add_argument("--run-pipeline", help="Run SAIGE pipeline", action="store_true")
    parser.add_argument(
        "--skip-any-null-models",
        help="Skip running SAIGE null models",
        action="store_true",
    )
    parser.add_argument(
        "--skip-saige", help="Skip running SAIGE tests", action="store_true"
    )
    parser.add_argument(
        "--skip-bgen", help="Skip generating bgen files", action="store_true"
    )
    parser.add_argument(
        "--export-phenos", help="Export phenotype tsv files", action="store_true"
    )
    parser.add_argument(
        "--skip-load-hail-results", help="Skip loading results into hail", action="store_true"
    )
    parser.add_argument(
        "--overwrite-null-models",
        help="Force creation of null models (needs --allow-null-model-fit)",
        action="store_true",
    )
    parser.add_argument(
        "--allow-null-model-fit",
        help="Fit the null model of a phenotype that has none. The model is written into the production bucket; "
             "without this flag the launcher stops at such a phenotype",
        action="store_true",
    )
    parser.add_argument(
        "--overwrite-gene-txt", help="Force run of gene txt files", action="store_true"
    )
    parser.add_argument(
        "--overwrite-results", help="Force run of SAIGE tests", action="store_true"
    )
    parser.add_argument(
        "--overwrite-exome-results", help="Force run of SAIGE exome variant tests", action="store_true"
    )
    parser.add_argument(
        "--overwrite-hail-results",
        help="Force run of results loading",
        action="store_true",
    )
    parser.add_argument(
        "--skip-load-variant-results", help="Skip loading single-variant level test results", action="store_true"
    )
    parser.add_argument(
        "--skip-load-gene-results", help="Skip loading gene level test results", action="store_true"
    )
    parser.add_argument(
        "--skip-group-cauchy",
        help="Do not write gene_results_cauchy_by_group.tsv.gz (per-group CCTs used by axaou/discovery.py). "
             "By default it is written with the gene HT, and backfilled for phenotypes whose HT already exists",
        action="store_true",
    )
    parser.add_argument(
        "--test",
        help="Test run of pipeline",
        action="store_true",
    )
    parser.add_argument(
        "--phenos",
        help="Comma-separated list of phenotype names"
    )
    parser.add_argument(
        "--groups",
        help="Comma-separated list of functional groups used for gene-based test. "
             "Default: pLoF,missenseLC,synonymous,pLoF:missenseLC; flexRV_native: pLoF:missenseLC "
             "(one saige-slim call per entry: FlexRV for entries with a missense annotation, "
             "Beta(1,25) burden for pLoF)",
        default=None,
    )
    parser.add_argument(
        "--saige-gene-weight",
        help="Name of weight to use for Saige gene",
        default=None,
    )
    parser.add_argument(
        "--saige-gene-mode",
        help="Mode to create gene groups that will be used for saige analysis: unguided (no weights), "
             "weighted (one weight line, --saige-gene-weight) or flexRV_native (saige-slim's built-in "
             "FlexRV on the --saige-gene-weight score)",
        choices=SAIGE_GENE_MODES,
        default='unguided',
    )
    parser.add_argument(
        "--slim-min-case-count",
        help="flexRV_native only: saige-slim --minCaseCount. saige-slim's own default (100) refuses "
             "rarer binary traits; 0 runs them all",
        default=0,
        type=int,
    )
    parser.add_argument(
        "--slim-separation-check",
        help="flexRV_native only: saige-slim --separationCheck (what to do when a binary null model "
             "has many fitted values at 0/1). saige-slim's own default is 'error'",
        choices=["error", "warn", "none"],
        default="warn",
    )
    parser.add_argument(
        "--weighted-slim",
        help="With --saige-gene-mode weighted: run step 2 on saige-slim instead of the legacy SAIGE image. "
             f"One pass per group runs the group-file weight (set {WEIGHTED_SLIM_CUSTOM_SET}) and Beta sets "
             f"{WEIGHTED_SLIM_BETA_SETS!r}; the per-group table reports Pvalue_cct = CCT of "
             f"{', '.join(WEIGHTED_SLIM_CCT_SETS)} plus one Pvalue_<set> column per set. Group files are "
             "read from weighted/<WEIGHT>, results go to weighted_slim_nEff/<WEIGHT> (with nEff_Burden). Default max MAF 0.001",
        action="store_true",
    )
    parser.add_argument(
        "--saige-gene-map-source",
        help="Which processed gene map ht to use for gene-based group files",
        choices=sorted(GENE_MAP_SOURCES),
        default='brava',
    )
    parser.add_argument(
        "--gene-map-tag",
        default=None,
        help=(
            "Read the processed gene map aou_<ANC>_gene_map_processed_v8_<TAG>.ht instead of the "
            "untagged one when writing group files (e.g. 'scallionML': same rows and variants, "
            "plus scallionML_pct in preds_missense). Group-file folders are "
            "still named by --saige-gene-weight."
        ),
    )
    parser.add_argument(
        "--saige-gene-top-pct",
        type=float,
        default=None,
        help=(
            "Only with --saige-gene-mode weighted. Keep only missense variants in the top "
            "fraction of their gene by --saige-gene-weight (a within-gene percentile, so "
            "0.1 keeps pct > 0.9); unscored missense variants are dropped and all other "
            "annotations are kept. The weight is used only for filtering: the group files "
            "have no weight line. Outputs go under threshold/<WEIGHT>/top_pct_<x>/."
        ),
    )

    parser.add_argument(
        "--ancestries", help="comma-separated list", default="afr,amr,eas,eur,mid,sas"
    )
    parser.add_argument(
        "--pilot", help="Run pilot phenotypes only", action="store_true"
    )
    parser.add_argument(
        "--r-corr",
        help="SAIGE --r.corr for the set-based test: 1 = Burden only (emits Pvalue_Burden), "
             "0 = SKAT-O (emits Pvalue, Pvalue_Burden, Pvalue_SKAT). Also selects which "
             "p-value columns the results loader expects. Gene analyses only",
        default=1.0,
        type=float,
    )
    parser.add_argument(
        "--max-maf-group",
        help="Max MAF of variants to include into the group tests. Default: 0.01,0.001,0.0001; "
             "flexRV_native: 0.001 (the only value it accepts)",
        default=None,
    )
    parser.add_argument(
        "--category",
        help="phenotype category to export",
    )
    parser.add_argument(
        "--create-flexrv-meta",
        help="Cross-ancestry meta-analysis of flexRV_native gene results (needs --saige-gene-mode "
             "flexRV_native, --saige-gene-weight, --phenos or --pilot, and each ancestry's loaded results): "
             "signed Stouffer per weight set across --ancestries, then one Cauchy over the weight sets. "
             "Writes ht_results/<map source>/flexRV_native/<SCORE>/META/phenotype_<pheno>/",
        action="store_true",
    )
    parser.add_argument(
        "--meta-min-neff",
        help="--create-flexrv-meta: drop a weight set of an ancestry whose nEff_Burden (Kish's effective "
             "carrier count) is below this; 0 keeps all",
        default=FLEXRV_META_MIN_NEFF,
        type=float,
    )
    parser.add_argument(
        "--meta-plof-min-mac",
        help="--create-flexrv-meta: a pLoF test on fewer minor alleles than this, pooled over the ancestries, "
             "gets a missing Pvalue_meta_cct (the value stays in Pvalue_meta_cct_unfiltered); 0 keeps all",
        default=FLEXRV_META_PLOF_MIN_MAC,
        type=float,
    )
    parser.add_argument(
        "--meta-per-set",
        help="--create-flexrv-meta: also write gene_results_flexrv_meta_per_set.tsv.gz, the Stouffer Z and p "
             "of every weight set (diagnostic; about 40 times the size of the main table)",
        action="store_true",
    )
    parser.add_argument(
        "--gzip-results",
        help="Step 2 on saige-slim: gzip <root>.gene.txt and <root>.result.singleAssoc.txt in the job, before the "
             "copy to the bucket (the .gene.log stays plain). The load steps read both forms; an interval with a "
             "result in either form is not rerun",
        action="store_true",
    )
    parser.add_argument(
        "--results-tag",
        help="--run-pipeline, --create-flexrv-meta: suffix of the results and hail-table folder "
             "(<mode>/<WEIGHT>_<tag>), to keep a trial run apart from the untagged one. Group files, null models "
             "and pgen are the usual ones. Not read by --run-discovery",
    )
    parser.add_argument(
        "--overwrite-meta", help="Overwrite meta HT / the FlexRV meta tables", action="store_true"
    )
    parser.add_argument(
        "--run-discovery",
        help="Hail Batch: build the discovery report cache (axaou/discovery.py --cache-only), one job per "
             "phenotype x ancestry (--ancestries plus META) whose FlexRV results exist and whose cache entry does "
             "not. Roots from --saige-gene-map-source, --saige-gene-mode flexRV_native (or weighted with "
             "--weighted-slim) and --saige-gene-weight: ht_results/<map source>/<mode>/<WEIGHT> and "
             "discovery_cache/<mode>_<WEIGHT>. Phenotypes from --phenos (a list or a file holding one) or --pilot. "
             "Alone, it does not start Hail Query",
        action="store_true",
    )
    parser.add_argument(
        "--discovery-weighted-root",
        help="--run-discovery: FlexRV results root, without /<ANC> (default: derived from the mode flags)",
    )
    parser.add_argument(
        "--discovery-cache-root",
        help="--run-discovery: cache root, without /<ANC> (default: derived from the mode flags)",
    )
    parser.add_argument(
        "--discovery-plof-weight",
        help="--run-discovery: score of the flexRV_native run whose pLoF-only results are used "
             "(--plof-root ht_results/<map source>/flexRV_native/<WEIGHT>); required with --weighted-slim",
    )
    parser.add_argument(
        "--discovery-min-neff",
        help="--run-discovery: discovery.py --min-neff (nEff_Burden floor of a weight set)",
        default=FLEXRV_META_MIN_NEFF,
        type=float,
    )
    parser.add_argument(
        "--discovery-dry-run", help="--run-discovery: list the cells and the job command; submit nothing",
        action="store_true",
    )
    parser.add_argument(
        "--highmem", help="Use high memory", action="store_true"
    )
    parser.add_argument(
        "--pgen", help="Export pgen instead of bgen", action="store_true"
    )
    parser.add_argument(
        "--dataproc", help="Run on dataproc", action="store_true"
    )
    parser.add_argument(
        "--sex", help="Specify sex", default="both", choices=["male", "female", "both"]
    )
    parser.add_argument(
        "--misc-test", help="Run misc test", action="store_true"
    )
    parser.add_argument(
        "--highhighmem", help="Use high memory", action="store_true"
    )
    parser.add_argument(
        "--gate-only", help="Only run TTE phenotypes", action="store_true"
    )
    args = parser.parse_args()
    # a discovery-only call never enters main(): no hl.init, no phenotype pickles
    if args.run_pipeline or args.create_flexrv_meta or args.export_phenos or not args.run_discovery:
        main(args)
    if args.run_discovery:
        submit_discovery_cache(args)
