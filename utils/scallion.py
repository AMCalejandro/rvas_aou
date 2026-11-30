import json

import numpy as np
import pandas as pd

from utils.io import open_file
from utils.resources import DELTA, get_scallion_table_path

DELTA = np.array(DELTA)                   # as an array, for posterior @ DELTA


# ---------------------------------------------------------------------------
# QC of the scored variants
# ---------------------------------------------------------------------------
def apply_scallion_qc(
    df: pd.DataFrame,
    fit_alpha: float = 1e-3,
    max_rel_jitter_thresh: float = 1e-2,
) -> pd.DataFrame:
    """
    Annotate a scallion results frame with QC flags. Returns a copy with:
        qc_scored        : variant was actually scored (prob not NaN)
        qc_fit_pass      : fit_pvalue >= threshold
        qc_numeric_pass  : max_rel_jitter <= thresh
        qc_pass          : all of the above

    fit_pvalue is a goodness-of-fit check, not a discovery statistic: it flags variants whose
    effects fit none of the five classes, for which the score has no meaning. max_rel_jitter flags
    variants whose covariance was materially reshaped by regularization.

    fit_alpha             : fit_pvalue cutoff
    max_rel_jitter_thresh : regularization-magnitude cutoff
    """
    df = df.copy()

    scored = df["scallion_prob_lof"].notna()

    fit_pass = (df["fit_pvalue"] >= fit_alpha).fillna(False)
    numeric_pass = (df["max_rel_jitter"] <= max_rel_jitter_thresh).fillna(False)

    df["qc_scored"] = scored
    df["qc_fit_pass"] = fit_pass
    df["qc_numeric_pass"] = numeric_pass
    df["qc_pass"] = scored & fit_pass & numeric_pass
    return df


# ---------------------------------------------------------------------------
# prior over the effect classes (order of DELTA: +1, +0.5, 0, -0.5, -1)
# ---------------------------------------------------------------------------
def posterior(L, w):
    """Posterior over the classes from the log-likelihoods L (variants x classes) and the prior w."""
    lp = L + np.log(w)
    lp -= lp.max(1, keepdims=True)
    p = np.exp(lp)
    return p / p.sum(1, keepdims=True)


# ---------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------
def marker_id(df):
    return df.chrom + ":" + df.pos.astype(str) + "_" + df.ref + "/" + df.alt


def load_eb_prior():
    """The empirical-Bayes prior of the score tables, in DELTA order."""
    with open_file(get_scallion_table_path("priors")) as f:
        return np.array(json.load(f)["priors"]["eb"])


def load_scores():
    """One row per scored missense variant matched to the predictor table: scores + predictors."""
    df = pd.read_csv(get_scallion_table_path("scores_vsm"), sep="\t", low_memory=False)
    df["markerID"] = marker_id(df)
    return df


def load_annotated(columns=None):
    """The table every figure reads (scallion/build_tables.py --annotate)."""
    return pd.read_parquet(get_scallion_table_path("annotated"), columns=columns)


def load_gene_summary():
    return pd.read_csv(get_scallion_table_path("gene_summary"), sep="\t")
