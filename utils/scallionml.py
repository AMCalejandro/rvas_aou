import hashlib
import json
from functools import lru_cache
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import QuantileTransformer

from utils.io import open_file
from utils.resources import (
    N_FOLDS,
    SCALLIONML_FEATURES as FEATURES,
    SCORE,
    get_processed_path,
    get_scallionml_cv_path,
    get_scallionml_input_path,
    get_scallionml_model_path,
)

KEY = ["chrom", "pos", "ref", "alt"]
N_JOBS = 12                                       # threads of LightGBM and XGBoost
MIN_GENE_N = 30                                   # informative variants for a per-gene correlation

# display names of the predictors (column -> name in figures and text)
PREDICTOR_NAMES = {
    "AM": "AlphaMissense", "mcap": "M-CAP", "esm1b": "ESM-1b", "gmvp": "gMVP", "phylop": "phyloP",
    "sift": "SIFT", "cadd": "CADD", "cpt": "CPT-1", "gpn_msa": "GPN-MSA", "ESM_1v": "ESM-1v",
    "EVE": "EVE", "popEVE": "popEVE", "MisFit_D": "MisFit-D", "MisFit_S": "MisFit-S", "mpc": "MPC",
    "polyphen": "PolyPhen-2",
}


# ---------------------------------------------------------------------------
# gene folds: every evaluation is cross-fitted, each gene scored by fits that did not see it
# ---------------------------------------------------------------------------
def gene_fold(genes):
    """Fold of a gene symbol: md5 of the symbol, modulo the number of folds."""
    u = pd.Series(pd.unique(genes))
    f = u.map(lambda g: int(hashlib.md5(str(g).encode()).hexdigest(), 16) % N_FOLDS)
    return pd.Series(genes).map(dict(zip(u, f))).to_numpy()


def folds_of(fold):
    """(training rows, scored rows) of each fold, from the fold of every row."""
    fold = np.asarray(fold)
    return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(N_FOLDS)]


def gene_folds(df):
    """The folds of the evaluation: by gene_fold, the folds of the Genebass cross-fit (predict.py)."""
    return folds_of(gene_fold(df.gene_symbol))


# ---------------------------------------------------------------------------
# models: every model takes a DataFrame of predictors (NaN allowed) and is non-decreasing in every
# predictor, except free_xgb, kept as an unconstrained comparison
# ---------------------------------------------------------------------------
class SingleFeature:
    """Baseline: one predictor as the score, NaN filled with its training median."""
    def __init__(self, feature):
        self.feature = feature

    def fit(self, X, y, w=None):
        self.fill_ = X[self.feature].median()
        return self

    def predict(self, X):
        return X[self.feature].fillna(self.fill_).to_numpy()


class RankMean:
    """Untrained: mean quantile rank over the available predictors."""
    def fit(self, X, y, w=None):
        self.qt_ = QuantileTransformer(n_quantiles=1000, subsample=200_000, random_state=0).fit(X)
        return self

    def predict(self, X):
        return np.nanmean(self.qt_.transform(X), axis=1)


class PositiveLinear:
    """Non-negative least squares on quantile-ranked predictors; NaN -> 0.5 (median rank)."""
    def fit(self, X, y, w=None):
        self.qt_ = QuantileTransformer(n_quantiles=1000, subsample=200_000, random_state=0).fit(X)
        self.lm_ = LinearRegression(positive=True).fit(self._z(X), y, sample_weight=w)
        return self

    def _z(self, X):
        return np.nan_to_num(self.qt_.transform(X), nan=0.5)

    def predict(self, X):
        return self.lm_.predict(self._z(X))


class Native:
    """Gives the tree libraries the fit(X, y, w) signature."""
    def __init__(self, est):
        self.est = est

    def fit(self, X, y, w=None):
        self.est.fit(X, y, sample_weight=w)
        return self

    def predict(self, X):
        return self.est.predict(X)


def build(name, n_features, seed=0, **p):
    """A model by name: the baselines, or a tree model family with setting p and random_state seed."""
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    mono = [1] * n_features
    if name == "rank_mean":
        return RankMean()
    if name == "pos_linear":
        return PositiveLinear()
    if name.startswith("single:"):
        return SingleFeature(name.split(":", 1)[1])
    if name == "mono_gam":                         # additive: no interactions between predictors
        return Native(HistGradientBoostingRegressor(
            monotonic_cst=mono, interaction_cst="no_interactions", random_state=seed, **p))
    if name == "mono_hgb":
        return Native(HistGradientBoostingRegressor(monotonic_cst=mono, random_state=seed, **p))
    if name == "mono_lgbm":
        return Native(LGBMRegressor(monotone_constraints=mono, monotone_constraints_method="advanced",
                                    n_jobs=N_JOBS, verbose=-1, random_state=seed, **p))
    if name == "mono_xgb":
        return Native(XGBRegressor(monotone_constraints=tuple(mono), tree_method="hist",
                                   n_jobs=N_JOBS, random_state=seed, **p))
    if name == "free_xgb":
        return Native(XGBRegressor(tree_method="hist", n_jobs=N_JOBS, random_state=seed, **p))
    raise ValueError(name)


# the candidates: the tuned model families, in the order of the search; free_xgb is a comparison, never
# selected, because the model must be monotone
TUNABLE = ("mono_gam", "mono_hgb", "mono_lgbm", "mono_xgb", "free_xgb")
SELECTABLE = ("mono_gam", "mono_hgb", "mono_lgbm", "mono_xgb")
LIBRARY = {"mono_gam": "scikit-learn", "mono_hgb": "scikit-learn", "mono_lgbm": "lightgbm", "mono_xgb": "xgboost",
           "free_xgb": "xgboost"}


@lru_cache(maxsize=None)
def search_best_params():
    """Stage 1: the setting of each tuned model family chosen by train.py --search (highest within-gene
    correlation in CV)."""
    with open_file(get_scallionml_cv_path("search_best_params")) as f:
        return json.load(f)


def model_params(name):
    """Setting of a model: its stage 1 winner for a tuned family, none for an untuned model."""
    return dict(search_best_params()[name]) if name in TUNABLE else {}


@lru_cache(maxsize=None)
def selected_model():
    """Stage 2: the winning family and its setting, {"model": name, "params": {...}} (train.py --select).
    This model is scallionML."""
    with open_file(get_scallionml_cv_path("selected_model")) as f:
        sel = json.load(f)
    assert sel["model"] in SELECTABLE, f"{sel['model']} is not a monotone family"
    return sel


def ratio_sq(x, ref):
    """Squared ratio of the mean burden signal of x to that of ref (per-gene signals of the same genes)."""
    return (np.mean(x) / np.mean(ref)) ** 2


def pick_winner(ratios):
    """Stage 2 rule: the monotone family with the highest squared ratio against AlphaMissense; ratios: family ->
    ratio_sq(signal of its exome-wide weight, signal of AlphaMissense's). free_xgb is never picked."""
    cand = [m for m in ratios if m in SELECTABLE]
    assert cand, "no monotone family among the candidates"
    return max(cand, key=lambda m: ratios[m])


def library_version(name):
    """Library of a tree model family and its installed version."""
    return LIBRARY[name], version(LIBRARY[name])


def n_trees(est):
    """Number of trees of a fitted native estimator (scikit-learn, LightGBM or XGBoost)."""
    if hasattr(est, "n_iter_"):
        return int(est.n_iter_)
    if hasattr(est, "booster_"):
        return int(est.booster_.current_iteration())
    return int(est.get_booster().num_boosted_rounds())


def sample_params(name, rng):
    """One random setting of a tuned model."""
    if name in ("mono_gam", "mono_hgb"):
        return dict(learning_rate=float(rng.choice([0.02, 0.05, 0.1])),
                    max_iter=int(rng.choice([200, 400, 800])),
                    max_leaf_nodes=int(rng.choice([7, 15, 31])),
                    min_samples_leaf=int(rng.choice([100, 300, 1000])),
                    l2_regularization=float(rng.choice([0.0, 1.0, 10.0])))
    if name == "mono_lgbm":
        return dict(learning_rate=float(rng.choice([0.02, 0.05, 0.1])),
                    n_estimators=int(rng.choice([200, 400, 800])),
                    num_leaves=int(rng.choice([7, 15, 31, 63])),
                    min_child_samples=int(rng.choice([100, 300, 1000])),
                    subsample=float(rng.choice([0.7, 1.0])), subsample_freq=1,
                    colsample_bytree=float(rng.choice([0.6, 0.8, 1.0])),
                    reg_lambda=float(rng.choice([0.0, 1.0, 10.0])))
    if name in ("mono_xgb", "free_xgb"):
        return dict(learning_rate=float(rng.choice([0.02, 0.05, 0.1])),
                    n_estimators=int(rng.choice([200, 400, 800])),
                    max_depth=int(rng.choice([3, 4, 6, 8])),
                    min_child_weight=float(rng.choice([10, 50, 200])),
                    subsample=float(rng.choice([0.7, 1.0])),
                    colsample_bytree=float(rng.choice([0.6, 0.8, 1.0])),
                    reg_lambda=float(rng.choice([1.0, 10.0])))
    return {}


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
def spearman(a, b):
    return pd.Series(a).corr(pd.Series(b), method="spearman")


def spearman_cols(Y, y):
    """Spearman of each column of Y with y."""
    R = np.apply_along_axis(rankdata, 0, Y)
    r = rankdata(y)
    R, r = R - R.mean(0), r - r.mean()
    return (R * r[:, None]).sum(0) / np.sqrt((R ** 2).sum(0) * (r ** 2).sum())


def metrics(d, pred):
    """Correlations of a prediction with the Scallion score over the informative variants of d.
    rho_hq_within (gene means removed) is the ranking inside genes, what a burden weight uses."""
    d = d.assign(pred=pred)
    hq = d[d.hq]
    wg = [spearman(g.pred.to_numpy(), g[SCORE].to_numpy())
          for _, g in hq.groupby("gene_symbol") if len(g) >= MIN_GENE_N]
    sub = lambda m: spearman(hq.pred[m], hq[SCORE][m])
    gm = hq.groupby("gene_symbol")[["pred", SCORE]].transform("mean")
    gmeans = hq.groupby("gene_symbol")[["pred", SCORE]].mean()
    return {
        "rho_hq": spearman(hq.pred, hq[SCORE]),
        "rho_hq_within": spearman(hq.pred - gm.pred, hq[SCORE] - gm[SCORE]),
        "rho_hq_between": spearman(gmeans.pred, gmeans[SCORE]),
        "rho_all": spearman(d.pred, d[SCORE]),
        "wg_rho_hq": float(np.nanmedian(wg)),
        "rho_hq_multi": sub(hq.multi_trait),
        "rho_hq_single": sub(~hq.multi_trait),
        "rho_hq_ac1": sub(hq.mean_AC <= 1.5),
        "rho_hq_ac2_5": sub((hq.mean_AC > 1.5) & (hq.mean_AC <= 5.5)),
        "rho_hq_ac6p": sub(hq.mean_AC > 5.5),
    }


def auroc(y, s):
    """Rank-based AUROC (ties get mid-ranks); y in {0, 1}."""
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def oof(df, folds, model, params, features=FEATURES):
    """Out-of-fold predictions of one model: each row scored by the fit that left out its fold."""
    pred = np.full(len(df), np.nan)
    y = df[SCORE].to_numpy()
    for tr, te in folds:
        est = build(model, len(features), **params)
        est.fit(df.iloc[tr][features], y[tr])
        pred[te] = est.predict(df.iloc[te][features])
    return pred


# ---------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------
def load_training_table(columns=None):
    """One row per scored variant: Scallion score, likelihoods, predictors, gene fold (train.py --build-table)."""
    return pd.read_parquet(get_scallionml_input_path("training_table"), columns=columns)


def load_oof(df):
    """Out-of-fold scallionML (train.py --fit), in the row order of df."""
    o = pd.read_parquet(get_scallionml_cv_path("oof_predictions"))
    assert o.markerID.is_unique and df.markerID.is_unique, "markerID is not one row per variant"
    o = o.set_index("markerID").loc[df.markerID.to_numpy()]
    assert (o.gene_symbol.to_numpy() == df.gene_symbol.to_numpy()).all()
    return o.reset_index()


def load_model():
    """scallionML: the estimator of the selected family fitted on all genes (train.py --fit), as saved by its
    library's scikit-learn interface; predict() takes a DataFrame of the predictors."""
    with open_file(get_scallionml_model_path("model"), "rb") as f:
        model = joblib.load(f)
    meta = load_model_metadata()
    sel = selected_model()
    assert (meta["model"], meta["params"]) == (sel["model"], sel["params"]), \
        "model.pkl is not the selected model: rerun --fit"
    assert meta["features"] == FEATURES and list(model.feature_names_in_) == FEATURES
    return model


def load_model_metadata():
    with open_file(get_scallionml_model_path("metadata")) as f:
        return json.load(f)


def load_clinvar_eval():
    """ClinVar missense variants with predictors; y = 1 for P/LP, 0 for B/LB, other classes dropped."""
    cv = pd.read_csv(get_processed_path("clinvar_vsm"), sep="\t", low_memory=False)
    cv = cv[cv.category == "Missense"]
    pos, neg = {"Pathogenic", "Likely_pathogenic"}, {"Benign", "Likely_benign"}
    cv = cv[cv.CLNSIG_mapped.isin(pos | neg)].drop_duplicates(KEY)
    cv["y"] = cv.CLNSIG_mapped.isin(pos).astype(int)
    cv["gene"] = cv.GENEINFO.str.split("|").str[0].str.split(":").str[0]
    return cv[KEY + ["gene", "ensg", "y", "CLNREVSTAT_numeric"] + FEATURES].reset_index(drop=True)
