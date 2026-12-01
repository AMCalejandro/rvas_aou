import argparse
import hashlib
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.ensemble import HistGradientBoostingRegressor
from pandas.api.types import union_categoricals
from sklearn.preprocessing import QuantileTransformer

from utils.io import open_file, path_exists
from utils.resources import (
    MEAN5_SEEDS,
    N_FOLDS,
    SCALLIONML_FEATURES as FEATURES,
    SCORE,
    VSM_PARQUET,
    get_processed_path,
    get_scallion_gene_table_path,
    get_scallionml_prediction_path,
)
from utils.scallionml import KEY, ML_SINGLE, load_model, load_training_table, model_params

SEED_COLS = [f"scallionML_s{s}" for s in MEAN5_SEEDS]
PCT_COLS = ["scallionML", "AM", "mpc"]            # within-gene percentiles of the all-missense table
TEXT_COLS = ["chrom", "ref", "alt", "ensg"]


def write_parquet(df, path):
    with open_file(path, "wb") as f:
        df.to_parquet(f, index=False)
    print(f"{len(df):,} rows -> {path}")


def load_genebass():
    """Every Genebass missense variant with its gene and predictors, one row per (variant, gene)."""
    return pd.read_csv(get_processed_path("genebass_vsm"), sep="\t", usecols=KEY + ["gene", "ensg"] + FEATURES)


def gene_aliases():
    """Earlier symbol -> current symbol, for the Scallion genes whose Genebass rows carry an earlier name
    (VARS -> VARS1, H2AFV -> H2AZ2, HIST1H2BE -> H2BC6). From the Scallion gene table."""
    t = pd.read_csv(get_scallion_gene_table_path("gene_table"), sep="\t")
    out = {}
    for g, a in zip(t.gene_symbol, t.aliases.astype(str)):
        for x in a.split(","):
            if x and x != g:
                out[x] = g
    return out


def gene_fold(genes):
    """Fold of a gene symbol: md5 of the symbol, modulo the number of folds."""
    u = pd.Series(pd.unique(genes))
    f = u.map(lambda g: int(hashlib.md5(str(g).encode()).hexdigest(), 16) % N_FOLDS)
    return pd.Series(genes).map(dict(zip(u, f))).to_numpy()


# ---------------------------------------------------------------------------
# Genebass missense variants
# ---------------------------------------------------------------------------
def predict_genebass(overwrite):
    out_prod = get_scallionml_prediction_path("genebass_production")
    out_cf = get_scallionml_prediction_path("genebass_crossfit")
    if path_exists(out_prod) and path_exists(out_cf) and not overwrite:
        print(f"[i] {out_prod} and {out_cf} exist; use --overwrite to predict again.")
        return
    t0 = time.time()
    gb = load_genebass()
    assert not gb.duplicated(KEY + ["gene"]).any()
    train = load_training_table(columns=["gene_symbol", SCORE] + FEATURES)
    print(f"Genebass {len(gb):,} rows, {gb.gene.nunique():,} genes; training {len(train):,} variants, "
          f"{train.gene_symbol.nunique()} genes", flush=True)

    # production: the model fitted on all genes (in-sample for the training genes)
    model = load_model()
    prod = gb[KEY + ["gene", "ensg"]].copy()
    prod["scallionML"] = model.predict(gb[FEATURES])
    write_parquet(prod, out_prod)

    # cross-fitted: each gene is scored by fits that left out its fold, so no gene is scored by a model
    # trained on its own variants. A Scallion gene whose Genebass rows carry an earlier symbol takes the
    # fold of its current symbol.
    al = gene_aliases()
    gb["scallion_gene"] = gb.gene.map(lambda g: al.get(g, g))
    gb["fold"] = gene_fold(gb.scallion_gene)
    train["fold"] = gene_fold(train.gene_symbol)
    print("training genes per fold:", train.groupby("fold").gene_symbol.nunique().to_dict())
    for c in SEED_COLS:
        gb[c] = np.nan
    for k in range(N_FOLDS):
        tr, te = train[train.fold != k], (gb.fold == k).to_numpy()
        assert not set(gb.scallion_gene[te]) & set(tr.gene_symbol), "training gene scored in its own fold"
        for s, c in zip(MEAN5_SEEDS, SEED_COLS):
            est = HistGradientBoostingRegressor(monotonic_cst=[1] * len(FEATURES), random_state=s, **model_params(ML_SINGLE))
            est.fit(tr[FEATURES], tr[SCORE])
            gb.loc[te, c] = est.predict(gb.loc[te, FEATURES])
        print(f"fold {k}: fitted on {len(tr):,} rows, {tr.gene_symbol.nunique()} genes; scored {te.sum():,} "
              f"({time.time() - t0:.0f}s)", flush=True)
    gb["scallionML"] = gb[SEED_COLS].mean(1)
    # untrained reference: mean quantile rank of the 16 predictors, quantiles over all Genebass variants
    q = QuantileTransformer(n_quantiles=1000, subsample=200_000, random_state=0).fit_transform(gb[FEATURES])
    gb["rank_mean"] = np.nanmean(q, axis=1)
    cols = SEED_COLS + ["scallionML", "rank_mean"]
    assert gb[cols].notna().all().all()
    write_parquet(gb[KEY + ["gene", "scallion_gene", "ensg", "fold"] + cols + ["AM"]], out_cf)
    print(f"done in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------
# every possible missense variant (the predictor table)
# ---------------------------------------------------------------------------
def gene_percentile(df, col, gene_col="ensg"):
    """Percentile of a score within its gene, in [0, 1]. A missing value takes the mean of its gene, or the
    overall mean where the gene has none."""
    gene_mean = df.groupby(gene_col, observed=True)[col].transform("mean")
    v = df[col].fillna(gene_mean).fillna(df[col].mean())
    return v.groupby(df[gene_col], observed=True).rank(method="average", pct=True)


def predict_all_missense(overwrite):
    out = get_scallionml_prediction_path("all_missense")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite to predict again.")
        return
    t0 = time.time()
    model = load_model()
    # Read in batches and keep only what the output needs (the model scores each row on its own); the text
    # columns stay categorical, about 80 million rows.
    parts, n = [], 0
    for batch in ds.dataset(VSM_PARQUET, format="parquet").to_batches(columns=KEY + ["ensg"] + FEATURES):
        d = batch.to_pandas()
        d["scallionML"] = model.predict(d[FEATURES])
        d = d[KEY + ["ensg"] + PCT_COLS]
        for c in TEXT_COLS:
            d[c] = d[c].astype("category")
        parts.append(d)
        n += len(d)
        if len(parts) % 50 == 0:
            print(f"  {n:,} rows scored ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame({c: union_categoricals([p[c] for p in parts]) if c in TEXT_COLS
                       else np.concatenate([p[c].to_numpy() for p in parts])
                       for c in KEY + ["ensg"] + PCT_COLS})
    del parts
    assert not df.duplicated(KEY + ["ensg"]).any()
    print(f"{len(df):,} variant-gene rows, {df.ensg.nunique():,} genes ({time.time() - t0:.0f}s)", flush=True)
    for c in PCT_COLS:
        df[f"{c}_pct"] = gene_percentile(df, c)
    write_parquet(df[KEY + ["ensg", "scallionML"] + [f"{c}_pct" for c in PCT_COLS]], out)
    print(f"done in {time.time() - t0:.0f}s")


def main(args):
    if args.genebass:
        predict_genebass(args.overwrite)
    if args.all_missense:
        predict_all_missense(args.overwrite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="scallionML predictions.")
    parser.add_argument("--genebass", action="store_true",
                        help="Genebass missense variants: production and gene-cross-fitted scores")
    parser.add_argument("--all-missense", action="store_true",
                        help="Every missense variant of the predictor table, with within-gene percentiles")
    parser.add_argument("--overwrite", action="store_true", help="Write the outputs again")
    main(parser.parse_args())
