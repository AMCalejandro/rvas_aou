import argparse
import json
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from pandas.api.types import union_categoricals
from sklearn.preprocessing import QuantileTransformer

from utils.io import open_file, path_exists
from utils.resources import (
    N_FOLDS,
    ROOT,
    SCALLIONML_FEATURES as FEATURES,
    SCORE,
    VSM_PARQUET,
    get_processed_path,
    get_scallion_gene_table_path,
    get_scallionml_candidate_root,
    get_scallionml_prediction_path,
)
from utils.scallionml import (
    KEY,
    TUNABLE,
    build,
    gene_fold,
    library_version,
    load_model,
    load_training_table,
    metrics,
    model_params,
    selected_model,
)

PCT_COLS = ["scallionML", "AM", "mpc"]            # within-gene percentiles of the all-missense table
TEXT_COLS = ["chrom", "ref", "alt", "ensg"]


def write_parquet(df, path):
    with open_file(path, "wb") as f:
        df.to_parquet(f, index=False)
    print(f"{len(df):,} rows -> {path}")


def out_path(name, root):
    """A prediction file under ROOT, or at the same place under the root of a candidate."""
    p = get_scallionml_prediction_path(name)
    return p if root == ROOT else root + p[len(ROOT):]


def score_model(name, params, seed):
    """What made the Genebass scores of a root: model, setting, seed, library."""
    lib, ver = library_version(name)
    return {"model": name, "params": params, "seed": seed, "library": lib, "library_version": ver}


def read_score_model(root=ROOT):
    """The score_model() written next to the Genebass scores of a root, or None."""
    path = out_path("genebass_model", root)
    if not path_exists(path):
        return None
    with open_file(path) as f:
        return json.load(f)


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


# ---------------------------------------------------------------------------
# Genebass missense variants
# ---------------------------------------------------------------------------
def crossfit(gb, train, model, params, seed=0):
    """Cross-fitted scores: each Genebass row (gb, with its current symbol in scallion_gene) is scored by the fit
    of the model that left out the fold of its gene, so no gene is scored by a fit trained on its own variants.
    Returns gb with the columns fold and scallionML, and the out-of-fold score of the training variants."""
    gb["fold"] = gene_fold(gb.scallion_gene)
    train_fold = gene_fold(train.gene_symbol)
    gb["scallionML"] = np.nan
    oof = np.full(len(train), np.nan)
    t0 = time.time()
    for k in range(N_FOLDS):
        tr, te = train[train_fold != k], (gb.fold == k).to_numpy()
        assert not set(gb.scallion_gene[te]) & set(tr.gene_symbol), "training gene scored in its own fold"
        est = build(model, len(FEATURES), seed=seed, **params).fit(tr[FEATURES], tr[SCORE])
        gb.loc[te, "scallionML"] = est.predict(gb.loc[te, FEATURES])
        m = train_fold == k
        oof[m] = est.predict(train.loc[m, FEATURES])
        print(f"fold {k}: fitted on {len(tr):,} rows, {tr.gene_symbol.nunique()} genes; scored {te.sum():,} "
              f"({time.time() - t0:.0f}s)", flush=True)
    return gb, oof


def predict_genebass(overwrite, model=None, seed=0):
    """The selected model (outputs under ROOT), or with model a candidate of stage 2 at its stage 1 setting
    (outputs under its candidate root; inputs always from ROOT)."""
    if model is None:
        sel = selected_model()
        name, params, root = sel["model"], sel["params"], ROOT
        assert seed == 0, "the selected model is fitted with seed 0"
    else:
        name, params, root = model, model_params(model), get_scallionml_candidate_root(model, seed)
    out_prod, out_cf = out_path("genebass_production", root), out_path("genebass_crossfit", root)
    info = score_model(name, params, seed)
    if path_exists(out_prod) and path_exists(out_cf) and not overwrite:
        got = read_score_model(root)
        keys = ("model", "params", "seed")
        if got is None or {k: got.get(k) for k in keys} != {k: info[k] for k in keys}:
            raise SystemExit(f"{out_cf} exists but was not made by {name} {params} seed {seed} "
                             f"({out_path('genebass_model', root)}: {got}); rerun with --overwrite.")
        print(f"[i] {out_prod} and {out_cf} exist (made by {name}); use --overwrite to predict again.")
        return
    print(f"model {name} {params}, random_state {seed}\ninputs {ROOT}\noutputs {root}", flush=True)
    t0 = time.time()
    gb = load_genebass()
    assert not gb.duplicated(KEY + ["gene"]).any()
    train = load_training_table()
    print(f"Genebass {len(gb):,} rows, {gb.gene.nunique():,} genes; training {len(train):,} variants, "
          f"{train.gene_symbol.nunique()} genes", flush=True)

    # production: the model fitted on all genes (in-sample for the training genes)
    est = load_model() if model is None else build(name, len(FEATURES), seed=seed, **params).fit(
        train[FEATURES], train[SCORE])
    prod = gb[KEY + ["gene", "ensg"]].copy()
    prod["scallionML"] = est.predict(gb[FEATURES])
    write_parquet(prod, out_prod)

    # cross-fitted. A Scallion gene whose Genebass rows carry an earlier symbol takes the fold of its current symbol.
    al = gene_aliases()
    gb["scallion_gene"] = gb.gene.map(lambda g: al.get(g, g))
    print("training genes per fold:", train.groupby(gene_fold(train.gene_symbol)).gene_symbol.nunique().to_dict())
    gb, oof = crossfit(gb, train, name, params, seed)
    # untrained reference: mean quantile rank of the 16 predictors, quantiles over all Genebass variants
    q = QuantileTransformer(n_quantiles=1000, subsample=200_000, random_state=0).fit_transform(gb[FEATURES])
    gb["rank_mean"] = np.nanmean(q, axis=1)
    cols = ["scallionML", "rank_mean"]
    assert gb[cols].notna().all().all()
    write_parquet(gb[KEY + ["gene", "scallion_gene", "ensg", "fold"] + cols + ["AM"]], out_cf)
    with open_file(out_path("genebass_model", root), "w") as f:     # last: marks the two files as complete
        json.dump(info, f, indent=2)
    print(f"-> {out_path('genebass_model', root)}")

    # the same fits on the training variants: the row of this model in cv/search_trials.tsv (seed 0)
    r = metrics(train, oof)
    print(f"training variants, out of fold: within {r['rho_hq_within']:.4f}  pooled {r['rho_hq']:.4f}  "
          f"between {r['rho_hq_between']:.4f}  median per gene {r['wg_rho_hq']:.4f}")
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
    assert args.model is not None or args.seed == 0, "--seed needs --model"
    if args.genebass:
        predict_genebass(args.overwrite, args.model, args.seed)
    if args.all_missense:
        assert args.model is None, "--all-missense scores with the selected model only"
        predict_all_missense(args.overwrite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="scallionML predictions.")
    parser.add_argument("--genebass", action="store_true",
                        help="Genebass missense variants: production and gene-cross-fitted scores")
    parser.add_argument("--all-missense", action="store_true",
                        help="Every missense variant of the predictor table, with within-gene percentiles")
    parser.add_argument("--model", choices=TUNABLE,
                        help="--genebass for a candidate of stage 2 at its stage 1 setting, written under "
                             "{ROOT}/scallionML/candidates/<model>/ (default: the selected model, under ROOT)")
    parser.add_argument("--seed", type=int, default=0,
                        help="random_state of the fits of a candidate (default 0; another seed writes to "
                             "candidates/<model>_seed<seed>/)")
    parser.add_argument("--overwrite", action="store_true", help="Write the outputs again")
    main(parser.parse_args())
