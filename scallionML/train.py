import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

from utils.io import open_file, path_exists
from utils.resources import (
    LOGPDF_COLS,
    SCALLIONML_FEATURES as FEATURES,
    SCORE,
    SELECTION_METRIC,
    get_scallion_table_path,
    get_scallionml_cv_path,
    get_scallionml_input_path,
    get_scallionml_model_path,
    get_weighted_burden_model_selection_path,
)
from utils.scallion import load_scores
from utils.scallionml import (
    TUNABLE,
    build,
    gene_fold,
    gene_folds,
    library_version,
    load_training_table,
    metrics,
    model_params,
    n_trees,
    oof,
    pick_winner,
    sample_params,
    selected_model,
)

N_TRIALS = 12                                     # random settings per tuned model family in the search
SEED = 0                                          # random_state of the fits of scallionML


# ---------------------------------------------------------------------------
# 1. training table
# ---------------------------------------------------------------------------
def build_training_table(overwrite):
    out = get_scallionml_input_path("training_table")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite to build it again.")
        return
    df = load_scores()
    assert not df.duplicated("markerID").any()
    # per-class log-likelihoods (prior-free), used by the constraint tables
    lp = pd.read_csv(get_scallion_table_path("concatenated_qc"), sep="\t", usecols=["markerID"] + LOGPDF_COLS)
    df = df.merge(lp, on="markerID", how="left", validate="one_to_one")
    assert df[LOGPDF_COLS].notna().all().all(), "variants without log-likelihoods"
    # traits_used is per variant, capped by the number of traits of the gene
    df["gene_traits"] = df.groupby("gene_symbol").traits_used.transform("max")
    df["multi_trait"] = df.gene_traits >= 2
    # fold of the gene in every cross-fitted evaluation and in the Genebass cross-fit
    df["fold"] = gene_fold(df.gene_symbol)
    genes = df.groupby("gene_symbol").agg(fold=("fold", "first"), multi_trait=("multi_trait", "first"))
    print(f"{len(df):,} variants, {len(genes)} genes, {int(df.hq.sum()):,} informative")
    print(pd.DataFrame({"genes": genes.groupby("fold").size(), "multi_trait_genes": genes.groupby("fold").multi_trait.sum(),
                        "variants": df.groupby("fold").size(), "informative": df.groupby("fold").hq.sum()}).to_string())
    with open_file(out, "wb") as f:
        df.to_parquet(f, index=False)
    print(f"-> {out}")


# ---------------------------------------------------------------------------
# 2. stage 1: model search, gene-grouped CV over all genes; best setting of each tuned model family
# ---------------------------------------------------------------------------
def run_search(overwrite):
    out = get_scallionml_cv_path("search_trials")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite to run the search again.")
        return
    df = load_training_table()
    folds = gene_folds(df)
    rng = np.random.default_rng(0)
    trials, best = [], {}
    models = [f"single:{f}" for f in FEATURES] + ["rank_mean", "pos_linear"] + list(TUNABLE)
    for model in models:
        configs = [sample_params(model, rng) for _ in range(N_TRIALS)] if model in TUNABLE else [{}]
        for i, p in enumerate(configs):
            t0 = time.time()
            m = metrics(df, oof(df, folds, model, p))
            trials.append({"model": model, "trial": i, **m, "secs": time.time() - t0, "params": json.dumps(p)})
            print(f"{model:18s} trial {i:2d}  rho_hq {m['rho_hq']:.4f}  within {m['rho_hq_within']:.4f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if model not in best or m[SELECTION_METRIC] > best[model][SELECTION_METRIC]:
                best[model] = {**m, "params": p}
    with open_file(out, "w") as f:
        pd.DataFrame(trials).to_csv(f, sep="\t", index=False)
    with open_file(get_scallionml_cv_path("search_best_params"), "w") as f:
        json.dump({k: v["params"] for k, v in best.items() if k in TUNABLE}, f, indent=2)
    tab = pd.DataFrame({k: {kk: vv for kk, vv in v.items() if kk != "params"} for k, v in best.items()}).T
    tab = tab.sort_values(SELECTION_METRIC, ascending=False).rename_axis("model")
    with open_file(get_scallionml_cv_path("search_summary"), "w") as f:
        tab.to_csv(f, sep="\t")
    print(tab.round(4).to_string())
    for model in TUNABLE:
        print(f"best {model} setting (highest {SELECTION_METRIC}): {best[model]['params']}")


# ---------------------------------------------------------------------------
# 3. stage 2: the winner of the UK Biobank burden comparison is scallionML
# ---------------------------------------------------------------------------
def select_model(overwrite):
    """The monotone family with the highest squared ratio of the burden signal of the exome-wide weight against
    AlphaMissense (pick_winner over weighted_burden/build_tables.py --model-selection), at its stage 1 setting."""
    out = get_scallionml_cv_path("selected_model")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite to select again.")
        return
    with open_file(get_weighted_burden_model_selection_path("selection")) as f:
        tab = pd.read_csv(f, sep="\t")
    print(tab.drop(columns=["params"]).to_string(index=False))
    assert set(tab.model) == set(TUNABLE), f"stage 2 table has {sorted(tab.model)}, expected {TUNABLE}"
    win = pick_winner(dict(zip(tab.model, tab.ratio_vs_AM)))
    assert tab.loc[tab.winner, "model"].tolist() == [win], "winner column of the stage 2 table disagrees with the rule"
    params = json.loads(tab.set_index("model").params[win])
    if params != model_params(win):
        raise SystemExit(f"{win}: stage 2 scored the setting {params}, but cv/search_best_params.json holds "
                         f"{model_params(win)}; rerun the candidate (predict.py --genebass --model {win} --overwrite "
                         f"and its burden run) or the search")
    with open_file(out, "w") as f:
        json.dump({"model": win, "params": params}, f, indent=2)
    print(f"scallionML = {win} {params}\n-> {out}")


# ---------------------------------------------------------------------------
# 4. the model: out-of-fold predictions, production fit on all genes
# ---------------------------------------------------------------------------
def fit_model(overwrite):
    out = get_scallionml_model_path("model")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite to fit again.")
        return
    sel = selected_model()
    name, params = sel["model"], sel["params"]
    print(f"scallionML = {name} {params}, random_state {SEED}")
    df = load_training_table()
    y = df[SCORE].to_numpy()

    # out-of-fold: each gene scored by the fit that left out its fold (the folds of the Genebass cross-fit)
    o = df[["markerID", "gene_symbol", "fold"]].copy()
    o["scallionML"] = oof(df, gene_folds(df), name, params)
    assert np.isfinite(o.scallionML).all()
    with open_file(get_scallionml_cv_path("oof_predictions"), "wb") as f:
        o.to_parquet(f, index=False)
    m = metrics(df, o.scallionML.to_numpy())
    print(f"out-of-fold: {df.gene_symbol.nunique()} genes, {int(df.hq.sum()):,} informative variants")
    print(pd.Series(m).round(4).to_string())

    # production model: all genes; the library's own estimator is saved
    est = build(name, len(FEATURES), seed=SEED, **params).fit(df[FEATURES], y).est
    p = est.predict(df[FEATURES])
    assert np.isfinite(p).all()                   # missing predictor values are handled by the trees
    with open_file(out, "wb") as f:
        joblib.dump(est, f)
    lib, ver = library_version(name)
    meta = {"model": name, "library": lib, "library_version": ver, "estimator": type(est).__name__,
            "params": params, "random_state": SEED, "n_trees": n_trees(est), "target": SCORE, "features": FEATURES,
            "n_train_variants": int(len(df)), "n_train_genes": int(df.gene_symbol.nunique()),
            "out_of_fold": {k: float(v) for k, v in m.items()},
            "training_prediction": {"median": float(np.median(p)), "p99": float(np.percentile(p, 99)),
                                    "max": float(p.max())}}
    with open_file(get_scallionml_model_path("metadata"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"{lib} {ver} {meta['estimator']}, {meta['n_trees']} trees\n-> {out}")


def main(args):
    if args.build_table:
        build_training_table(args.overwrite)
    if args.search:
        run_search(args.overwrite)
    if args.select:
        select_model(args.overwrite)
    if args.fit:
        fit_model(args.overwrite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="scallionML: training table, model selection, model fit.")
    parser.add_argument("--build-table", action="store_true", help="Training table with the fold of each gene")
    parser.add_argument("--search", action="store_true",
                        help="Stage 1: 12 settings of each model family cross-validated over all genes (hours)")
    parser.add_argument("--select", action="store_true",
                        help="Stage 2: the winner of weighted_burden.build_tables --model-selection -> "
                             "cv/selected_model.json")
    parser.add_argument("--fit", action="store_true",
                        help="The selected model: out-of-fold predictions, then the production model on all genes")
    parser.add_argument("--overwrite", action="store_true", help="Write the outputs again")
    main(parser.parse_args())
