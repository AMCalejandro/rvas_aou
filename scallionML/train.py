import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor

from utils.io import open_file, path_exists
from utils.resources import (
    LOGPDF_COLS,
    MEAN5_SEEDS,
    SCALLIONML_FEATURES as FEATURES,
    SCORE,
    SELECTION_METRIC,
    get_scallion_table_path,
    get_scallionml_cv_path,
    get_scallionml_input_path,
    get_scallionml_model_path,
)
from utils.scallion import load_scores
from utils.scallionml import (
    ML_NAME,
    ML_SINGLE,
    SEED_COLS,
    TUNABLE,
    gene_fold,
    gene_folds,
    load_training_table,
    metrics,
    model_params,
    oof,
    random_folds,
    sample_params,
    selected_params,
)

N_TRIALS = 12                                     # random settings per tuned model in the search
N_ASSIGNMENTS = 20                                # random fold assignments in --fold-noise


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
# 2. model search: gene-grouped CV over all genes (settings of the competitors; scallionML's are fixed)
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
    print(f"\nbest {ML_SINGLE} setting of the search (highest {SELECTION_METRIC}; a sensitivity row of "
          f"--fold-noise, scallionML uses SCALLIONML_PARAMS):", best[ML_SINGLE]["params"])


# ---------------------------------------------------------------------------
# 3. the model: production fit on all genes, out-of-fold predictions
# ---------------------------------------------------------------------------
def voting():
    """The five fits as one scikit-learn estimator: predict() is their mean, and loading it needs no code from here."""
    return VotingRegressor([(f"seed{s}", HistGradientBoostingRegressor(
        monotonic_cst=[1] * len(FEATURES), random_state=s, **model_params(ML_SINGLE))) for s in MEAN5_SEEDS])


def fit_model(overwrite):
    out = get_scallionml_model_path("model")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite to fit again.")
        return
    df = load_training_table()
    y = df[SCORE].to_numpy()

    # out-of-fold: each gene scored by the five fits that left out its fold (the folds of the Genebass cross-fit)
    P = np.full((len(df), len(MEAN5_SEEDS)), np.nan)
    for k, (tr, te) in enumerate(gene_folds(df)):
        v = voting().fit(df.iloc[tr][FEATURES], y[tr])
        P[te] = np.column_stack([m.predict(df.iloc[te][FEATURES]) for m in v.estimators_])
        print(f"fold {k}: fitted on {len(tr):,} rows, scored {len(te):,}", flush=True)
    assert np.isfinite(P).all()
    o = df[["markerID", "gene_symbol", "fold"]].copy()
    o[SEED_COLS] = P
    o["scallionML"] = P.mean(1)
    with open_file(get_scallionml_cv_path("oof_predictions"), "wb") as f:
        o.to_parquet(f, index=False)
    rows = [{"model": f"seed {s}", **metrics(df, P[:, j])} for j, s in enumerate(MEAN5_SEEDS)]
    mean5 = metrics(df, P.mean(1))
    rows.append({"model": "mean of five", **mean5})
    tab = pd.DataFrame(rows)
    with open_file(get_scallionml_model_path("oof_fits"), "w") as f:
        tab.to_csv(f, sep="\t", index=False)
    print(f"out-of-fold: {df.gene_symbol.nunique()} genes, {int(df.hq.sum()):,} informative variants")
    print(tab[["model", "rho_hq", "rho_hq_within", "rho_hq_between", "wg_rho_hq"]].round(4).to_string(index=False))

    # production model: all genes
    prod = voting().fit(df[FEATURES], y)
    p = prod.predict(df[FEATURES])
    assert np.isfinite(p).all()                   # missing predictor values are handled by the trees
    with open_file(out, "wb") as f:
        joblib.dump(prod, f)
    meta = {"model": ML_NAME,
            "description": "mean of five HistGradientBoostingRegressor fits (random_state 0-4), each non-decreasing "
                           "in every predictor; saved as a scikit-learn VotingRegressor",
            "seeds": list(MEAN5_SEEDS), "n_trees_per_fit": [int(m.n_iter_) for m in prod.estimators_],
            "params": model_params(ML_SINGLE), "target": SCORE, "features": FEATURES,
            "n_train_variants": int(len(df)), "n_train_genes": int(df.gene_symbol.nunique()),
            "out_of_fold": {k: float(v) for k, v in mean5.items()},
            "out_of_fold_single_fits_within": [float(r["rho_hq_within"]) for r in rows[:-1]],
            "training_prediction": {"median": float(np.median(p)), "p99": float(np.percentile(p, 99)),
                                    "max": float(p.max())},
            "scikit_learn": sklearn.__version__}
    with open_file(get_scallionml_model_path("metadata"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"trees per fit: {meta['n_trees_per_fit']}\n-> {out}")


# ---------------------------------------------------------------------------
# 4. robustness: candidates over random fold assignments
# ---------------------------------------------------------------------------
FOLD_NOISE = {                                    # candidate -> model of the zoo
    "scallionML": ML_NAME,
    "scallionML, search-best setting": ML_NAME,   # the setting with the highest within-gene correlation in the search
    "scallionML, alternative setting": ML_NAME,   # a faster setting of the search grid (ALTERNATIVE_PARAMS)
    "one fit": ML_SINGLE,
    "LightGBM": "mono_lgbm",
    "XGBoost": "mono_xgb",
    "mean rank": "rank_mean",
    "AlphaMissense alone": "single:AM",
}


# sensitivity only: twice the learning rate and half the iterations of SCALLIONML_PARAMS
ALTERNATIVE_PARAMS = {"learning_rate": 0.1, "max_iter": 400, "max_leaf_nodes": 7, "min_samples_leaf": 100,
                      "l2_regularization": 10.0}


def paired(tab, col, ref):
    """Each candidate against ref over the random assignments: level, and candidate minus ref on the same folds."""
    w = tab[tab.folds == "random"].pivot(index="assignment", columns="candidate", values=col)
    d = w.sub(w[ref], axis=0)
    return pd.DataFrame({"mean": w.mean(), "sd": w.std(), "min": w.min(), "max": w.max(),
                         "diff_mean": d.mean(), "diff_sd": d.std(), "diff_min": d.min(), "diff_max": d.max(),
                         "n_better": (d > 0).sum()}).loc[list(FOLD_NOISE)]


def fold_noise(overwrite, n_assignments):
    """Out-of-fold correlations of scallionML and its competitors on the md5 folds and over random assignments
    of all genes to five folds (random_folds, seeds 0 to n - 1), each candidate on the same folds. Separates a
    better model from a luckier fold assignment; the search-best and alternative settings show that the
    conclusions do not depend on the fixed setting of scallionML."""
    out = get_scallionml_cv_path("fold_noise")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite to run it again.")
        return
    params = {k: model_params(m) for k, m in FOLD_NOISE.items()}
    params["scallionML, search-best setting"] = selected_params()[ML_SINGLE]
    params["scallionML, alternative setting"] = ALTERNATIVE_PARAMS
    for k, m in FOLD_NOISE.items():
        print(f"  {k}: {m} {params[k]}")
    df = load_training_table()
    rows = []
    assignments = [("md5", -1, gene_folds(df))] + [("random", s, None) for s in range(n_assignments)]
    for kind, s, folds in assignments:
        folds = random_folds(df, s) if folds is None else folds
        for k, m in FOLD_NOISE.items():
            t0 = time.time()
            r = metrics(df, oof(df, folds, m, params[k]))
            rows.append({"folds": kind, "assignment": s, "candidate": k, "model": m, **r, "secs": time.time() - t0,
                         "params": json.dumps(params[k])})
            print(f"{kind:6s} {s:2d}  {k:32s} within {r['rho_hq_within']:.4f}  pooled {r['rho_hq']:.4f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
    tab = pd.DataFrame(rows)
    with open_file(out, "w") as f:
        tab.to_csv(f, sep="\t", index=False)

    print("\nmd5 folds\n" + tab[tab.folds == "md5"].set_index("candidate")[["rho_hq_within", "rho_hq", "wg_rho_hq"]]
          .round(4).to_string())
    for col in ("rho_hq_within", "rho_hq", "wg_rho_hq"):
        for ref in ("scallionML", "AlphaMissense alone"):
            print(f"\n{col} over {n_assignments} random fold assignments (diff: candidate minus {ref}, same folds)")
            print(paired(tab, col, ref).round(4).to_string())
    print(f"-> {out}")


def main(args):
    if args.build_table:
        build_training_table(args.overwrite)
    if args.search:
        run_search(args.overwrite)
    if args.fit:
        fit_model(args.overwrite)
    if args.fold_noise:
        fold_noise(args.overwrite, args.n_assignments)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="scallionML: training table, model search, model fit.")
    parser.add_argument("--build-table", action="store_true", help="Training table with the fold of each gene")
    parser.add_argument("--search", action="store_true",
                        help="Cross-validated comparison of the models over all genes; settings of the competitors (hours)")
    parser.add_argument("--fit", action="store_true",
                        help="Mean of five fits: out-of-fold predictions, then the production model on all genes")
    parser.add_argument("--fold-noise", action="store_true",
                        help="scallionML and its competitors over random fold assignments (after --search)")
    parser.add_argument("--n-assignments", type=int, default=N_ASSIGNMENTS, help="Fold assignments of --fold-noise")
    parser.add_argument("--overwrite", action="store_true", help="Write the outputs again")
    main(parser.parse_args())
