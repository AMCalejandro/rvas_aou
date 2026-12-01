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
    N_FOLDS,
    TUNABLE,
    dev_folds,
    gene_split,
    load_dev_test,
    load_training_table,
    metrics,
    model_params,
    oof,
    sample_params,
)

N_TRIALS = 12                                     # random settings per tuned model in the search
N_ASSIGNMENTS = 20                                # random fold assignments in --fold-noise


# ---------------------------------------------------------------------------
# 1. training table and gene split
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

    # 80/20 split of the genes, stratified by single- or multi-trait
    test = gene_split(df.groupby("gene_symbol").multi_trait.first())
    df["split"] = np.where(df.gene_symbol.isin(test), "test", "dev")
    genes = df.groupby("gene_symbol").agg(multi_trait=("multi_trait", "first"), split=("split", "first"))
    print(f"{len(df):,} variants, {len(genes)} genes: {int((genes.split == 'dev').sum())} development, "
          f"{int((genes.split == 'test').sum())} held out ({int(df[df.split == 'test'].hq.sum()):,} informative "
          f"held-out variants)")
    print(genes.groupby(["split", "multi_trait"]).size().rename("genes").to_string())

    with open_file(get_scallionml_input_path("gene_split"), "w") as f:
        genes.reset_index().to_csv(f, sep="\t", index=False)
    with open_file(out, "wb") as f:
        df.to_parquet(f, index=False)
    print(f"-> {out}")


# ---------------------------------------------------------------------------
# 2. model search: gene-grouped CV on the development genes
# ---------------------------------------------------------------------------
def run_search(overwrite):
    out = get_scallionml_cv_path("search_trials")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite to run the search again.")
        return
    df = load_training_table()
    dev = df[df.split == "dev"].reset_index(drop=True)
    folds = dev_folds(dev)
    rng = np.random.default_rng(0)
    trials, best = [], {}
    models = [f"single:{f}" for f in FEATURES] + ["rank_mean", "pos_linear"] + list(TUNABLE)
    for model in models:
        configs = [sample_params(model, rng) for _ in range(N_TRIALS)] if model in TUNABLE else [{}]
        for i, p in enumerate(configs):
            t0 = time.time()
            m = metrics(dev, oof(dev, folds, model, p))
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
    print(f"\nselected scallionML setting (highest {SELECTION_METRIC}):", best["mono_hgb"]["params"])


# ---------------------------------------------------------------------------
# 2b. candidates over random fold assignments
# ---------------------------------------------------------------------------
def fold_noise(overwrite, n_assignments):
    """Within-gene correlation of scallionML and of other candidates of the search, each over the same random
    assignments of the development genes to five folds (seed s: genes in sorted order, permuted, modulo 5).
    Separates a better model from a luckier fold assignment."""
    out = get_scallionml_cv_path("fold_noise")
    if path_exists(out) and not overwrite:
        print(f"[i] {out} exists; use --overwrite to run it again.")
        return
    with open_file(get_scallionml_cv_path("search_trials")) as f:
        trials = pd.read_csv(f, sep="\t")
    best = lambda model, col: json.loads(trials[trials.model == model].sort_values(col, ascending=False).params.iloc[0])
    candidates = {
        "scallionML": (ML_NAME, model_params(ML_NAME)),
        "mean of five, best pooled setting of the search": (ML_NAME, best("mono_hgb", "rho_hq")),
        "one fit": (ML_SINGLE, model_params(ML_SINGLE)),
        "LightGBM": ("mono_lgbm", model_params("mono_lgbm")),
        "XGBoost": ("mono_xgb", model_params("mono_xgb")),
        "AlphaMissense alone": ("single:AM", {}),
    }
    for k, (m, p) in candidates.items():
        print(f"  {k}: {m} {p}")
    df = load_training_table()
    dev = df[df.split == "dev"].reset_index(drop=True)
    genes = np.array(sorted(dev.gene_symbol.unique()))
    rows = []
    for s in range(n_assignments):
        g2f = pd.Series(np.random.default_rng(s).permutation(len(genes)) % N_FOLDS, index=genes)
        fold = dev.gene_symbol.map(g2f).to_numpy()
        folds = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(N_FOLDS)]
        for k, (m, p) in candidates.items():
            t0 = time.time()
            r = metrics(dev, oof(dev, folds, m, p))
            rows.append({"assignment": s, "candidate": k, "model": m, **r, "secs": time.time() - t0,
                         "params": json.dumps(p)})
            print(f"assignment {s:2d}  {k:48s} within {r['rho_hq_within']:.4f}  pooled {r['rho_hq']:.4f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
    tab = pd.DataFrame(rows)
    with open_file(out, "w") as f:
        tab.to_csv(f, sep="\t", index=False)

    # paired against scallionML, assignment by assignment
    for col in ("rho_hq_within", "rho_hq"):
        w = tab.pivot(index="assignment", columns="candidate", values=col)
        d = w.sub(w["scallionML"], axis=0)
        summ = pd.DataFrame({"mean": w.mean(), "sd": w.std(), "min": w.min(), "max": w.max(),
                             "diff_mean": d.mean(), "diff_min": d.min(), "diff_max": d.max(),
                             "n_better": (d > 0).sum()}).loc[list(candidates)]
        print(f"\n{col} over {n_assignments} fold assignments (diff: candidate minus scallionML, same folds)")
        print(summ.round(4).to_string())
    print(f"-> {out}")


# ---------------------------------------------------------------------------
# 3. the model: mean of five fits, held-out genes and production fit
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
    df, dev, test = load_dev_test()

    # fitted on the development genes, scored on the held-out genes
    vd = voting().fit(dev[FEATURES], dev[SCORE].to_numpy())
    P = np.column_stack([m.predict(test[FEATURES]) for m in vd.estimators_])
    assert np.allclose(vd.predict(test[FEATURES]), P.mean(1))
    rows = [{"model": f"seed {s}", "n_trees": int(m.n_iter_), **metrics(test, P[:, j])}
            for j, (s, m) in enumerate(zip(MEAN5_SEEDS, vd.estimators_))]
    mean5 = metrics(test, P.mean(1))
    rows.append({"model": "mean of five", "n_trees": np.nan, **mean5})
    tab = pd.DataFrame(rows)
    with open_file(get_scallionml_model_path("heldout_fits"), "w") as f:
        tab.to_csv(f, sep="\t", index=False)
    print(f"held-out genes: {test.gene_symbol.nunique()} genes, {int(test.hq.sum()):,} informative variants")
    print(tab[["model", "n_trees", "rho_hq", "rho_hq_within", "rho_hq_between", "wg_rho_hq"]].round(4).to_string(index=False))

    # production model: all genes
    prod = voting().fit(df[FEATURES], df[SCORE].to_numpy())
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
            "heldout_test": {k: float(v) for k, v in mean5.items()},
            "heldout_test_single_fits_within": [float(r["rho_hq_within"]) for r in rows[:-1]],
            "training_prediction": {"median": float(np.median(p)), "p99": float(np.percentile(p, 99)),
                                    "max": float(p.max())},
            "scikit_learn": sklearn.__version__}
    with open_file(get_scallionml_model_path("metadata"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"trees per fit: {meta['n_trees_per_fit']}\n-> {out}")


def main(args):
    if args.build_table:
        build_training_table(args.overwrite)
    if args.search:
        run_search(args.overwrite)
    if args.fold_noise:
        fold_noise(args.overwrite, args.n_assignments)
    if args.fit:
        fit_model(args.overwrite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="scallionML: training table, model search, model fit.")
    parser.add_argument("--build-table", action="store_true", help="Training table and gene split")
    parser.add_argument("--search", action="store_true",
                        help="Cross-validated comparison of the models on the development genes; selects the settings (hours)")
    parser.add_argument("--fold-noise", action="store_true",
                        help="scallionML and the best settings of the search over random fold assignments (after --search)")
    parser.add_argument("--n-assignments", type=int, default=N_ASSIGNMENTS, help="Fold assignments of --fold-noise")
    parser.add_argument("--fit", action="store_true",
                        help="Mean of five fits: held-out genes, then the production model on all genes")
    parser.add_argument("--overwrite", action="store_true", help="Write the outputs again")
    main(parser.parse_args())
