import argparse

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from scallion.build_tables import fit_eb
from utils.io import open_file, path_exists
from utils.resources import LOGPDF_COLS, N_FOLDS, get_scallionml_prediction_path
from utils.scallion import DELTA
from utils.scallionml import KEY, load_training_table

EDGES = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99, 1.0])   # exome-wide percentile bins of the curve
MIN_BIN = 200                                     # training variants for a bin to enter the curve
W_MIN = 0.01                                      # smallest calibrated weight
# scores turned into weights: scallionML (cross-fitted mean of five), its first fit alone, the untrained
# mean rank, AlphaMissense; then the production scallionML
CANDS = ["scallionML", "scallionML_s0", "rank_mean", "AM"]
PERM_GC = ["scallionML", "AM"]                    # calibrated weights that also get shuffled controls
PERM_SEED = 20261118


def read_parquet(path):
    with open_file(path, "rb") as f:
        return pd.read_parquet(f)


def curve(gpct, L):
    """Monotone map from the exome-wide percentile of a score to the maximum-likelihood mean delta of the
    Scallion variants at that percentile: EB prior fitted per bin, isotonic over the bins."""
    b = np.clip(np.digitize(gpct, EDGES[1:-1]), 0, len(EDGES) - 2)
    mid, val, n = [], [], []
    for i in range(len(EDGES) - 1):
        m = b == i
        if m.sum() < MIN_BIN:
            continue
        mid.append(gpct[m].mean())
        val.append(float(fit_eb(L[m]) @ DELTA))
        n.append(int(m.sum()))
    iso = IsotonicRegression(increasing=True).fit(mid, val, sample_weight=n)
    return np.array(mid), iso.predict(mid), np.array(val), np.array(n)


def calibrate(overwrite):
    out_w = get_scallionml_prediction_path("genebass_weights")
    out_p = get_scallionml_prediction_path("genebass_predictions")
    if path_exists(out_w) and path_exists(out_p) and not overwrite:
        print(f"[i] {out_w} and {out_p} exist; use --overwrite to write them again.")
        return
    gb = read_parquet(get_scallionml_prediction_path("genebass_crossfit"))
    assert not gb.duplicated(KEY).any()
    prod = read_parquet(get_scallionml_prediction_path("genebass_production"))
    assert (prod[KEY + ["gene"]].to_numpy() == gb[KEY + ["gene"]].to_numpy()).all()
    gb["production"] = prod.scallionML.to_numpy()
    train = load_training_table(columns=KEY + ["gene_symbol"] + LOGPDF_COLS)
    tgenes = set(train.gene_symbol)
    out = gb[KEY + ["gene", "fold"]].copy()
    curves = []

    def train_at(gpct):
        """Training variants with the exome-wide percentile of their Genebass row, under their own gene."""
        g = gb[KEY + ["scallion_gene", "fold"]].assign(gpct=gpct).rename(columns={"scallion_gene": "gene_symbol"})
        return train.merge(g, on=KEY + ["gene_symbol"], how="inner").dropna(subset=["gpct"])

    # <score>__pg  percentile within the gene; <score>__gc  calibrated weight, the curve applied to a gene
    # fitted without the genes of its fold
    for c in CANDS:
        out[f"{c}__pg"] = gb.groupby("gene")[c].rank(method="average", pct=True)
        gpct = gb[c].rank(method="average", pct=True)
        tr = train_at(gpct)
        w = pd.Series(np.nan, index=gb.index)
        for k in range(N_FOLDS):
            d = tr[tr.fold != k]
            mid, fit, raw, n = curve(d.gpct.to_numpy(), d[LOGPDF_COLS].to_numpy())
            m = (gb.fold == k) & gpct.notna()
            w[m] = np.interp(gpct[m], mid, fit)
            curves += [{"score": c, "fold_left_out": k, "gpct": x, "delta_iso": y, "delta_raw": r, "n": nn}
                       for x, y, r, nn in zip(mid, fit, raw, n)]
        out[f"{c}__gc"] = w.clip(lower=W_MIN)
        if c == "scallionML":
            # production weight: one curve, fitted on every Scallion variant at its cross-fitted percentile
            mid, fit, raw, n = curve(tr.gpct.to_numpy(), tr[LOGPDF_COLS].to_numpy())
            curves += [{"score": "production", "fold_left_out": -1, "gpct": x, "delta_iso": y, "delta_raw": r,
                        "n": nn} for x, y, r, nn in zip(mid, fit, raw, n)]
            out["production__pg"] = gb.groupby("gene").production.rank(method="average", pct=True)
            out["production__gc"] = np.clip(np.interp(gb.production.rank(method="average", pct=True), mid, fit),
                                            W_MIN, None)
        print(f"{c:14s} coverage {gb[c].notna().mean():.4f}  training variants in the curve {len(tr):,}  "
              f"calibrated weight: median {out[f'{c}__gc'].median():.3f} p99 {out[f'{c}__gc'].quantile(.99):.3f} "
              f"max {out[f'{c}__gc'].max():.3f}", flush=True)

    # a missing weight takes the mean weight of its gene for that score; the AlphaMissense weights before
    # this are kept as AM_noimp__*
    for t in ("pg", "gc"):
        out[f"AM_noimp__{t}"] = out[f"AM__{t}"]
    rows = []
    for col in [c for c in out.columns if "__" in c and "_noimp__" not in c]:
        miss = out[col].isna()
        out[col] = out[col].fillna(out.groupby("gene")[col].transform("mean"))
        still = out[col].isna()
        rows.append({"weight": col, "variants_missing": int(miss.sum()), "pct_missing": 100 * miss.mean(),
                     "genes_with_a_missing_weight": int(out.gene[miss].nunique()),
                     "variants_imputed": int((miss & ~still).sum()), "variants_still_missing": int(still.sum()),
                     "genes_without_any_weight": int(out.gene[still].nunique()),
                     "mean_imputed_value": float(out[col][miss & ~still].mean()) if (miss & ~still).any() else np.nan,
                     "mean_observed_value": float(out[col][~miss].mean())})
    imp = pd.DataFrame(rows)
    with open_file(get_scallionml_prediction_path("imputation_summary"), "w") as f:
        imp.to_csv(f, sep="\t", index=False)
    print("\nimputation by the gene mean:")
    print(imp.round(4).to_string(index=False))

    # shuffled controls: random within-gene percentiles, and calibrated weights permuted within each gene
    rng = np.random.default_rng(PERM_SEED)
    for s in range(1, 6):
        out[f"perm__pg__s{s}"] = pd.Series(rng.random(len(gb)), index=gb.index).groupby(gb.gene).rank(pct=True)
    order = np.argsort(gb.gene.to_numpy(), kind="stable")
    g = gb.gene.to_numpy()[order]
    starts = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1, len(gb)]
    for c in PERM_GC:
        v = out[f"{c}__gc"].to_numpy()
        for s in range(1, 4):
            p = np.empty(len(gb))
            for i, j in zip(starts[:-1], starts[1:]):
                idx = order[i:j]
                p[idx] = v[rng.permutation(idx)]
            out[f"{c}__gc__perm{s}"] = p
    wcols = [c for c in out.columns if "__" in c]
    out[wcols] = out[wcols].round(5)
    out["locus"] = out.chrom + ":" + out.pos.astype(str)

    with open_file(get_scallionml_prediction_path("calibration_curves"), "w") as f:
        pd.DataFrame(curves).to_csv(f, sep="\t", index=False)
    out[["locus", "ref", "alt", "gene"] + wcols].to_csv(out_w, sep="\t", index=False, na_rep="NA")
    print(f"\n{len(out):,} rows, {len(wcols)} weight columns -> {out_w}")

    # the exome-wide predictions
    pred = gb[KEY + ["gene"]].copy()
    pred["scallionML"] = gb.production.round(6)
    pred["scallionML_crossfit"] = gb.scallionML.round(6)
    pred["scallion_training_gene"] = gb.scallion_gene.isin(tgenes).to_numpy()
    pred["scallionML_pct_gene"] = out["production__pg"].to_numpy()
    pred["scallionML_weight_calibrated"] = out["production__gc"].to_numpy()
    pred.to_csv(out_p, sep="\t", index=False)
    print(f"{len(pred):,} variants, {pred.gene.nunique():,} genes "
          f"({pred.gene[pred.scallion_training_gene].nunique()} training) -> {out_p}")


def main(args):
    calibrate(args.overwrite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Burden weights of the Genebass missense variants from the scallionML predictions: within-gene "
                    "percentiles and calibrated weights, with shuffled controls.")
    parser.add_argument("--overwrite", action="store_true", help="Write the outputs again")
    main(parser.parse_args())
