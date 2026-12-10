import argparse

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from scallionML.calibrate import EDGES, MIN_BIN, W_MIN, curve, read_parquet
from utils.io import open_file, path_exists
from utils.resources import (
    LOGPDF_COLS,
    N_FOLDS,
    get_scallionml_prediction_path,
    get_weighted_burden_weights_path,
)
from utils.scallionml import KEY, load_clinvar_eval, load_training_table

SCORES = ["scallionML", "AM", "rank_mean"]       # scallionML is the cross-fitted score
POWERS = [2, 4, 8]                                # powers of the exome-wide rank
SHARES = [5, 10, 15]                              # top X% kept by a threshold mask
ID_COLS = ["locus", "ref", "alt", "gene"]
pd.set_option("display.width", 250)


def write_tsv(df, name):
    with open_file(get_weighted_burden_weights_path(name), "w") as f:
        df.to_csv(f, sep="\t", index=False)


def clinvar_curve(gpct, y):
    """Monotone map from the exome-wide percentile of a score to the share of pathogenic variants among the
    ClinVar-classified ones at that percentile (bins and isotonic fit of the Scallion curve)."""
    b = np.clip(np.digitize(gpct, EDGES[1:-1]), 0, len(EDGES) - 2)
    mid, val, n = [], [], []
    for i in range(len(EDGES) - 1):
        m = b == i
        if m.sum() < MIN_BIN:
            continue
        mid.append(gpct[m].mean())
        val.append(float(y[m].mean()))
        n.append(int(m.sum()))
    iso = IsotonicRegression(increasing=True).fit(mid, val, sample_weight=n)
    return np.array(mid), iso.predict(mid), np.array(val), np.array(n)


def check_equal(mine, theirs, label):
    """A recomputed weight must equal the column of the main weight table (5 decimals, same missing rows)."""
    x, y = np.round(np.asarray(mine, float), 5), np.asarray(theirs, float)
    d = np.nanmax(np.abs(x - y))
    same = np.array_equal(np.isnan(x), np.isnan(y))
    print(f"check {label:40s} max abs diff {d:.1e}; missing in the same rows: {same}")
    assert d < 1e-9 and same, label


# ---------------------------------------------------------------------------
# steep weights: the parts of the calibrated weight taken apart
# ---------------------------------------------------------------------------
def steep_weights(gb, main):
    """Per score, from the exome-wide rank r and the within-gene percentile q:
      __gr  r;  __gp2, __gp4, __gp8  r to a power;  __cv  ClinVar curve of r (fitted without the fold)
      __pc  the Scallion curve applied to q;  __pp4  q to the power 4
    floored at W_MIN; a missing weight takes the mean of its gene."""
    train = load_training_table(columns=KEY + ["gene_symbol"] + LOGPDF_COLS)
    cv = load_clinvar_eval()[KEY + ["y"]]
    out = pd.DataFrame(index=gb.index)
    curves = []
    for c in SCORES:
        pg = gb.groupby("gene")[c].rank(method="average", pct=True)
        gpct = gb[c].rank(method="average", pct=True)
        tr = train.merge(gb[KEY + ["scallion_gene", "fold"]].assign(gpct=gpct)
                         .rename(columns={"scallion_gene": "gene_symbol"}),
                         on=KEY + ["gene_symbol"], how="inner").dropna(subset=["gpct"])
        cl = cv.merge(gb[KEY + ["fold"]].assign(gpct=gpct), on=KEY, how="inner").dropna(subset=["gpct"])
        print(f"{c}: Scallion variants in the curve {len(tr):,}; ClinVar variants among the Genebass variants "
              f"{len(cl):,} ({int(cl.y.sum()):,} pathogenic)", flush=True)
        gc, pc, cvw = (pd.Series(np.nan, index=gb.index) for _ in range(3))
        for k in range(N_FOLDS):
            m = (gb.fold == k) & gpct.notna()
            d = tr[tr.fold != k]
            mid, fit, raw, n = curve(d.gpct.to_numpy(), d[LOGPDF_COLS].to_numpy())
            gc[m] = np.interp(gpct[m], mid, fit)
            pc[m] = np.interp(pg[m], mid, fit)
            curves += [{"score": c, "curve": "scallion", "fold_left_out": k, "gpct": x, "iso": y, "raw": r, "n": nn}
                       for x, y, r, nn in zip(mid, fit, raw, n)]
            d = cl[cl.fold != k]
            mid, fit, raw, n = clinvar_curve(d.gpct.to_numpy(), d.y.to_numpy(float))
            cvw[m] = np.interp(gpct[m], mid, fit)
            curves += [{"score": c, "curve": "clinvar", "fold_left_out": k, "gpct": x, "iso": y, "raw": r, "n": nn}
                       for x, y, r, nn in zip(mid, fit, raw, n)]
        # the percentile and calibrated weights recomputed here equal the main table before imputation
        ref = "AM_noimp" if c == "AM" else c
        check_equal(pg, main[f"{ref}__pg"], f"{c}__pg = main {ref}__pg")
        check_equal(gc.clip(lower=W_MIN), main[f"{ref}__gc"], f"{c}__gc = main {ref}__gc")
        cols = {"gr": gpct, **{f"gp{k}": gpct ** k for k in POWERS}, "cv": cvw, "pc": pc, "pp4": pg ** 4}
        for t, x in cols.items():
            out[f"{c}__{t}"] = x.clip(lower=W_MIN)
    for col in out.columns:
        out[col] = out[col].fillna(out[col].groupby(gb.gene).transform("mean"))
    return out.round(5), pd.DataFrame(curves)


def steep_summary(w):
    """Shape of each weight: quantiles, share of the total weight on the top tenth of variants, correlation with
    the calibrated weight of the same score."""
    ref = [f"{c}__{t}" for c in SCORES for t in ("pg", "gc")] + ["AM_noimp__pg"]
    rows = []
    for col in ref + [c for c in w.columns if c.split("__")[-1] in ("gr", "gp2", "gp4", "gp8", "cv", "pc", "pp4", "raw")]:
        x = w[col]
        base = w[col.split("__")[0].replace("_noimp", "") + "__gc"]
        rows.append({"weight": col, "missing": int(x.isna().sum()), "median": x.median(), "p90": x.quantile(.9),
                     "p99": x.quantile(.99), "max": x.max(), "p99_over_median": x.quantile(.99) / x.median(),
                     "share_of_weight_in_top_10pct": x[x >= x.quantile(.9)].sum() / x.sum(),
                     "spearman_with_calibrated": x.corr(base, method="spearman"),
                     "pearson_with_calibrated": x.corr(base)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# raw scores
# ---------------------------------------------------------------------------
def raw_weights(gb):
    """The AlphaMissense pathogenicity score itself as the weight: AM_noimp__raw as given (a variant without a
    score is not in the test), AM__raw with a missing score replaced by the mean of its gene."""
    x = gb["AM"].astype(float)
    assert x.dropna().between(0, 1).all(), "AlphaMissense score outside [0, 1]"
    out = pd.DataFrame({"AM_noimp__raw": x, "AM__raw": x.fillna(x.groupby(gb.gene).transform("mean"))},
                       index=gb.index)
    print(f"AlphaMissense raw: scored {x.notna().sum():,} of {len(x):,} ({x.notna().mean():.4f}); range "
          f"[{x.min():.4f}, {x.max():.4f}], median {x.median():.4f}; imputed by the gene mean "
          f"{int((x.isna() & out.AM__raw.notna()).sum()):,}; still missing {int(out.AM__raw.isna().sum()):,}",
          flush=True)
    return out.round(5)


# ---------------------------------------------------------------------------
# threshold masks
# ---------------------------------------------------------------------------
def threshold_masks(gb, main):
    """Per score and share X: __ptXX = 1 for the top X% of the score within its gene, __gtXX across all
    variants ("top X%": percentile rank > 1 - X/100). A variant without a score is not in the mask."""
    out = pd.DataFrame(index=gb.index)
    rows = []
    for c in SCORES:
        pg = gb.groupby("gene")[c].rank(method="average", pct=True)
        gp = gb[c].rank(method="average", pct=True)
        check_equal(pg, main["AM_noimp__pg" if c == "AM" else f"{c}__pg"], f"{c} within-gene percentile")
        for scope, r in (("pt", pg), ("gt", gp)):
            for x in SHARES:
                col = f"{c}__{scope}{x:02d}"
                m = (r > 1 - x / 100).to_numpy()                   # a missing rank compares False
                out[col] = m.astype(np.int8)
                per = pd.Series(m).groupby(gb.gene.to_numpy()).sum()
                rows.append({"weight": col, "variants_in_mask": int(m.sum()),
                             "share_of_scored": m.sum() / r.notna().sum(),
                             "genes_with_a_variant": int((per > 0).sum()), "genes_without": int((per == 0).sum()),
                             "median_variants_per_gene": float(per.median()),
                             "genes_with_one_variant": int((per == 1).sum())})
    # overlap of the scallionML mask with the masks of the other two scores
    for r in rows:
        c, t = r["weight"].split("__")
        if c == "scallionML":
            s, am, rm = (out[f"{k}__{t}"].to_numpy(bool) for k in SCORES)
            r["jaccard_with_AM"] = (s & am).sum() / (s | am).sum()
            r["jaccard_with_rank_mean"] = (s & rm).sum() / (s | rm).sum()
    return out, pd.DataFrame(rows)


def build_weights(overwrite):
    out_path = get_weighted_burden_weights_path("weights")
    if path_exists(out_path) and not overwrite:
        print(f"[i] {out_path} exists; use --overwrite to write it again.")
        return
    gb = read_parquet(get_scallionml_prediction_path("genebass_crossfit"))
    gb = gb[KEY + ["gene", "scallion_gene", "fold"] + SCORES]
    assert not gb.duplicated(KEY).any()
    main = pd.read_csv(get_scallionml_prediction_path("genebass_weights"), sep="\t", na_values=["NA"])
    ids = pd.DataFrame({"locus": gb.chrom + ":" + gb.pos.astype(str), "ref": gb.ref, "alt": gb.alt, "gene": gb.gene})
    assert (main[ID_COLS].to_numpy() == ids.to_numpy()).all(), "main weight table not in the order of the predictions"
    print(f"{len(gb):,} variants in {gb.gene.nunique():,} genes; main table {sum('__' in c for c in main.columns)} "
          f"weight columns", flush=True)

    print("\n=== steep weights ===", flush=True)
    steep, curves = steep_weights(gb, main)
    print("\n=== raw scores ===", flush=True)
    w = pd.concat([main, steep, raw_weights(gb)], axis=1)
    summ = steep_summary(w)
    write_tsv(curves, "steep_curves")
    write_tsv(summ, "steep_summary")
    print(summ.round(4).to_string(index=False))

    print("\n=== threshold masks ===", flush=True)
    masks, tsumm = threshold_masks(gb, main)
    write_tsv(tsumm, "threshold_summary")
    print(tsumm.round(4).to_string(index=False))

    w = pd.concat([w, masks], axis=1)
    wcols = [c for c in w.columns if "__" in c]
    assert len(set(wcols)) == len(wcols)
    w[ID_COLS + wcols].to_csv(out_path, sep="\t", index=False, na_rep="NA")
    print(f"\n{len(w):,} rows, {len(wcols)} weight columns -> {out_path}\n{wcols}")


def main(args):
    build_weights(args.overwrite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Weights of the burden run: the main weights of scallionML/calibrate.py, the steep weights and "
                    "the threshold masks, in one table.")
    parser.add_argument("--overwrite", action="store_true", help="Write the table again")
    main(parser.parse_args())
