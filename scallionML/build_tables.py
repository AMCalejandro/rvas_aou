import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor

from utils.io import open_file
from utils.resources import (
    CLINVAR_TRAINED,
    DELTA,
    GNOMAD_CONSTRAINT,
    LOGPDF_COLS,
    PLOF_LIKE,
    SCALLIONML_FEATURES as FEATURES,
    SCORE,
    SELECTION_METRIC,
    get_processed_path,
    get_scallionml_cv_path,
    get_scallionml_results_path,
)
from utils.scallionml import (
    ML_NAME,
    ML_SINGLE,
    MIN_GENE_N,
    PREDICTOR_NAMES as NAMES,
    SEED_COLS,
    auroc,
    build,
    gene_folds,
    load_clinvar_eval,
    load_model,
    load_oof,
    load_training_table,
    model_params,
    oof,
    spearman_cols,
)

N_BOOT, SEED = 1000, 1                            # gene bootstrap; each table draws from its own generator
# Every evaluation is cross-fitted over all genes: each gene is scored by fits that left out its fold (gene_folds,
# the folds of the Genebass cross-fit), so the scores evaluated are the scores the burden test uses.


def table_path(name):
    return get_scallionml_results_path("tables", name)


def write_tsv(df, name, **kw):
    with open_file(table_path(name), "w") as f:
        df.to_csv(f, sep="\t", **kw)


def write_json(obj, name):
    with open_file(table_path(name), "w") as f:
        json.dump(obj, f, indent=1)


def rho(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def demean(v, g):
    return v - pd.Series(v).groupby(g).transform("mean").to_numpy()


def load_cv():
    """Training table, its folds and the out-of-fold scallionML of train.py --fit."""
    df = load_training_table()
    return df, gene_folds(df), load_oof(df)


def cv_predict(df, folds, o, model, feats=FEATURES):
    """Out-of-fold prediction of a model of the zoo. scallionML and its single fit (random_state 0) are those
    of train.py --fit, the same fits."""
    if model == ML_NAME and feats == FEATURES:
        return o.scallionML.to_numpy()
    if model == ML_SINGLE and feats == FEATURES:
        return o[SEED_COLS[0]].to_numpy()
    return oof(df, folds, model, model_params(model), feats)


def assignment_range():
    """Model of the zoo -> out-of-fold correlation over the random fold assignments of train.py --fold-noise
    (min, mean, max) and the difference from scallionML on the same folds (this minus scallionML)."""
    with open_file(get_scallionml_cv_path("fold_noise")) as f:
        t = pd.read_csv(f, sep="\t")
    # one candidate per model: scallionML at its fixed setting (the other settings of it are sensitivity rows)
    t = t[(t.folds == "random") & ((t.model != ML_NAME) | (t.candidate == "scallionML"))]
    assert not t.duplicated(["assignment", "model"]).any()
    out = {}
    for col, comp in (("rho_hq_within", "within"), ("rho_hq", "pooled"), ("wg_rho_hq", "median_per_gene")):
        w = t.pivot(index="assignment", columns="model", values=col)
        d = w.sub(w[ML_NAME], axis=0)
        out[comp] = pd.DataFrame({"assign_min": w.min(), "assign_mean": w.mean(), "assign_max": w.max(),
                                  "assign_diff_min": d.min(), "assign_diff_max": d.max(),
                                  "assign_n_better": (d > 0).sum(), "n_assignments": len(w)})
    return out


# ---------------------------------------------------------------------------
# Fig 4: cross-fitted ranking, percentiles, ClinVar, counts
# ---------------------------------------------------------------------------
PCT_EDGES = [0, 50, 75, 90, 95, 99, 100]
PCT_LAB = ["0–50", "50–75", "75–90", "90–95", "95–99", "99–100"]
RANK_TO_ZOO = {"scallionML": ML_NAME, "scallionML_single_fit": ML_SINGLE, "rank_mean": "rank_mean", "AM": "single:AM"}


def overview():
    """Cross-fitted over all genes; the production model on ClinVar missense variants in genes without a
    Scallion score."""
    rng = np.random.default_rng(SEED)
    params = model_params(ML_SINGLE)
    df, folds, o = load_cv()
    fold_genes = df.groupby("fold").gene_symbol.nunique()
    stats = {
        "train_variants": len(df), "train_genes": df.gene_symbol.nunique(),
        "train_informative": int(df.hq.sum()), "train_informative_genes": df[df.hq].gene_symbol.nunique(),
        "train_multi_trait_genes": int(df.groupby("gene_symbol").multi_trait.first().sum()),
        "n_folds": len(folds), "fold_genes": [int(v) for v in fold_genes],
        "fold_informative": [int(v) for v in df.groupby("fold").hq.sum()],
        "n_predictors": len(FEATURES), "params": params,
        "feature_missing_pct": (df[FEATURES].isna().mean() * 100).round(1).rename(NAMES).to_dict(),
    }

    # cross-fitted, all genes
    no_cv = [f for f in FEATURES if f not in CLINVAR_TRAINED]
    specs = {"scallionML": (ML_NAME, FEATURES),
             "scallionML_single_fit": (ML_SINGLE, FEATURES),             # one of the five fits (random_state 0)
             "scallionML_no_clinvar_trained": (ML_NAME, no_cv),
             "rank_mean": ("rank_mean", FEATURES)}
    specs.update({f: (f"single:{f}", FEATURES) for f in FEATURES})
    P = pd.DataFrame({name: cv_predict(df, folds, o, model, feats) for name, (model, feats) in specs.items()})

    hq = df.hq.to_numpy()
    g = df.gene_symbol[hq].to_numpy()
    y = df[SCORE][hq].to_numpy()
    Ph = P[hq].to_numpy()
    yw = demean(y, g)
    Pw = np.column_stack([demean(Ph[:, j], g) for j in range(Ph.shape[1])])
    rho_within = spearman_cols(Pw, yw)
    rho_pooled = spearman_cols(Ph, y)
    per_gene = pd.DataFrame({"g": g, "y": y, **{c: Ph[:, j] for j, c in enumerate(P.columns)}})
    big = per_gene.groupby("g").filter(lambda d: len(d) >= MIN_GENE_N)
    med = {c: big.groupby("g").apply(lambda d: d[c].corr(d.y, method="spearman")).median() for c in P.columns}

    groups = pd.Series(np.arange(len(g))).groupby(g).indices
    keys = np.array(list(groups))
    boots = np.empty((N_BOOT, Pw.shape[1]))
    boot_idx = []
    for b in range(N_BOOT):
        idx = np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])
        boot_idx.append(idx)
        boots[b] = spearman_cols(Pw[idx], yw[idx])
    j_ml = list(P.columns).index("scallionML")
    diff = boots[:, [j_ml]] - boots
    rank = pd.DataFrame({
        "model": P.columns, "name": [NAMES.get(c, c) for c in P.columns],
        "rho_within": rho_within, "ci_low": np.percentile(boots, 2.5, 0), "ci_high": np.percentile(boots, 97.5, 0),
        "rho_pooled": rho_pooled, "median_per_gene_rho": [med[c] for c in P.columns],
        "scallionML_minus_this": rho_within[j_ml] - rho_within,
        "diff_ci_low": np.percentile(diff, 2.5, 0), "diff_ci_high": np.percentile(diff, 97.5, 0),
    })
    # the same, over the random fold assignments (the models of train.py --fold-noise)
    ar = assignment_range()["within"]
    zoo = rank.model.map(RANK_TO_ZOO)
    for c in ("assign_min", "assign_max"):
        rank[c] = zoo.map(ar[c]).to_numpy()
    rank["assign_scallionML_minus_this_min"] = zoo.map(-ar.assign_diff_max).to_numpy()
    rank["assign_scallionML_minus_this_max"] = zoo.map(-ar.assign_diff_min).to_numpy()
    rank["assign_n_scallionML_better"] = zoo.map(ar.n_assignments - ar.assign_n_better).to_numpy()
    rank.loc[rank.model == "scallionML", ["assign_scallionML_minus_this_min", "assign_scallionML_minus_this_max",
                                          "assign_n_scallionML_better"]] = np.nan
    rank = rank.sort_values("rho_within", ascending=False)
    write_tsv(rank, "crossfit_ranking.tsv", index=False, float_format="%.4f")
    print(rank.round(3).to_string(index=False))
    stats["genes_with_30_informative"] = int(big.g.nunique())
    stats["n_fold_assignments"] = int(ar.n_assignments.iloc[0])

    # Scallion score by percentile of the prediction (cross-fitted, informative variants), same resamples
    rows = []
    lof = (y > PLOF_LIKE).astype(float)
    for scheme in ("global", "per_gene"):
        for c in ("scallionML", "AM", "rank_mean"):
            s = pd.Series(Ph[:, list(P.columns).index(c)])
            pct = (s.rank(pct=True) if scheme == "global" else s.groupby(g).rank(pct=True)).to_numpy() * 100
            b = np.clip(np.searchsorted(PCT_EDGES, pct, side="left") - 1, 0, len(PCT_LAB) - 1)
            bm = np.empty((N_BOOT, len(PCT_LAB), 2))
            for i, idx in enumerate(boot_idx):
                n = np.bincount(b[idx], minlength=len(PCT_LAB))
                with np.errstate(invalid="ignore", divide="ignore"):
                    bm[i, :, 0] = np.bincount(b[idx], y[idx], len(PCT_LAB)) / n
                    bm[i, :, 1] = np.bincount(b[idx], lof[idx], len(PCT_LAB)) / n * 100
            for k, lab in enumerate(PCT_LAB):
                m = b == k
                rows.append({"percentile": scheme, "model": c, "bin": lab, "n": int(m.sum()),
                             "n_lof_like": int(lof[m].sum()),
                             "mean_score": y[m].mean(), "mean_ci_low": np.nanpercentile(bm[:, k, 0], 2.5),
                             "mean_ci_high": np.nanpercentile(bm[:, k, 0], 97.5),
                             "pct_lof_like": lof[m].mean() * 100, "pct_ci_low": np.nanpercentile(bm[:, k, 1], 2.5),
                             "pct_ci_high": np.nanpercentile(bm[:, k, 1], 97.5)})
    byp = pd.DataFrame(rows)
    write_tsv(byp, "crossfit_by_percentile.tsv", index=False, float_format="%.4f")
    print(byp.round(3).to_string(index=False))
    stats["informative_lof_like"] = int((y > PLOF_LIKE).sum())
    stats["informative_lof_like_pct"] = round(float((y > PLOF_LIKE).mean() * 100), 2)
    stats["informative_mean_score"] = round(float(y.mean()), 4)

    # ClinVar missense variants in genes without a Scallion score
    prod = load_model()
    stats["production_model"] = {"seeds": len(prod.estimators_),
                                 "trees_per_fit": [int(m.n_iter_) for m in prod.estimators_]}
    p_all = prod.predict(df[FEATURES])
    stats["production_prediction"] = {k: round(float(v), 4) for k, v in
                                      zip(["median", "p99", "max"], [np.median(p_all), np.percentile(p_all, 99), p_all.max()])}
    stats["training_score"] = {"median": round(float(df[SCORE].median()), 4), "mean": round(float(df[SCORE].mean()), 4),
                               "n_lof_like": int((df[SCORE] > PLOF_LIKE).sum()),
                               "pct_lof_like": round(float((df[SCORE] > PLOF_LIKE).mean() * 100), 2)}
    cv = load_clinvar_eval()
    cv = cv[~cv.ensg.isin(set(df.ensembl_id))].reset_index(drop=True)
    S = {"scallionML": prod.predict(cv[FEATURES]),
         "scallionML_no_clinvar_trained": build(ML_NAME, len(no_cv), **params).fit(
             df[no_cv], df[SCORE].to_numpy()).predict(cv[no_cv]),
         "rank_mean": build("rank_mean", len(FEATURES)).fit(df[FEATURES], None).predict(cv[FEATURES])}
    S.update({f: cv[f].to_numpy() for f in FEATURES})
    yc = cv.y.to_numpy()
    cg = pd.Series(np.arange(len(cv))).groupby(cv.gene.to_numpy()).indices
    ck = np.array(list(cg))
    cboot = [np.concatenate([cg[k] for k in rng.choice(ck, len(ck))]) for _ in range(200)]
    crow = []
    for name, s in S.items():
        ok = np.isfinite(s)
        bs = [auroc(yc[i][ok[i]], s[i][ok[i]]) for i in cboot]
        crow.append({"model": name, "name": NAMES.get(name, name), "n": int(ok.sum()),
                     "coverage_pct": ok.mean() * 100, "auroc": auroc(yc[ok], s[ok]),
                     "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5),
                     # scallionML on the variants this score covers, so the comparison is like for like
                     "scallionML_same_variants": auroc(yc[ok], S["scallionML"][ok]),
                     "scallionML_no_clinvar_trained_same_variants": auroc(yc[ok], S["scallionML_no_clinvar_trained"][ok])})
    ctab = pd.DataFrame(crow).sort_values("auroc", ascending=False)
    write_tsv(ctab, "clinvar_unscored_genes.tsv", index=False, float_format="%.4f")
    print(ctab.round(4).to_string(index=False))
    stats.update({"clinvar_variants": len(cv), "clinvar_genes": int(cv.gene.nunique()),
                  "clinvar_plp": int(yc.sum()), "clinvar_blb": int((1 - yc).sum())})

    # how many missense variants have a prediction (Genebass, one row per variant and gene)
    gb = pd.read_csv(get_processed_path("genebass_vsm"), sep="\t", usecols=["ensg"])
    stats["genebass_missense_variants"] = len(gb)
    stats["genebass_genes"] = int(gb.ensg.nunique())

    write_json(stats, "overview_stats.json")
    print(json.dumps(stats, indent=1))


# ---------------------------------------------------------------------------
# ED Fig 2 (a, c, d, e): why the model is monotone
# ---------------------------------------------------------------------------
MONO_MODELS = {"free_xgb": "Unconstrained", ML_NAME: "Monotone (scallionML)"}


def decompose(d, cols, rng):
    """d: informative variants with gene g, score y and prediction columns. Point estimates and gene-bootstrap
    draws of the pooled, between-gene (gene means) and within-gene (gene means removed) Spearman correlations."""
    gm = d.groupby("g")[["y"] + cols].mean()
    w = d[["y"] + cols] - d.groupby("g")[["y"] + cols].transform("mean")
    est = {c: {"pooled": rho(d[c], d.y), "between": rho(gm[c], gm.y), "within": rho(w[c], w.y)} for c in cols}
    idx = pd.Series(np.arange(len(d))).groupby(d.g.to_numpy()).indices
    keys = np.array(list(idx))
    pos = {k: i for i, k in enumerate(gm.index)}
    D, W, G = d[["y"] + cols].to_numpy(), w.to_numpy(), gm.to_numpy()
    draws = {c: {k: [] for k in ("pooled", "between", "within")} for c in cols}
    for _ in range(N_BOOT):
        ks = rng.choice(keys, len(keys))
        ii = np.concatenate([idx[k] for k in ks])
        gi = [pos[k] for k in ks]
        for j, c in enumerate(cols, start=1):
            draws[c]["pooled"].append(rho(D[ii, j], D[ii, 0]))
            draws[c]["within"].append(rho(W[ii, j], W[ii, 0]))
            draws[c]["between"].append(rho(G[gi, j], G[gi, 0]))
    return est, {c: {k: np.array(v) for k, v in dd.items()} for c, dd in draws.items()}, len(d), d.g.nunique()


def monotone():
    rng = np.random.default_rng(SEED)
    df, folds, o = load_cv()
    stats = {"genes": df.gene_symbol.nunique(), "informative": int(df.hq.sum()),
             "free_xgb_params": model_params("free_xgb"), "mono_hgb_params": model_params(ML_SINGLE)}

    # each predictor, within and between genes (all genes, informative variants)
    hq = df[df.hq]
    rows = []
    for f in FEATURES:
        d = pd.DataFrame({"g": hq.gene_symbol.to_numpy(), "y": hq[SCORE].to_numpy(), f: hq[f].to_numpy()}).dropna()
        est, dr, n, ng = decompose(d, [f], rng)
        r = {"predictor": f, "name": NAMES[f], "n_variants": n, "n_genes": ng}
        for k in ("within", "between"):
            r[k] = est[f][k]
            r[f"{k}_ci_low"], r[f"{k}_ci_high"] = np.percentile(dr[f][k], [2.5, 97.5])
        # share of the predictor's variance that lies between genes
        r["between_gene_r2"] = 1 - (d[f] - d.groupby("g")[f].transform("mean")).var() / d[f].var()
        rows.append(r)
    pw = pd.DataFrame(rows).sort_values("between")
    write_tsv(pw, "monotone_predictor_within_between.tsv", index=False, float_format="%.4f")
    print(pw.round(3).to_string(index=False))

    gm = hq.groupby("gene_symbol")[[SCORE] + FEATURES].mean()
    gm.insert(0, "n_informative", hq.groupby("gene_symbol").size())
    write_tsv(gm, "monotone_gene_means.tsv", float_format="%.5f")

    # partial dependence of both models, fitted to all genes (scallionML: the five fits of the production model,
    # same settings and seeds)
    fitted = {m: build(m, len(FEATURES), **model_params(m)).fit(df[FEATURES], df[SCORE].to_numpy())
              for m in MONO_MODELS}
    X = df[FEATURES].sample(20000, random_state=0)
    rows = []
    for f in FEATURES:
        grid = np.nanquantile(df[f], np.linspace(0.02, 0.98, 25))
        for q, v in zip(np.linspace(2, 98, 25), grid):
            Xg = X.copy()
            Xg[f] = v
            rows.append({"predictor": f, "name": NAMES[f], "quantile_pct": q, "value": v,
                         **{m: fitted[m].predict(Xg).mean() for m in MONO_MODELS}})
    pdp = pd.DataFrame(rows)
    write_tsv(pdp, "monotone_partial_dependence.tsv", index=False, float_format="%.5f")
    chg = pdp.groupby("name").agg(free_low_to_high=("free_xgb", lambda s: s.iloc[-1] - s.iloc[0]),
                                  mono_low_to_high=(ML_NAME, lambda s: s.iloc[-1] - s.iloc[0]))
    print(chg.sort_values("free_low_to_high").round(4).to_string())
    stats["partial_dependence_low_to_high"] = chg.round(4).to_dict("index")

    # pooled / between / within, cross-fitted over all genes
    rows = []
    sets = {"cross-fitted": (df, {m: cv_predict(df, folds, o, m) for m in MONO_MODELS})}
    for sname, (d0, preds) in sets.items():
        m_ = d0.hq.to_numpy()
        d = pd.DataFrame({"g": d0.gene_symbol.to_numpy()[m_], "y": d0[SCORE].to_numpy()[m_],
                          **{m: p[m_] for m, p in preds.items()}})
        est, dr, n, ng = decompose(d, list(MONO_MODELS), rng)
        for k in ("pooled", "between", "within"):
            for m in MONO_MODELS:
                lo, hi = np.percentile(dr[m][k], [2.5, 97.5])
                rows.append({"set": sname, "component": k, "model": m, "label": MONO_MODELS[m], "n_variants": n,
                             "n_genes": ng, "rho": est[m][k], "ci_low": lo, "ci_high": hi})
            dlt = dr["free_xgb"][k] - dr[ML_NAME][k]
            rows.append({"set": sname, "component": k, "model": "free_xgb_minus_" + ML_NAME, "label": "difference",
                         "n_variants": n, "n_genes": ng, "rho": est["free_xgb"][k] - est[ML_NAME][k],
                         "ci_low": np.percentile(dlt, 2.5), "ci_high": np.percentile(dlt, 97.5)})
    dec = pd.DataFrame(rows)
    write_tsv(dec, "monotone_decomposition.tsv", index=False, float_format="%.4f")
    print(dec.round(3).to_string(index=False))
    write_json(stats, "monotone_stats.json")


# ---------------------------------------------------------------------------
# ED Fig 2b: gene constraint and the negative between-gene correlations
# ---------------------------------------------------------------------------
FIVE = ["mpc", "MisFit_S", "gpn_msa", "popEVE", "phylop"]
AC_BINS, AC_LABELS = [0, 1.5, 5.5, 20, 1e9], ["1", "2-5", "6-20", ">20"]


def sp(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(rankdata(a[m]), rankdata(b[m]))[0, 1])


def partial(y, x, Z):
    """Spearman correlation of y and x after regression of the ranks of both on the ranks of the columns of Z."""
    m = np.isfinite(np.column_stack([y, x, Z])).all(axis=1)
    Zr = np.column_stack([np.ones(m.sum())] + [rankdata(Z[m, j]) for j in range(Z.shape[1])])
    res = lambda a: rankdata(a[m]) - Zr @ np.linalg.lstsq(Zr, rankdata(a[m]), rcond=None)[0]
    return float(np.corrcoef(res(y), res(x))[0, 1])


def boot(gm, fn, rng):
    est = fn(gm)
    dr = pd.DataFrame([fn(gm.iloc[rng.integers(0, len(gm), len(gm))]) for _ in range(N_BOOT)])
    return est, dr.quantile(0.025), dr.quantile(0.975)


def gene_means(d, loeuf):
    gm = d.groupby("gene_symbol")[["eb", "unif", "ml", "ml_lof", "logsp", "logAC"] + FEATURES].mean()
    return gm.join(loeuf, how="inner")


def constraint():
    """LOEUF: gnomAD v4.1, lof.oe_ci.upper of the MANE Select transcript, matched by Ensembl gene ID (the rule
    of the Scallion gene summary). No model is fitted."""
    rng = np.random.default_rng(SEED)
    con = pd.read_csv(GNOMAD_CONSTRAINT, sep="\t", usecols=["gene_id", "mane_select", "lof.oe_ci.upper"],
                      low_memory=False)
    con = con[con.mane_select.astype(str).str.lower() == "true"].drop_duplicates("gene_id")
    con = con.set_index("gene_id")["lof.oe_ci.upper"].rename("loeuf").dropna()

    df = load_training_table()
    # classes in ascending delta (anti first): argmax takes the first of tied likelihoods
    lp = df[LOGPDF_COLS[::-1]].to_numpy()
    p = np.exp(lp - lp.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    D = np.array(DELTA)[::-1]
    df["eb"] = df[SCORE]
    df["unif"] = p @ D                                   # posterior mean under a uniform prior
    df["ml"] = D[lp.argmax(axis=1)]                      # maximum-likelihood delta
    df["ml_lof"] = df.ml >= 0.5
    df["lof"] = df.eb > PLOF_LIKE
    df["logsp"] = np.log10(df.lr_spread.clip(lower=1e-3))
    df["logAC"] = np.log10(df.mean_AC)
    g2l = df.drop_duplicates("gene_symbol").set_index("gene_symbol").ensg.map(con).rename("loeuf").dropna()
    hq = df[df.hq]
    gm = gene_means(hq, g2l)
    stats = {"genes_informative": int(hq.gene_symbol.nunique()), "genes_with_loeuf": int(len(gm)),
             "informative_variants_in_genes_with_loeuf": int(hq.gene_symbol.isin(gm.index).sum()), "n_boot": N_BOOT}

    # each predictor: gene mean against LOEUF, between-gene raw and adjusted for LOEUF
    def per_pred(g):
        o, y, L = {}, g.eb.to_numpy(), g[["loeuf"]].to_numpy()
        for f in FEATURES:
            x = g[f].to_numpy()
            o[f, "rho_loeuf"] = sp(x, L[:, 0])
            o[f, "between"] = sp(y, x)
            o[f, "between_adj_loeuf"] = partial(y, x, L)
            o[f, "change"] = o[f, "between_adj_loeuf"] - o[f, "between"]
            o[f, "between_adj_information"] = partial(y, x, g[["logsp"]].to_numpy())
        return pd.Series(o)
    est, lo, hi = boot(gm, per_pred, rng)
    t = pd.concat({"": est.unstack(), "_ci_low": lo.unstack(), "_ci_high": hi.unstack()}, axis=1)
    t.columns = [c + s for s, c in t.columns]
    t = t[[c + s for c in ["rho_loeuf", "between", "between_adj_loeuf", "change", "between_adj_information"]
           for s in ["", "_ci_low", "_ci_high"]]]
    t.insert(0, "n_genes", [int(gm[f].notna().sum()) for f in t.index])
    t.insert(0, "name", [NAMES[f] for f in t.index])
    t = t.sort_values("between").rename_axis("predictor")
    write_tsv(t, "monotone_constraint_adjustment.tsv", float_format="%.4f")
    print(t.round(2).to_string())

    # mean Scallion score against LOEUF
    def vs_loeuf(g):
        o, L = {}, g.loeuf.to_numpy()
        for s, nm in [("eb", "scallion"), ("unif", "uniform_prior_mean"), ("ml", "max_likelihood_delta"),
                      ("ml_lof", "share_max_likelihood_lof_like")]:
            y = g[s].to_numpy()
            o[nm] = sp(y, L)
            o[nm + "|information"] = partial(y, L, g[["logsp"]].to_numpy())
            o[nm + "|information,allele_count"] = partial(y, L, g[["logsp", "logAC"]].to_numpy())
        return pd.Series(o)
    est, lo, hi = boot(gm, vs_loeuf, rng)
    stats["gene_mean_vs_loeuf"] = {k: {"rho": round(est[k], 4), "ci_low": round(lo[k], 4), "ci_high": round(hi[k], 4)}
                                   for k in est.index}

    # checks under which the negative sign of the five predictors is not resolved
    def five(g, col):
        return pd.Series({f: sp(g[col].to_numpy(), g[f].to_numpy()) for f in FIVE})
    checks = {"informative, Scallion score": (gm, "eb"), "informative, uniform-prior mean": (gm, "unif"),
              "log-likelihood difference >= 5": (gene_means(hq[hq.lr_spread >= 5], g2l), "eb"),
              "singletons (genes with >= 10)": (gene_means(hq[hq.mean_AC <= 1.5].groupby("gene_symbol").filter(
                  lambda x: len(x) >= 10), g2l), "eb"),
              "allele count > 20 (genes with >= 10)": (gene_means(hq[hq.mean_AC > 20].groupby("gene_symbol").filter(
                  lambda x: len(x) >= 10), g2l), "eb")}
    stats["five_predictors_between_gene"] = {}
    for nm, (g, col) in checks.items():
        est, lo, hi = boot(g, lambda x: five(x, col), rng)
        stats["five_predictors_between_gene"][nm] = {"n_genes": int(len(g)), **{
            NAMES[f]: {"rho": round(est[f], 4), "ci_low": round(lo[f], 4), "ci_high": round(hi[f], 4)} for f in FIVE}}

    # LoF-like share by third of LOEUF and allele count (variants pooled; genes resampled)
    d = hq.join(g2l, on="gene_symbol").dropna(subset=["loeuf"]).copy()
    cut = gm.loeuf.quantile([1 / 3, 2 / 3]).to_numpy()
    d["third"] = np.select([d.loeuf <= cut[0], d.loeuf <= cut[1]], ["constrained", "middle"], "tolerant")
    d["ac"] = pd.cut(d.mean_AC, AC_BINS, labels=AC_LABELS)
    share = lambda x: x.pivot_table(index="third", columns="ac", values="lof", aggfunc="mean", observed=True)
    s0 = share(d)
    idx = d.groupby("gene_symbol").indices
    keys = np.array(list(idx))
    tr = pd.DataFrame([(lambda s: s[">20"] - s["1"])(share(d.iloc[np.concatenate([idx[k] for k in rng.choice(keys, len(keys))])]))
                       for _ in range(N_BOOT)])
    stats["lof_like_share_by_loeuf_third_and_allele_count"] = {
        "loeuf_cut_points": [round(c, 3) for c in cut], "share": s0.round(4).to_dict("index"),
        "n_variants": d.pivot_table(index="third", columns="ac", values="lof", aggfunc="size", observed=True).to_dict("index"),
        "share_ac_gt20_minus_singletons": {k: {"diff": round(s0.loc[k, ">20"] - s0.loc[k, "1"], 4),
                                               "ci_low": round(tr[k].quantile(0.025), 4),
                                               "ci_high": round(tr[k].quantile(0.975), 4)} for k in s0.index}}
    write_json(stats, "monotone_constraint_stats.json")
    print(json.dumps(stats, indent=1))


# ---------------------------------------------------------------------------
# ED Fig 3 and ED Fig 4 (a, b): model comparison, contribution of each predictor
# ---------------------------------------------------------------------------
N_PERM, N_SEED = 100, 30
BENCH_MODELS = {                                  # zoo name -> label, family
    ML_NAME: ("scallionML (mean of five monotone fits, scikit-learn)", "monotone trees"),
    "mono_hgb": ("Monotone, scikit-learn, one fit", "monotone trees"),
    "mono_lgbm": ("Monotone, LightGBM", "monotone trees"),
    "mono_xgb": ("Monotone, XGBoost", "monotone trees"),
    "mono_gam": ("Monotone, additive", "monotone trees"),
    "pos_linear": ("Non-negative linear", "linear"),
    "rank_mean": ("Mean rank, 16 predictors", "untrained"),
    "single:AM": ("AlphaMissense alone", "untrained"),
    "free_xgb": ("Unconstrained, XGBoost", "unconstrained"),
}
COMP = ("pooled", "between", "within")


class Scorer:
    """Pooled, between-gene and within-gene Spearman of prediction columns with the Scallion score over the
    informative variants of a set of genes, with gene-bootstrap draws."""

    def __init__(self, d):
        hq = d.hq.to_numpy()
        self.hq = hq
        self.g = d.gene_symbol.to_numpy()[hq]
        self.y = d[SCORE].to_numpy()[hq]
        self.codes, self.genes = pd.factorize(self.g)
        self.n_genes, self.n = len(self.genes), int(hq.sum())
        self.idx = [np.flatnonzero(self.codes == k) for k in range(self.n_genes)]
        self.size = np.bincount(self.codes)

    def _parts(self, P):
        """P: predictions for all rows of the set (n_rows x k)."""
        A = np.column_stack([self.y, P[self.hq]])
        M = np.vstack([np.bincount(self.codes, A[:, j]) / self.size for j in range(A.shape[1])]).T
        return A, M, A - M[self.codes]

    def point(self, P):
        A, M, W = self._parts(P)
        return {"pooled": spearman_cols(A[:, 1:], A[:, 0]), "between": spearman_cols(M[:, 1:], M[:, 0]),
                "within": spearman_cols(W[:, 1:], W[:, 0])}

    def boot(self, P, rng, comps=COMP):
        A, M, W = self._parts(P)
        out = {c: [] for c in comps}
        for _ in range(N_BOOT):
            ks = rng.integers(0, self.n_genes, self.n_genes)
            ii = np.concatenate([self.idx[k] for k in ks])
            if "pooled" in comps:
                out["pooled"].append(spearman_cols(A[ii, 1:], A[ii, 0]))
            if "between" in comps:
                out["between"].append(spearman_cols(M[ks, 1:], M[ks, 0]))
            if "within" in comps:
                out["within"].append(spearman_cols(W[ii, 1:], W[ii, 0]))
        return {c: np.array(v) for c, v in out.items()}

    def median_per_gene(self, P, min_n=MIN_GENE_N):
        A = np.column_stack([self.y, P[self.hq]])
        res = []
        for j in range(1, A.shape[1]):
            r = [spearman_cols(A[i, j:j + 1], A[i, 0])[0] for i in self.idx if len(i) >= min_n]
            res.append(np.nanmedian(r))
        return np.array(res)


def ci(v):
    return np.percentile(v, [2.5, 97.5], axis=0)


def benchmark():
    """Every model cross-fitted over all genes on the same folds; the random fold assignments of
    train.py --fold-noise give the range of each correlation over other folds."""
    rng = np.random.default_rng(SEED)
    df, folds, o = load_cv()
    y = df[SCORE].to_numpy()
    params = model_params(ML_NAME)
    stats = {}

    # model comparison
    names = list(BENCH_MODELS)
    P = np.column_stack([cv_predict(df, folds, o, m) for m in names])
    ar = assignment_range()
    rows = []
    sc = Scorer(df)
    est, dr, med = sc.point(P), sc.boot(P, rng), sc.median_per_gene(P)
    j0 = names.index(ML_NAME)
    for c in COMP:
        lo, hi = ci(dr[c])
        dlo, dhi = ci(dr[c] - dr[c][:, [j0]])
        a = ar.get(c, pd.DataFrame()).reindex(names)
        for j, m in enumerate(names):
            rows.append({"set": "cross-fitted", "component": c, "model": m, "label": BENCH_MODELS[m][0],
                         "family": BENCH_MODELS[m][1], "n_variants": sc.n, "n_genes": sc.n_genes,
                         "rho": est[c][j], "ci_low": lo[j], "ci_high": hi[j],
                         "diff_from_scallionML": est[c][j] - est[c][j0], "diff_ci_low": dlo[j], "diff_ci_high": dhi[j],
                         "median_per_gene_rho": med[j] if c == "within" else np.nan,
                         **{k: a.loc[m, k] if k in a else np.nan for k in
                            ("assign_min", "assign_mean", "assign_max", "assign_diff_min", "assign_diff_max",
                             "assign_n_better", "n_assignments")}})
    bm = pd.DataFrame(rows)
    write_tsv(bm, "benchmark_models.tsv", index=False, float_format="%.4f")
    print(bm[bm.component != "pooled"].drop(columns=["family", "n_variants"]).round(3).to_string(index=False))

    # the settings tried by the search on the current table (train.py --search); scallionML keeps its fixed setting
    with open_file(get_scallionml_cv_path("search_trials")) as f:
        tr = pd.read_csv(f, sep="\t")
    tr = tr[tr.model.isin(names)].copy()
    tr["selected"] = tr[SELECTION_METRIC] == tr.groupby("model")[SELECTION_METRIC].transform("max")
    tr.loc[tr.model == ML_SINGLE, "selected"] = False
    write_tsv(tr.rename(columns={"rho_hq": "rho_pooled", "rho_hq_within": "rho_within", "rho_hq_between": "rho_between",
                                 "wg_rho_hq": "median_per_gene_rho"})[
        ["model", "trial", "rho_within", "rho_pooled", "rho_between", "median_per_gene_rho", "selected", "params"]],
        "benchmark_hyperparameter_trials.tsv", index=False, float_format="%.4f")
    for c in ("rho_hq_within", "rho_hq"):
        stats[f"trials_{c}_range"] = {m: [round(float(t[c].min()), 4), round(float(t[c].max()), 4), len(t)]
                                      for m, t in tr.groupby("model")}

    # contribution of each predictor (cross-fitted: each fold scored by the model fitted without it)
    fold_models = [build(ML_NAME, len(FEATURES), **params).fit(df.iloc[tr_][FEATURES], y[tr_]) for tr_, _ in folds]

    def predict_cv(X):
        p = np.empty(len(X))
        for (_, te), m in zip(folds, fold_models):
            p[te] = m.predict(X.iloc[te])
        return p

    base = predict_cv(df[FEATURES])
    assert np.allclose(base, o.scallionML.to_numpy())
    b = sc.point(base[:, None])
    stats["crossfit_base"] = {c: float(b[c][0]) for c in COMP}

    rows = []
    for f in FEATURES:
        P = np.empty((len(df), N_PERM))
        X = df[FEATURES].copy()
        v = df[f].to_numpy()
        j = FEATURES.index(f)
        for k in range(N_PERM):
            for _, te in folds:                   # permuted within the fold its model scores
                X.iloc[te, j] = rng.permutation(v[te])
            P[:, k] = predict_cv(X)
        e = sc.point(P)
        r = {"predictor": f, "name": NAMES[f], "missing_pct": 100 * np.isnan(v).mean()}
        for c in COMP:
            drop = b[c][0] - e[c]
            r[f"drop_{c}"] = drop.mean()
            r[f"drop_{c}_low"], r[f"drop_{c}_high"] = np.percentile(drop, [2.5, 97.5])
        rows.append(r)
    perm = pd.DataFrame(rows).sort_values("drop_within", ascending=False)
    write_tsv(perm, "importance_permutation.tsv", index=False, float_format="%.5f")
    print(perm.round(4).to_string(index=False))

    # leave one predictor out and refit; paired gene bootstrap of the change
    cols = [base]
    for f in FEATURES:
        cols.append(cv_predict(df, folds, o, ML_NAME, [x for x in FEATURES if x != f]))
        print(f"  without {f} done", flush=True)
    P = np.column_stack(cols)
    e, dr = sc.point(P), sc.boot(P, rng, comps=("within", "pooled"))
    rows = []
    for j, f in enumerate(FEATURES, start=1):
        r = {"predictor": f, "name": NAMES[f]}
        for c in ("within", "pooled"):
            d = dr[c][:, 0] - dr[c][:, j]
            r[f"loss_{c}"] = e[c][0] - e[c][j]
            r[f"loss_{c}_low"], r[f"loss_{c}_high"] = np.percentile(d, [2.5, 97.5])
        rows.append(r)
    loo = pd.DataFrame(rows).sort_values("loss_within", ascending=False)
    write_tsv(loo, "importance_leave_one_out.tsv", index=False, float_format="%.5f")
    print(loo.round(4).to_string(index=False))

    # refit noise: single fits with seeds 0-29 and the means of five of them; seeds 0-4 are the model,
    # the other five groups show how much a mean of five still moves
    def single_cv(s):
        p = np.empty(len(df))
        for tr_, te in folds:
            p[te] = HistGradientBoostingRegressor(monotonic_cst=[1] * len(FEATURES), random_state=s, **params).fit(
                df.iloc[tr_][FEATURES], y[tr_]).predict(df.iloc[te][FEATURES])
        return p
    Ps = np.column_stack([single_cv(s) for s in range(N_SEED)])
    assert np.allclose(Ps[:, :5].mean(1), base)
    Pm = np.column_stack([Ps[:, k:k + 5].mean(1) for k in range(0, N_SEED, 5)])
    es, em = sc.point(Ps), sc.point(Pm)
    seed = pd.concat([
        pd.DataFrame({"kind": "single_fit", "seeds": [str(s) for s in range(N_SEED)], "within": es["within"],
                      "pooled": es["pooled"], "between": es["between"]}),
        pd.DataFrame({"kind": ["model"] + ["mean_of_five"] * (N_SEED // 5 - 1),
                      "seeds": [f"{k}-{k + 4}" for k in range(0, N_SEED, 5)], "within": em["within"],
                      "pooled": em["pooled"], "between": em["between"]})], ignore_index=True)
    seed["within_minus_model"] = seed.within - b["within"][0]
    write_tsv(seed, "importance_seed.tsv", index=False, float_format="%.5f")
    print(seed.round(4).to_string(index=False))
    for kind in ("single_fit", "mean_of_five"):
        t = seed[seed.kind == kind]
        stats[f"seed_within_range_{kind}"] = [float(t.within.min()), float(t.within.max())]
        stats[f"seed_within_diff_range_{kind}"] = [float(t.within_minus_model.min()), float(t.within_minus_model.max())]
        stats[f"seed_within_sd_{kind}"] = float(t.within.std(ddof=1))
    # how far two fits are apart, variant by variant: within-gene percentile of the prediction, cross-fitted
    pct = lambda v: pd.Series(v).groupby(df.gene_symbol.to_numpy()).rank(pct=True).to_numpy()
    d1 = np.abs(pct(Ps[:, 0]) - pct(Ps[:, 1]))
    d5 = np.abs(pct(Pm[:, 0]) - pct(Pm[:, 1]))
    stats["crossfit_share_moved_over_0.05_in_gene_percentile"] = {"two_single_fits": float((d1 > 0.05).mean()),
                                                                  "two_means_of_five": float((d5 > 0.05).mean())}

    # correlation between predictors (within genes), to read the permutation result against
    hq = df[df.hq]
    Wf = hq[FEATURES] - hq.groupby("gene_symbol")[FEATURES].transform("mean")
    cm = Wf.corr(method="spearman")
    write_tsv(cm.rename(index=NAMES, columns=NAMES), "importance_predictor_correlation.tsv", float_format="%.3f")
    off = cm.where(~np.eye(len(cm), dtype=bool))
    stats["predictor_within_gene_correlation"] = {"median": float(np.nanmedian(off.to_numpy())),
                                                  "min": float(np.nanmin(off.to_numpy())),
                                                  "max": float(np.nanmax(off.to_numpy()))}
    write_json(stats, "benchmark_importance_stats.json")


# ---------------------------------------------------------------------------
# text: cross-fitted within-gene correlation by allele count and by strength of evidence
# ---------------------------------------------------------------------------
PRECISION_MODELS = {"scallionML": ML_NAME, "AM": "single:AM", "rank_mean": "rank_mean"}
AC_EDGES, AC_LAB = [0, 1.5, 5.5, 10.5, 50, np.inf], ["1", "2–5", "6–10", "11–50", ">50"]
LR_EDGES, LR_LAB = [1, 2, 4, 8, np.inf], ["1–2", "2–4", "4–8", ">8"]


def stratum_rows(d, rng):
    """Within-gene Spearman of each prediction with the Scallion score in one stratum, gene bootstrap."""
    d = d.reset_index(drop=True)
    g = d.gene_symbol.to_numpy()
    yw = demean(d[SCORE].to_numpy(), g)
    W = {m: demean(d[m].to_numpy(), g) for m in PRECISION_MODELS}
    groups = pd.Series(np.arange(len(d))).groupby(g).indices
    keys = np.array(list(groups))
    boots = np.empty((N_BOOT, len(PRECISION_MODELS)))
    for b in range(N_BOOT):
        idx = np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])
        boots[b] = [rho(W[m][idx], yw[idx]) for m in PRECISION_MODELS]
    lo, hi = np.percentile(boots, [2.5, 97.5], 0)
    return [{"model": m, "name": NAMES.get(m, m), "n_variants": len(d), "n_genes": len(keys),
             "rho_within": rho(W[m], yw), "ci_low": lo[j], "ci_high": hi[j]} for j, m in enumerate(PRECISION_MODELS)]


def precision():
    """The correlation is computed within each stratum, after subtracting the gene mean within the stratum.
    The lr_spread split partly selects on the score, so the allele-count split is the cleaner one."""
    rng = np.random.default_rng(SEED)
    df, folds, o = load_cv()                      # all genes, cross-fitted
    for name, model in PRECISION_MODELS.items():
        df[name] = cv_predict(df, folds, o, model)
    df["ac_bin"] = pd.cut(df.mean_AC, AC_EDGES, labels=AC_LAB)
    df["lr_bin"] = pd.cut(df.lr_spread, LR_EDGES, labels=LR_LAB, include_lowest=True)

    hq = df[df.hq]
    out = []
    for vset, d, by, col in [("all", df, "allele_count", "ac_bin"),
                             ("informative", hq, "allele_count", "ac_bin"),
                             ("informative", hq, "lr_spread", "lr_bin")]:
        for rows, lab in [(stratum_rows(d, rng), "all")] + [(stratum_rows(x, rng), k)
                                                            for k, x in d.groupby(col, observed=True)]:
            out += [{"variant_set": vset, "stratum_by": by, "stratum": lab, **r} for r in rows]
    out = pd.DataFrame(out).drop_duplicates(["variant_set", "stratum", "model"], keep="first")
    write_tsv(out, "crossfit_by_precision.tsv", index=False, float_format="%.4f")
    print(out.round(3).to_string(index=False))
    print(f"median mean allele count: all {df.mean_AC.median():.1f}, informative {hq.mean_AC.median():.1f}")


TABLES = {"overview": overview, "monotone": monotone, "constraint": constraint, "benchmark": benchmark,
          "precision": precision}


def main(args):
    for name in TABLES:
        if getattr(args, name):
            print(f"\n===== {name} =====", flush=True)
            TABLES[name]()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tables of the scallionML section.")
    parser.add_argument("--overview", action="store_true",
                        help="Fig 4: cross-fitted ranking, percentiles, ClinVar, counts")
    parser.add_argument("--monotone", action="store_true",
                        help="ED Fig 2 a, c, d, e and ED Fig 4c: within and between genes, partial dependence")
    parser.add_argument("--constraint", action="store_true", help="ED Fig 2b: gene constraint (under a minute)")
    parser.add_argument("--benchmark", action="store_true",
                        help="ED Fig 3 and ED Fig 4 a, b: model comparison, contribution of each predictor")
    parser.add_argument("--precision", action="store_true", help="Text: cross-fitted correlation by allele count")
    main(parser.parse_args())
