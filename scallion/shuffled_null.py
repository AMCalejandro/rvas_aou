import argparse
import itertools
import json
import os
import sys
import types
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

from scallion.build_tables import fetch_run
from utils.io import ensure_parent_dir, open_file
from utils.resources import HQ_LR_SPREAD, LOGPDF_COLS, SCALLION_RUN, get_scallion_null_path
from utils.scallion import DELTA, load_annotated, load_eb_prior, posterior

MAX_ENUM_TRAITS = 5          # enumerate all derangements up to this many traits (44 at 5)
N_SAMPLED = 100              # random derangements per gene above that
GRID = np.round(np.linspace(0.1, 0.95, 35), 4)                 # the curve of Fig. 1d
UPPER = np.unique(np.concatenate([GRID, [0.25, 0.5, 0.75]]))    # score > t
LOWER = np.array([-0.25, -0.5, -0.75])                          # score < t
TEXT_T = (0.25, 0.5, 0.75)
N_BOOT, N_NULL_DRAWS = 5000, 10000
LOGPDF_TOL = 2e-3            # the likelihoods of the run are stored to 5 significant figures


def production_scorer():
    """Import compute_scallion_scores without Hail (it is only used inside the pipeline functions)."""
    for name in ("hail", "hailtop", "hailtop.batch"):
        sys.modules.setdefault(name, types.ModuleType(name))
    from scallion.run_scallion import compute_scallion_scores
    return compute_scallion_scores


def derangements(n_traits, seed):
    """All derangements for small n, else N_SAMPLED distinct random ones (seeded per gene)."""
    if n_traits <= MAX_ENUM_TRAITS:
        return [np.array(p) for p in itertools.permutations(range(n_traits))
                if all(i != j for i, j in enumerate(p))]
    rng, seen = np.random.default_rng(seed), set()
    while len(seen) < N_SAMPLED:
        p = rng.permutation(n_traits)
        if not np.any(p == np.arange(n_traits)):
            seen.add(tuple(p))
    return [np.array(p) for p in sorted(seen)]


def load_gene(gene, inputs_dir):
    """The arrays process_gene builds, in the same (sorted-key) order."""
    rd = lambda name: pd.read_csv(os.path.join(inputs_dir, f"{gene}_{name}.tsv"), sep="\t",
                                  dtype={"key": str, "i_key": str, "j_key": str})
    mis, plof, cor = rd("missense"), rd("plof").sort_values("key"), rd("pcor")
    P = cor.pivot_table(index="i_key", columns="j_key", values="entry", fill_value=0)
    beta = mis.pivot(index="markerID", columns="key", values="BETA").astype(float)
    se = mis.pivot(index="markerID", columns="key", values="SE").astype(float)
    assert list(plof.key) == list(beta.columns) == list(se.columns) == list(P.index) == list(P.columns), \
        f"{gene}: trait order differs between pLoF, missense and correlation tables"
    return plof.BETA_meta.to_numpy(), plof.SE_meta.to_numpy(), P, beta, se


def score(lp, prior):
    """(Scallion score, informative flag) from the five log-likelihoods, with the fixed EB prior."""
    return posterior(lp, prior) @ DELTA, (lp.max(1) - lp.min(1)) >= HQ_LR_SPREAD


def count_rows(gene, perm, s, hq):
    rows = []
    for name, m in (("all", np.ones(len(s), bool)), ("informative", hq)):
        for t in UPPER:
            rows.append((gene, perm, name, "gt", t, int((s[m] > t).sum()), int(m.sum())))
        for t in LOWER:
            rows.append((gene, perm, name, "lt", t, int((s[m] < t).sum()), int(m.sum())))
    return rows


def run_gene(args):
    gene, final, inputs_dir, prior = args                # final: markerID-indexed likelihoods of the run
    scorer = production_scorer()
    beta_lof, se_lof, P, mb, ms = load_gene(gene, inputs_dir)
    kw = dict(gene=gene, P=P, missense_betas=mb, missense_ses=ms, mask_missing=True, min_traits=1,
              rel_ridge=1e-6)

    obs = scorer(beta_lof=beta_lof, se_lof=se_lof, **kw).set_index("markerID")
    keep = obs.index.intersection(final.index)           # the variants of the manuscript table
    diff = np.abs(obs.loc[keep, LOGPDF_COLS].to_numpy() - final.loc[keep, LOGPDF_COLS].to_numpy())
    scale = np.maximum(1.0, np.abs(final.loc[keep, LOGPDF_COLS].to_numpy()))
    val = {"gene": gene, "n_traits": len(beta_lof), "n_variants_final": len(final), "n_variants_matched": len(keep),
           "max_rel_logpdf_diff": float(np.nanmax(diff / scale)) if len(keep) else np.nan}
    val["reproduces_final_run"] = bool(len(keep) == len(final) and val["max_rel_logpdf_diff"] < LOGPDF_TOL)

    perms = derangements(len(beta_lof), zlib.crc32(gene.encode()))
    val["n_permutations"] = len(perms)
    rows = count_rows(gene, -1, *score(final.loc[keep, LOGPDF_COLS].to_numpy(), prior))           # -1 = observed
    for k, p in enumerate(perms):
        d = scorer(beta_lof=beta_lof[p], se_lof=se_lof[p], **kw).set_index("markerID").loc[keep, LOGPDF_COLS]
        d = d.dropna()
        rows += count_rows(gene, k, *score(d.to_numpy(), prior))
    return val, rows


def permute(analysis_name, n_proc):
    inputs_dir = fetch_run(analysis_name)["inputs"]
    ensure_parent_dir(get_scallion_null_path("counts"))
    prior = load_eb_prior()
    df = load_annotated(columns=["markerID", "gene_symbol"] + LOGPDF_COLS)
    have = sorted(f[:-len("_plof.tsv")] for f in os.listdir(inputs_dir) if f.endswith("_plof.tsv"))
    # a gene enters the null when at least two of its traits have a reference pLoF effect
    n_ref = {g: int(pd.read_csv(os.path.join(inputs_dir, f"{g}_plof.tsv"), sep="\t").BETA_meta.notna().sum()) for g in have}
    have = [g for g in have if n_ref[g] >= 2]
    jobs = [(g, d.set_index("markerID")[LOGPDF_COLS], inputs_dir, prior) for g, d in df[df.gene_symbol.isin(have)].groupby("gene_symbol")]
    print(f"{len(jobs)} genes with exported inputs")
    with Pool(n_proc) as pool:
        res = pool.map(run_gene, jobs, chunksize=1)
    val = pd.DataFrame([v for v, _ in res]).sort_values("gene")
    val.to_csv(get_scallion_null_path("validation"), sep="\t", index=False)
    counts = pd.DataFrame([r for _, rows in res for r in rows],
                          columns=["gene", "perm", "set", "side", "threshold", "n_pass", "n"])
    counts.to_parquet(get_scallion_null_path("counts"), index=False)
    print(val.reproduces_final_run.value_counts().to_string())


# ------------------------------------------------------------------------------------------------
# statistics
# ------------------------------------------------------------------------------------------------
def gene_tables(c):
    """Per gene: observed pass count, mean null pass count over permutations, variant count."""
    o = c[c.perm < 0].set_index("gene")
    n = c[c.perm >= 0].groupby("gene").agg(n_pass=("n_pass", "mean"), n=("n", "mean"))
    genes = o.index.intersection(n.index)
    return o.loc[genes, "n_pass"].to_numpy(float), o.loc[genes, "n"].to_numpy(float), \
        n.loc[genes, "n_pass"].to_numpy(float), n.loc[genes, "n"].to_numpy(float), genes


def summarize(c, rng):
    """Pooled exceedance ratio, gene-bootstrap CI, and a permutation P value for one threshold."""
    op, on, npass, nn, genes = gene_tables(c)
    ratio = lambda i: (op[i].sum() / on[i].sum()) / (npass[i].sum() / nn[i].sum())
    idx = rng.integers(0, len(genes), (N_BOOT, len(genes)))
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = np.array([ratio(i) for i in idx])
    boot = boot[np.isfinite(boot)]
    # null distribution of the pooled count: one permutation drawn per gene, N_NULL_DRAWS times
    per_gene = [g.n_pass.to_numpy() for _, g in c[(c.perm >= 0) & c.gene.isin(genes)].groupby("gene")]
    draws = sum(a[rng.integers(0, len(a), N_NULL_DRAWS)] for a in per_gene)
    obs_rate, null_rate = op / on, npass / nn
    return {
        "n_genes": len(genes), "n_genes_one_permutation": sum(len(a) == 1 for a in per_gene), "n_variants": int(on.sum()),
        "observed_n": int(op.sum()), "null_mean_n": round(float(npass.sum()), 1),
        "observed_pct": op.sum() / on.sum() * 100, "null_pct": npass.sum() / nn.sum() * 100,
        "ratio": ratio(np.arange(len(genes))),
        "ratio_ci_low": np.percentile(boot, 2.5), "ratio_ci_high": np.percentile(boot, 97.5),
        "null_draw_max_n": int(draws.max()),
        # undefined when no gene has more than one permutation (two-trait genes: the null is one number)
        "p_perm": (1 + int((draws >= op.sum()).sum())) / (N_NULL_DRAWS + 1) if max(map(len, per_gene)) > 1 else np.nan,
        "genes_observed_above_null": int((obs_rate > null_rate).sum()),
        "genes_observed_below_null": int((obs_rate < null_rate).sum()),
    }


def stats():
    counts = pd.read_parquet(get_scallion_null_path("counts"))
    val = pd.read_csv(get_scallion_null_path("validation"), sep="\t")
    good = val[val.reproduces_final_run]
    counts = counts[counts.gene.isin(good.gene)]
    n_traits = good.set_index("gene").n_traits
    strata = {"all": n_traits.index, "2 traits": n_traits.index[n_traits == 2],
              "3-5 traits": n_traits.index[(n_traits >= 3) & (n_traits <= 5)],
              ">5 traits": n_traits.index[n_traits > 5]}
    rng = np.random.default_rng(0)
    rows = []
    for (vset, side, t), c in counts.groupby(["set", "side", "threshold"]):
        for stratum, genes in strata.items():
            if stratum != "all" and (t not in TEXT_T and side == "gt"):
                continue
            rows.append({"set": vset, "side": side, "threshold": t, "stratum": stratum,
                         **summarize(c[c.gene.isin(genes)], rng)})
    out = pd.DataFrame(rows)
    out.to_csv(get_scallion_null_path("by_threshold"), sep="\t", index=False, float_format="%.5g")

    main = out[(out.set == "all") & (out.stratum == "all")].set_index(["side", "threshold"])
    js = {"genes_with_inputs": int(len(val)), "genes_reproducing_final_run": int(len(good)),
          "genes_excluded": sorted(set(val.gene) - set(good.gene)),
          "null_variants": int(main.n_variants.iloc[0]),
          "permutations_per_gene_median": float(good.n_permutations.median()),
          "permutations_total": int(good.n_permutations.sum()),
          "genes_by_traits": {k: int(len(v)) for k, v in strata.items()}}
    for t in TEXT_T:
        r = main.loc[("gt", t)]
        js[f"gt_{t}"] = {k: (round(float(r[k]), 3) if k != "p_perm" else float(r[k])) for k in
                         ("observed_pct", "null_pct", "ratio", "ratio_ci_low", "ratio_ci_high", "p_perm")}
        js[f"gt_{t}"].update({k: int(r[k]) for k in ("genes_observed_above_null", "genes_observed_below_null")})
    r = main.loc[("lt", -0.25)]
    js["lt_-0.25"] = {k: (round(float(r[k]), 3) if k != "p_perm" else float(r[k])) for k in
                      ("observed_pct", "null_pct", "ratio", "ratio_ci_low", "ratio_ci_high", "p_perm")}
    with open_file(get_scallion_null_path("stats"), "w") as f:
        json.dump(js, f, indent=1)
    print(json.dumps(js, indent=1))
    print(out[(out.set == "all") & out.threshold.isin(TEXT_T + (-0.25,))].to_string(index=False))


def main(args):
    if args.run:
        permute(args.analysis_name, args.processes)
    if args.stats:
        stats()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Shuffled-trait null of the Scallion score.")
    parser.add_argument("--run", action="store_true", help="Score every permutation and save the counts")
    parser.add_argument("--stats", action="store_true", help="Statistics from the saved counts")
    parser.add_argument("--analysis-name", type=str, default=SCALLION_RUN,
                        help="Name of the scoring run (scallion/runs/{analysis-name}/)")
    parser.add_argument("--processes", type=int, default=max(1, os.cpu_count() - 2))
    main(parser.parse_args())
