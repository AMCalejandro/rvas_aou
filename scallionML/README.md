# scallionML

A model that predicts the Scallion score (`scallion_mean_eb`) of any missense variant from 16 variant
effect predictors, so that variants outside the Scallion genes get a LoF-likeness score.

| | |
|---|---|
| target | the Scallion score, 291,210 missense variants in 816 genes, all variants, unweighted |
| inputs | AlphaMissense, ESM-1b, ESM-1v, EVE, popEVE, CPT-1, GPN-MSA, MisFit-D, MisFit-S, CADD, phyloP, SIFT, PolyPhen-2, gMVP, M-CAP, MPC (PAI3D not used; allele count is not an input) |
| model | the tuned model family that wins the two-stage model selection below, at its stage 1 setting, one fit (`random_state` 0); read from `cv/selected_model.json` |
| evaluation | cross-fitted over all 816 genes: 5 folds by md5 of the gene symbol (154/167/174/155/166 genes), every gene scored by fits that did not see it. The main metric is the within-gene correlation, the order a burden weight uses |

All data are read from and written to `{ROOT}/scallionML/` (see `utils/resources.py`).
Run every step from the repository root. Commands as run: `cli/scallionML.sh`.

## Model selection

- **Candidates.** The tuned model families of `TUNABLE` (`utils/scallionml.py`): `mono_gam` (additive, no
  interactions), `mono_hgb` (scikit-learn), `mono_lgbm` (LightGBM), `mono_xgb` (XGBoost), each non-decreasing in every
  predictor, and `free_xgb` (XGBoost without constraints). Monotonicity is a design requirement: `free_xgb` is reported
  as a comparison and is never selected (`SELECTABLE`).
- **Stage 1** (`train.py --search`). 12 random settings of each family (one generator, seed 0, drawn in the order of
  the models), one fit per setting on the md5 gene folds; per family, the setting with the highest out-of-fold
  within-gene correlation (`SELECTION_METRIC`) is kept (`cv/search_best_params.json`, read by `model_params()`). The
  same search scores the untuned baselines (each predictor alone, the mean rank, non-negative linear).
- **Stage 2** (UK Biobank burden). Each family at its stage 1 setting, one fit with seed 0, is scored on Genebass
  (cross-fitted, `predict.py --genebass --model <family>`), calibrated, weighted and burden-tested identically, each
  under its own root `{ROOT}/scallionML/candidates/<family>/` (`get_scallionml_candidate_root()`, used as
  `RVAS_AOU_ROOT` for `calibrate.py`, `weighted_burden/weights.py` and `burden.py`).
  `weighted_burden/build_tables.py --model-selection` compares them on the same gene-trait tests. Winner: the
  monotone family with the highest signal of the exome-wide weight (`__gc`) relative to AlphaMissense, quantitative
  traits, nominal stratum, all genes. Because the burden selects, the gain is estimated on held-out genes: 2,000
  random 50/50 gene splits, the family picked on one half, its signal measured on the other.
- **Winner.** `train.py --select` writes the winner and its setting to `cv/selected_model.json`
  (`{"model": family, "params": {...}}`, read by `selected_model()`); that model is scallionML. `--fit`, the predictions
  and the tables build it, whatever its library.

## Steps

| step | command | needs | writes |
|---|---|---|---|
| 1. training table | `python -m scallionML.train --build-table` | scallion step 3 | `inputs/training_table.parquet` (with the fold of each gene) |
| 2. stage 1 | `python -m scallionML.train --search` | step 1 | `cv/search_trials.tsv`, `cv/search_summary.tsv`, `cv/search_best_params.json` (55 min) |
| 3. candidates | `python -m scallionML.predict --genebass --model <family>` for each of `TUNABLE`, then under `RVAS_AOU_ROOT={ROOT}/scallionML/candidates/<family>`: `scallionML.calibrate`, `weighted_burden.weights`, `burden.py` | step 2 | `candidates/<family>/` |
| 4. stage 2 | `python -m weighted_burden.build_tables --model-selection` | step 3 | `weighted_burden/model_selection/` |
| 5. selection | `python -m scallionML.train --select` | step 4 | `cv/selected_model.json` |
| 6. model | `python -m scallionML.train --fit` | step 5 | `cv/oof_predictions.parquet`, `model/` |
| 7. predictions | `python -m scallionML.predict --genebass --all-missense` | step 6 | `predictions/` |
| 8. burden weights | `python -m scallionML.calibrate` | step 7 (`--genebass`) | `predictions/genebass_weights.tsv.gz`, `genebass_scallionML_predictions.tsv.gz` |
| 9. tables | `python -m scallionML.build_tables --overview --monotone --constraint --benchmark --precision` | steps 2, 6 | `results/tables/` |
| 10. figures | `python -m scallionML.figures` | step 9 | `results/figures/` |

Every step skips outputs that exist unless `--overwrite` is given (the tables and figures are always written).
Steps 1 to 9 need memory and cores (the VM); step 10 runs anywhere. A candidate root holds copies of the inputs its
steps read (`scallionML/inputs/training_table.parquet`, `scallion/gene_table/scallion_gene_table.tsv`,
`processed/clinvar_w_vsm.tsv.gz`); `predict.py --model` reads its inputs from `ROOT`. `predict.py --genebass` writes
`predictions/genebass_model.json` (model, setting, seed, library) next to the Genebass scores; stage 2 reads it from
each candidate root, `--select` checks it against `cv/search_best_params.json`, and an existing set of scores of
another model stops `predict.py` until `--overwrite`. Fit with scikit-learn 1.8.0,
LightGBM 4.6.0 and XGBoost 3.2.0 (pinned in `pixi.toml`): `model/model.pkl` is the library's own estimator saved
with joblib (`metadata.json` names the library and its version), and other versions can change the fits or fail to
load it.

## Choices

- **Folds.** `gene_fold()` (`utils/scallionml.py`): md5 of the gene symbol modulo 5, the same folds as the
  cross-fitted Genebass scores and calibrated weights (`predict.py`, `calibrate.py`). They depend only on the symbol,
  not on the machine or on the other genes of the table. Every evaluation table uses them.
- **One fit.** Every candidate, and scallionML, is one fit with `random_state` 0 at its stage 1 setting.

## Files

| file | content |
|---|---|
| `train.py` | training table with the folds; stage 1 search; selection of the stage 2 winner; out-of-fold predictions and production fit of scallionML |
| `predict.py` | Genebass missense variants (production, and cross-fitted: every gene scored by fits that left out its fold, md5 of the symbol), of scallionML or of a stage 2 candidate; every missense variant of the predictor table, with within-gene percentiles |
| `calibrate.py` | burden weights: within-gene percentile, calibrated weight (exome-wide percentile mapped to the mean delta of the Scallion variants, isotonic, fitted without the gene's fold), shuffled controls |
| `build_tables.py` | one function per flag, the tables behind the figures |
| `figures.py` | one function per figure, selected with `--figures` |
| `utils/scallionml.py` | models and candidates, folds, correlations, cross-fitting, loaders (`selected_model()`, `load_model()`) |

## Figures

| name (`--figures`) | function | tables (`build_tables.py` flag) |
|---|---|---|
| `fig3` | `fig3_scallionml` | `overview_stats.json`, `crossfit_ranking.tsv`, `crossfit_by_percentile.tsv` (`--overview`) |
| `ext_fig5` | `ext_fig5_monotone` | `monotone_*.tsv` (`--monotone`), `monotone_constraint_*` (`--constraint`) |
| `ext_fig6` | `ext_fig6_models_predictors` | `benchmark_models.tsv` (stage 1 table), `importance_permutation.tsv` (`--benchmark`) |
| `ext_fig7` | `ext_fig7_clinvar_other_genes` | `clinvar_unscored_genes.tsv` (`--overview`) |
| `supp_fig1` | `supp_fig1_settings` | `benchmark_models.tsv`, `benchmark_hyperparameter_trials.tsv` (`--benchmark`) |
| `supp_fig2` | `supp_fig2_refits_partial_dependence` | `importance_*.tsv` (`--benchmark`), `monotone_partial_dependence.tsv` |

`crossfit_by_precision.tsv` (`--precision`) is behind a sentence of the text, no figure. `monotone_decomposition.tsv`
(`--monotone`) holds the differences quoted in the legend of Extended Data Fig. 6b; the panel plots `benchmark_models.tsv`.

## Inputs from outside this section

| file | from |
|---|---|
| `scallion/tables/scallion_w_vsm_scallion_eb_dedup.tsv.gz`, `scallion_concatenated_qc.tsv` | scallion step 3 |
| `scallion/gene_table/scallion_gene_table.tsv` (gene aliases, for the cross-fit folds) | scallion step 1 |
| `processed/genebass_w_vsm.tsv.gz`, `processed/clinvar_w_vsm.tsv.gz` | `process_data/merge_with_vsms.py` |
| `weighted_burden/model_selection/model_selection.tsv` (stage 2) | `weighted_burden/build_tables.py --model-selection` |

Read in place: gnomAD v4.1 constraint (`--constraint`), the predictor table `VSM_PARQUET` (`--all-missense`).
