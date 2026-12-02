# scallionML

A model that predicts the Scallion score (`scallion_mean_eb`) of any missense variant from 16 variant
effect predictors, so that variants outside the Scallion genes get a LoF-likeness score.

| | |
|---|---|
| target | the Scallion score, 291,210 missense variants in 816 genes, all variants, unweighted |
| inputs | AlphaMissense, ESM-1b, ESM-1v, EVE, popEVE, CPT-1, GPN-MSA, MisFit-D, MisFit-S, CADD, phyloP, SIFT, PolyPhen-2, gMVP, M-CAP, MPC (PAI3D not used; allele count is not an input) |
| model | mean of five `HistGradientBoostingRegressor` fits (`random_state` 0 to 4), each non-decreasing in every predictor; zoo name `mono_hgb5`, one fit `mono_hgb` |
| settings | fixed, `SCALLIONML_PARAMS` in `utils/resources.py` (learning rate 0.05, 800 iterations, 7 leaves, 100 variants per leaf, L2 10) |
| evaluation | cross-fitted over all 816 genes: 5 folds by md5 of the gene symbol (154/167/174/155/166 genes), every gene scored by fits that did not see it. The main metric is the within-gene correlation, the order a burden weight uses |

All data are read from and written to `{ROOT}/scallionML/` (see `utils/resources.py`).
Run every step from the repository root. Commands as run: `cli/scallionML.sh`.

## Steps

| step | command | needs | writes |
|---|---|---|---|
| 1. training table | `python -m scallionML.train --build-table` | scallion step 3 | `inputs/training_table.parquet` (with the fold of each gene) |
| 2. model search | `python -m scallionML.train --search` | step 1 | `cv/search_*`: the settings of the competitors (55 min) |
| 2b. fold noise | `python -m scallionML.train --fold-noise` | step 2 | `cv/fold_noise.tsv`: md5 folds and 20 random fold assignments (80 min) |
| 3. model | `python -m scallionML.train --fit` | step 1 | `cv/oof_predictions.parquet`, `model/` (1 min) |
| 4. predictions | `python -m scallionML.predict --genebass --all-missense` | step 3 | `predictions/` |
| 5. burden weights | `python -m scallionML.calibrate` | step 4 (`--genebass`) | `predictions/genebass_weights.tsv.gz`, `genebass_scallionML_predictions.tsv.gz` |
| 6. tables | `python -m scallionML.build_tables --overview --monotone --constraint --benchmark --precision` | steps 2, 2b, 3 | `results/tables/` (65 min, `--benchmark` 2 h 15 min) |
| 7. figures | `python -m scallionML.figures` | step 6 | `results/figures/` |

Every step skips outputs that exist unless `--overwrite` is given (the tables and figures are always
written). Steps 1 to 6 need memory and cores (the VM); step 7 runs anywhere. Fit with scikit-learn 1.8.0 and
LightGBM 4.6.0 (pinned in `pixi.toml`): a 1.8.0 pickle does not load under 1.9.0, and other versions can
change the fits.

## Choices

- **Folds.** `gene_fold()` (`utils/scallionml.py`): md5 of the gene symbol modulo 5, the same folds as the
  cross-fitted Genebass scores and calibrated weights (`predict.py`, `calibrate.py`). They depend only on the symbol,
  not on the machine or on the other genes of the table. Every evaluation table uses them; `random_folds()` gives the
  20 random assignments of `--fold-noise` (genes sorted, permuted with seed 0 to 19, modulo 5).
- **Settings.** The settings of scallionML are fixed (`SCALLIONML_PARAMS`). They are one of the 12 settings of
  `mono_hgb` drawn by `--search`: the one with the highest pooled correlation, and within genes 0.0006 below the best
  (the 12 span 0.002). The choice among them is within the noise of the fold assignment: over the 20 assignments the
  setting with the highest within-gene correlation is +0.0003 within genes and an alternative with twice the learning
  rate and half the iterations -0.0004 (`cv/fold_noise.tsv`).
- **Competitors.** `--search` draws 12 settings of each other tuned model (seeded) and keeps, per model, the one with
  the highest out-of-fold within-gene correlation (`SELECTION_METRIC`), written to `cv/search_best_params.json`;
  `model_params()` reads it. These settings are selected on the same folds they are evaluated on, which favours the
  competitors and is conservative for the comparison with scallionML.
- **Model type.** Mean of five `HistGradientBoostingRegressor` fits. The monotone tree models are not distinguished
  by the data: LightGBM and XGBoost are 0.0005 and 0.0007 above it within genes over the 20 assignments (16 of 20
  each), below it pooled and per gene.

## Files

| file | content |
|---|---|
| `train.py` | training table with the folds; search of the competitors' settings; out-of-fold predictions and production fit; fold noise |
| `predict.py` | Genebass missense variants (production, and cross-fitted: every gene scored by fits that left out its fold, md5 of the symbol); every missense variant of the predictor table, with within-gene percentiles |
| `calibrate.py` | burden weights: within-gene percentile, calibrated weight (exome-wide percentile mapped to the mean delta of the Scallion variants, isotonic, fitted without the gene's fold), shuffled controls |
| `build_tables.py` | one function per flag, the tables behind the figures |
| `figures.py` | one function per figure, selected with `--figures` |
| `utils/scallionml.py` | models, folds, correlations, cross-fitting, loaders |

## Figures

| name (`--figures`) | function | tables (`build_tables.py` flag) |
|---|---|---|
| `fig4` | `fig4_overview` | `overview_stats.json`, `crossfit_ranking.tsv`, `clinvar_unscored_genes.tsv`, `crossfit_by_percentile.tsv` (`--overview`) |
| `ext_fig2` | `ext_fig2_monotone` | `monotone_*.tsv` (`--monotone`), `monotone_constraint_*` (`--constraint`) |
| `ext_fig3` | `ext_fig3_model_comparison` | `benchmark_models.tsv`, `benchmark_hyperparameter_trials.tsv` (`--benchmark`), `cv/fold_noise.tsv` |
| `ext_fig4` | `ext_fig4_predictor_contribution` | `importance_*.tsv` (`--benchmark`), `monotone_partial_dependence.tsv` |

`crossfit_by_precision.tsv` (`--precision`) is behind a sentence of the text, no figure.

## Inputs from outside this section

| file | from |
|---|---|
| `scallion/tables/scallion_w_vsm_scallion_eb_dedup.tsv.gz`, `scallion_concatenated_qc.tsv` | scallion step 3 |
| `scallion/gene_table/scallion_gene_table.tsv` (gene aliases, for the cross-fit folds) | scallion step 1 |
| `processed/genebass_w_vsm.tsv.gz`, `processed/clinvar_w_vsm.tsv.gz` | `process_data/merge_with_vsms.py` |

Read in place: gnomAD v4.1 constraint (`--constraint`), the predictor table `VSM_PARQUET` (`--all-missense`).

## Not ported

From the old workspace (`scripts/scallionML/`, `supervisor/`); none is cited in the text (dropped 2026-12-01):
- the design grid (`cv.py design`: targets, training rows, single/multi-trait genes, feature ablations);
- the likelihood-trained prior (`prior_lik.py`);
- ClinVar AUROC with at least two review stars;
- the separate metrics of the cross-fitted Genebass scores (`supervisor/scallion_v2/02_crossfit.py`).
