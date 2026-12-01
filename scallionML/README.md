# scallionML

A model that predicts the Scallion score (`scallion_mean_eb`) of any missense variant from 16 variant
effect predictors, so that variants outside the Scallion genes get a LoF-likeness score.

| | |
|---|---|
| target | the Scallion score, 291,210 missense variants in 816 genes, all variants, unweighted |
| inputs | AlphaMissense, ESM-1b, ESM-1v, EVE, popEVE, CPT-1, GPN-MSA, MisFit-D, MisFit-S, CADD, phyloP, SIFT, PolyPhen-2, gMVP, M-CAP, MPC (PAI3D not used; allele count is not an input) |
| model | mean of five `HistGradientBoostingRegressor` fits (`random_state` 0 to 4), each non-decreasing in every predictor; zoo name `mono_hgb5`, one fit `mono_hgb` |
| settings | selected by `train.py --search`: highest within-gene correlation in cross-validation (`cv/search_best_params.json`) |
| evaluation | split by gene: 652 development genes (5-fold CV grouped by gene), 164 held-out genes; selection on within-gene ranking, the order a burden weight uses |

All data are read from and written to `{ROOT}/scallionML/` (see `utils/resources.py`).
Run every step from the repository root. Commands as run: `cli/scallionML.sh`.

## Steps

| step | command | needs | writes |
|---|---|---|---|
| 1. training table | `python -m scallionML.train --build-table` | scallion step 3 | `inputs/training_table.parquet`, `inputs/gene_split.tsv` |
| 2. model search | `python -m scallionML.train --search` | step 1 | `cv/`, with the selected settings (hours) |
| 2b. fold noise | `python -m scallionML.train --fold-noise` | step 2 | `cv/fold_noise.tsv` (30 min) |
| 3. model | `python -m scallionML.train --fit` | step 2 | `model/` |
| 4. predictions | `python -m scallionML.predict --genebass --all-missense` | step 3 | `predictions/` |
| 5. burden weights | `python -m scallionML.calibrate` | step 4 (`--genebass`) | `predictions/genebass_weights.tsv.gz`, `genebass_scallionML_predictions.tsv.gz` |
| 6. tables | `python -m scallionML.build_tables --overview --monotone --constraint --benchmark --precision` | steps 2, 3 | `results/tables/` |
| 7. figures | `python -m scallionML.figures` | step 6 | `results/figures/` |

Every step skips outputs that exist unless `--overwrite` is given (the tables and figures are always
written). Steps 1 to 6 need memory and cores (the VM); step 7 runs anywhere. Fit with scikit-learn 1.8.0 and
LightGBM 4.6.0 (pinned in `pixi.toml`): a 1.8.0 pickle does not load under 1.9.0, and other versions can
change the fits.

## Choices

Everything below is computed by the code from the Scallion table; nothing is copied from an earlier run.

- **Gene split.** `gene_split()` (`utils/scallionml.py`) draws 20% of the genes of the Scallion table, stratified by
  single- or multi-trait (at least two traits used), with seed 20261028.
- **Cross-validation folds.** `group_folds()`: 5 folds of the development genes balanced by variant count, the
  algorithm of scikit-learn's `GroupKFold` (largest gene first, into the lightest fold), with genes of equal size
  ordered by symbol. `GroupKFold` itself breaks those ties with an unstable sort, so its folds differ between CPUs;
  these do not.
- **Settings.** `--search` draws 12 settings of each tuned model (seeded) and keeps, per model, the one with the
  highest out-of-fold within-gene correlation (`SELECTION_METRIC` in `utils/resources.py`), written to
  `cv/search_best_params.json`; every later step reads it (`model_params()`). The model type is fixed (mean of five
  `HistGradientBoostingRegressor` fits): the monotone tree models are not distinguished by the data.
  `--fold-noise` compares scallionML with the other candidates over 20 random fold assignments.

## Files

| file | content |
|---|---|
| `train.py` | training table and gene split; model search; held-out evaluation and production fit |
| `predict.py` | Genebass missense variants (production, and cross-fitted: every gene scored by fits that left out its fold, md5 of the symbol); every missense variant of the predictor table, with within-gene percentiles |
| `calibrate.py` | burden weights: within-gene percentile, calibrated weight (exome-wide percentile mapped to the mean delta of the Scallion variants, isotonic, fitted without the gene's fold), shuffled controls |
| `build_tables.py` | one function per flag, the tables behind the figures |
| `figures.py` | one function per figure, selected with `--figures` |
| `utils/scallionml.py` | models, gene split, correlations, cross-validation, loaders |

## Figures

| name (`--figures`) | function | tables (`build_tables.py` flag) |
|---|---|---|
| `fig4` | `fig4_overview` | `overview_stats.json`, `heldout_ranking.tsv`, `clinvar_unscored_genes.tsv`, `heldout_by_percentile.tsv` (`--overview`) |
| `ext_fig2` | `ext_fig2_monotone` | `monotone_*.tsv` (`--monotone`), `monotone_constraint_*` (`--constraint`) |
| `ext_fig3` | `ext_fig3_model_comparison` | `benchmark_models.tsv`, `benchmark_hyperparameter_trials.tsv` (`--benchmark`) |
| `ext_fig4` | `ext_fig4_predictor_contribution` | `importance_*.tsv` (`--benchmark`), `monotone_partial_dependence.tsv` |

`heldout_by_precision.tsv` (`--precision`) is behind a sentence of the text, no figure.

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
- the July model and the July-versus-current comparison (`supervisor/scallion_v2`);
- the held-out metrics of the cross-fitted Genebass scores (`supervisor/scallion_v2/02_crossfit.py`).
