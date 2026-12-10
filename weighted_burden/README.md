# Weighted burden

Missense burden tests in Genebass (public summary statistics) weighted by scallionML, AlphaMissense and the
mean rank of 16 predictors, compared on gene–trait pairs by the signed burden signal (z / sqrt(lambda) x sign
of the pLoF burden effect, mean over pairs then genes, 2,000 gene resamples).

All data are read from and written to `{ROOT}/weighted_burden/` (see `utils/resources.py`).
Run every step from the repository root. Commands as run: `cli/weighted_burden.sh`.

## Steps

| step | command | where | writes |
|---|---|---|---|
| 1. weights | `python -m weighted_burden.weights` | VM | `weights/` |
| 2. burden | `hailctl dataproc submit <cluster> weighted_burden/burden.py --pyfiles <zip> --quantitative --binary --genebass-genes` | Dataproc | `burden/` |
| 3. tables | `python -m weighted_burden.build_tables --quantitative --binary --threshold --steep --raw --supplementary` | VM | `results/tables/` |
| stage 2 of the model selection | `python -m weighted_burden.build_tables --model-selection` | VM | `model_selection/` |
| 4. figures | `python -m weighted_burden.figures` | anywhere | `results/figures/` |

Steps 1 and 2 skip outputs that exist unless `--overwrite` is given. The `--pyfiles` zip needs an empty
`utils/__init__.py` (`make_pyfiles` in `cli/weighted_burden.sh`). One burden run per trait type carries every
weight column; `build_tables.py` has one function per analysis, each with its own weights and seed.

## Model selection, stage 2

The candidates of the scallionML model selection (`scallionML/README.md`) are run through steps 1 and 2 under their
own roots, `{ROOT}/scallionML/candidates/<family>/` as `RVAS_AOU_ROOT`, from their Genebass scores
(`scallionML.predict --genebass --model <family>`) and `scallionML.calibrate`. `--model-selection` reads the
`scallionML__gc` and `scallionML__pg` burden results of each root and the AlphaMissense and mean-rank weights, the
tests and the pLoF results of the first monotone candidate's root (these weights do not depend on the model), on
the tests where every column has a z, both trait types, nominal and reference strata. It stops when a root lacks
`scallionML/predictions/genebass_model.json` of its own family, holds other tests, or has other AlphaMissense z
(beyond the residual-variance noise of separate runs, `SEL_Z_TOL`). The winner is `pick_winner()`
(`utils/scallionml.py`), used by the table, the splits and `scallionML.train --select`:

| file (`model_selection/`) | content |
|---|---|
| `pergene_signal_{quantitative,binary}.tsv.gz` | per-gene signal of every candidate and reference weight |
| `contrasts.tsv` | each candidate against AlphaMissense, the mean rank and the winner, all genes, 2,000 gene resamples |
| `heldout_summary.tsv`, `heldout_splits.tsv.gz` | 2,000 random 50/50 gene splits: the monotone family with the highest squared signal ratio against AlphaMissense on one half, its ratio measured on the other |
| `model_selection.tsv` | one row per candidate under the rule (quantitative, nominal, `__gc`, all genes): signal, squared ratio against AlphaMissense with its interval, share of held-out picks, `winner`; read by `scallionML.train --select` |

`free_xgb` is in the contrasts only; the winner is a monotone family.

## Files

| file | content |
|---|---|
| `weights.py` | steep weights and threshold masks from the cross-fitted scores; the raw AlphaMissense score as a weight |
| `burden.py` | Hail: quantitative z, binary sums, Genebass gene burden results |
| `build_tables.py` | one function per flag |
| `figures.py` | one function per figure, selected with `--figures` |

## Figures and tables

| name (`--figures`) | function | tables (`build_tables.py` flag) |
|---|---|---|
| `fig4` | `fig4_weighted_burden` | `--quantitative`, `--threshold`, `--steep`, `--raw`; `model_selection/` |
| `ext_fig8` | `ext_fig8_controls` | `--quantitative` |
| `ext_fig9` | `ext_fig9_steep_weights` | `--steep` |
| `supp_fig3` | `supp_fig3_binary_traits` | `--binary` |

Supplementary Tables 1–2: `threshold_*` (`--threshold`); 3: `supplementary_table3*` (`--supplementary`);
4: `steep_*` (`--steep`).

## Inputs from outside this section

| file | from |
|---|---|
| `scallionML/predictions/` (cross-fitted scores, weights, calibration curves) | scallionML steps 7, 8 |
| `scallionML/candidates/<family>/` (stage 2 burden runs) | scallionML step 3 |
| `scallionML/inputs/training_table.parquet` | scallionML step 1 |
| `scallion/gene_table/scallion_gene_table.tsv` | scallion step 1 |
| `processed/clinvar_w_vsm.tsv.gz` | `process_data/merge_with_vsms.py` |
