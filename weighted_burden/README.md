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
| 3. tables | `python -m weighted_burden.build_tables --quantitative --binary --threshold --steep --supplementary` | VM | `results/tables/` |
| 4. figures | `python -m weighted_burden.figures` | anywhere | `results/figures/` |

Steps 1 and 2 skip outputs that exist unless `--overwrite` is given. The `--pyfiles` zip needs an empty
`utils/__init__.py` (`make_pyfiles` in `cli/weighted_burden.sh`). One burden run per trait type carries every
weight column; `build_tables.py` keeps one function per earlier analysis, with its own weights and seed, so the
resamples match the earlier runs.

## Files

| file | content |
|---|---|
| `weights.py` | steep weights and threshold masks from the cross-fitted scores |
| `burden.py` | Hail: quantitative z, binary sums, Genebass gene burden results |
| `build_tables.py` | one function per flag |
| `figures.py` | one function per figure, selected with `--figures` |

## Figures and tables

| name (`--figures`) | function | tables (`build_tables.py` flag) |
|---|---|---|
| `fig5` | `fig5_weighted_burden` | `--quantitative`, `--threshold` |
| `ext_fig5` | `ext_fig5_controls` | `--quantitative` |
| `ext_fig6` | `ext_fig6_steep_weights` | `--steep` |
| `supp_fig1` | `supp_fig1_binary_traits` | `--binary` |

Supplementary Tables 1–2: `threshold_*` (`--threshold`); 3: `supplementary_table3*` (`--supplementary`);
4: `steep_*` (`--steep`).

## Inputs from outside this section

| file | from |
|---|---|
| `scallionML/predictions/` (cross-fitted scores, weights, calibration curves) | scallionML steps 4, 5 |
| `scallionML/inputs/training_table.parquet` | scallionML step 1 |
| `scallion/gene_table/scallion_gene_table.tsv` | scallion step 1 |
| `processed/clinvar_w_vsm.tsv.gz` | `process_data/merge_with_vsms.py` |
