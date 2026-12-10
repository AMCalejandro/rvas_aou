# rvas_aou

## Layout

One folder per analysis section, holding the runnable steps; shared code in `utils/`.

| path | content |
|---|---|
| `scallion/` | the Scallion score: gene table, scoring, score tables, shuffled null, figures ([README](scallion/README.md)) |
| `scallionML/` | the model that predicts the Scallion score from 16 variant effect predictors: training table, two-stage model selection, model fit, Genebass and all-missense scores, calibrated burden weights, figures ([README](scallionML/README.md)) |
| `weighted_burden/` | missense burden tests in Genebass weighted by scallionML and other predictors: weights, burden (Dataproc), tables, figures ([README](weighted_burden/README.md)) |
| `process_data/` | inputs of the sections, built from raw public sources: `merge_with_vsms.py` (variant tables merged with the variant effect predictors), `build_references.py` (gene IDs, GENCODE gene names, variant to protein residue) |
| `utils/resources.py` | every path (`get_*_path()`) and constant |
| `utils/scallion.py`, `utils/scallionml.py`, `utils/null_calibration.py`, `utils/plotting.py`, `utils/io.py` | shared helpers, figure style, local or `gs://` file access |
| `axaou/` | FlexRV gene burden tests in All of Us with SAIGE, AlphaMissense against scallionML percentile: gene maps, launcher (group files, step 2, loading, meta-analysis, discovery cache), discovery outputs, tables, figures ([README](axaou/README.md)) |

Scripts run from the repository root as modules, for example `python -m scallion.figures --figures fig1`.
Each has one flag per step and prints its options with `--help`.

## Data

The repository holds code only. Every file an analysis reads or writes is under one root,
`gs://aou_amc/scallion_publication` (`ROOT` in `utils/resources.py`), and is reached through a path
function. Public sources (Genebass, the predictor table, AlphaMissense, gnomAD constraint, ClinVar)
are read in place. Set the environment variable `RVAS_AOU_ROOT` to use another bucket or a local copy.

```
{ROOT}/
  external/        raw third-party files that are on no public bucket (GENCODE annotation)
  processed/       inputs of the sections, written by process_data/: genebass_variants.tsv.bgz,
                   genebass_w_vsm.tsv.gz, clinvar.ht, clinvar_variants.tsv.bgz, clinvar_w_vsm.tsv.gz,
                   gene_symbol_to_ensg.tsv, gencode_v29_genes.parquet, protein_bridge.parquet
  scallion/        gene_table/  runs/{analysis_name}/  tables/  shuffled_null/  results/
  scallionML/      inputs/  model/  cv/  predictions/  results/{tables,figures}/
  weighted_burden/ weights/  burden/  model_selection/  results/{tables,figures}/
  axaou/           reports/s300/  results/{tables,figures}/
```

## Environment

`pixi install`, then `pixi run python -m ...`. The Hail steps (`scallion/run_scallion.py`,
`scallion/scallion_inputs.py --select-pairs --export-regions`, `process_data/merge_with_vsms.py --export-variants`,
`process_data/build_references.py --gene-ids`, `axaou/run_saige.py`) run in the separate `hail` environment
(`pixi run -e hail python -m ...`; hail 0.2.134 with Java 11) and need a configured Hail Batch account;
`axaou/create_annot.py` is submitted to Dataproc (see [axaou/README.md](axaou/README.md)).

No data files are in the repository. The hand-curated input tables are read from a local `external/` folder
(git-ignored, one folder per use, through `get_curated_path()`); it is not `{ROOT}/external/` of the bucket.
