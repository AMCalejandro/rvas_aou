# axaou

Gene burden tests in All of Us (v8, six ancestries and their meta-analysis) with SAIGE under FlexRV, on 300
phenotypes and 24 null phenotypes, run twice: the missense score is the within-gene percentile of AlphaMissense
in one run and of scallionML in the other. Fig. 5, Extended Data Fig. 10, Supplementary Tables 4 and 5.

The pipeline reads the All of Us production bucket `gs://aou_analysis/v8` and writes to `gs://aou_amc_analyses`;
discovery outputs, tables and figures are under `{ROOT}/axaou/` (see `utils/resources.py`).
Run every step from the repository root.

## Steps

| step | command | where |
|---|---|---|
| 1. gene maps | `axaou/create_annot.py --create-raw --process`, then `--add-weights --weights-path {ROOT}/scallionML/predictions/all_missense_scallionML.parquet --weight-fields scallionML_pct --gene-map-tag scallionML` | Dataproc |
| 2. burden tests | `python axaou/run_saige.py --run-pipeline` (group files, SAIGE step 2, loading), `--create-flexrv-meta`, `--run-discovery` | Hail Batch |
| 3. discovery | `python -m axaou.discovery --null-calibration --keep-p 1e-3`, per run and scope | laptop |
| 4. tables and figures | `python -m axaou.build_tables --all`, `python -m axaou.figures` | laptop |

Always give `--saige-gene-map-source gnomad_context` (the default is `brava`). `--allow-null-model-fit` writes
null models into the production bucket: leave it off.

## Files

| file | content |
|---|---|
| `create_annot.py`, `annotations.py` | annotation classes and gene map per ancestry with the predictor percentiles; `--add-weights` adds the scallionML percentile |
| `run_saige.py` | launcher: group files, SAIGE step 2, loading, meta-analysis, discovery cache |
| `discovery.py` | null calibration, matched-rate thresholds, candidate gene–trait pairs |
| `build_tables.py` | comparison of the two runs, Supplementary Tables 4 and 5 |
| `figures.py` | `fig5`, `ext_fig10` |
