# Scallion

A per-variant score of LoF-likeness for missense variants, estimated from UK Biobank Genebass
summary statistics. For each gene with a significant pLoF burden association, the effects of a
missense variant across the gene's traits are modelled as δ times the gene's pLoF effects, with δ
one of +1, +0.5, 0, −0.5, −1. The score is the posterior mean of δ under an empirical-Bayes prior.

All data are read from and written to `{ROOT}/scallion/` (see `utils/resources.py`).
Run every step from the repository root.

## Steps

| step | command | needs | writes |
|---|---|---|---|
| 1. inputs of the run | `python -m scallion.scallion_inputs --select-pairs --export-regions --build-table` | Hail (not `--build-table`) | `gene_table/`: gene-trait pairs, gene lists, gene table |
| 2. score | `python -m scallion.run_scallion --analysis-name scallion_final` | Hail Batch | `runs/scallion_final/` |
| 3. score tables | `python -m scallion.build_tables --build-scores --annotate` | step 2 | `tables/` |
| 4. shuffled-trait null | `python -m scallion.shuffled_null --run --stats` | steps 2, 3 | `shuffled_null/` |
| 5. figures and numbers | `python -m scallion.figures` | steps 3, 4 | `results/figures/`, `results/tables/` |

Step 1 skips what already exists unless `--overwrite` is given. Step 2 scores every selected gene
that has no result yet; `--test` runs three genes, `--genes A,B` a chosen set, `--overwrite` all of
them again. Steps 3 to 5 use no cloud compute. Step 3 loads the full predictor table and step 4 runs
a process pool, so they need a machine with enough memory.

## Files

| file | content |
|---|---|
| `scallion_inputs.py` | gene-trait selection; Genebass interval, Ensembl ID and accepted gene labels of every selected gene |
| `run_scallion.py` | reference pLoF effect, likelihood of the five classes, Batch submission. Self-contained: the functions that run on Batch workers use nothing imported from `utils/`. |
| `build_tables.py` | QC, empirical-Bayes prior, score, predictors; annotated table and gene summary |
| `shuffled_null.py` | null from permuting the reference pLoF effects across the traits of a gene |
| `figures.py` | one function per figure, selected with `--figures` |
| `utils/scallion.py` | QC, posterior, loaders of the score tables |
| `utils/resources.py` | paths and constants |
| `utils/plotting.py` | figure style, intervals (bootstrap, Wilson) |

## Figures

| name (`--figures`) | function | output |
|---|---|---|
| `fig1` | `fig1_score_distribution` | `fig1_score_distribution`, `fig1*.tsv`, `fig1_stats.json` |
| `fig2` | `fig2_clinvar_validation` | `fig2_clinvar_validation`, `fig2*.tsv`, `fig2_stats.json`, `clinvar_pathogenic_opposite_direction.tsv` |
| `fig3` | `fig3_per_gene` | `fig3_per_gene`, `fig3*.tsv`, `fig3_stats.json` |
| `ext_fig1` | `ext_fig1_example_genes` | `extended_data_fig1_example_genes`, `extended_data_fig1_labelled_variants.tsv` |
| `text` | `text_numbers` | `fig2_fig3_text_numbers.json` |

Panel d of Fig. 1 reads `shuffled_null/null_by_threshold.tsv`.

## Inputs from outside this section

Built by `process_data/` into `{ROOT}/processed/`, before step 1 (GENCODE) and step 3 (the others).
The two exports need Hail; the merges and the other tables are pandas and need memory, not Hail:

| file | built by | used by |
|---|---|---|
| `gencode_v29_genes.parquet` | `build_references.py --gencode` | `scallion_inputs.py --build-table` |
| `gene_symbol_to_ensg.tsv` | `build_references.py --gene-ids` | the Genebass merge below |
| `genebass_variants.tsv.bgz` (every Genebass variant with its gene) | `merge_with_vsms.py --merge-type genebass_vsm --export-variants --skip-merge` (Hail) | the Genebass merge below |
| `genebass_w_vsm.tsv.gz` (Genebass missense variants with predictors, one row per variant and gene) | `merge_with_vsms.py --merge-type genebass_vsm` | `build_tables.py --build-scores`, the protein bridge |
| `protein_bridge.parquet` (variant to UniProt residue) | `build_references.py --protein-bridge` | `build_tables.py --annotate` |
| `clinvar.ht`, `clinvar_variants.tsv.bgz` (ClinVar release 20250504, annotated) | `merge_with_vsms.py --merge-type clinvar_vsm --export-variants --skip-merge` (Hail; after `scallion_inputs.py --select-pairs`, which writes the gene list it flags) | the ClinVar merge below |
| `clinvar_w_vsm.tsv.gz` | `merge_with_vsms.py --merge-type clinvar_vsm` | `build_tables.py --annotate`, `figures.py` |

Read in place: gnomAD v4.1 constraint metrics (`build_tables.py --annotate`).
Genebass itself is read from the public bucket `gs://ukbb-exome-public/500k/`.
