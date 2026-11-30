# Process data

Builds the inputs of the sections from raw public sources. Everything is written to
`{ROOT}/processed/` (see `get_processed_path()` in `utils/resources.py`). Run every step from the
repository root. The steps that need Hail run in the `hail` environment (`pixi run -e hail python -m ...`).

## Steps

| step | command | needs | writes |
|---|---|---|---|
| 1. gene symbol to Ensembl ID | `python -m process_data.build_references --gene-ids` | Hail | `gene_symbol_to_ensg.tsv` |
| 2. GENCODE v29 gene names | `python -m process_data.build_references --gencode` | – | `gencode_v29_genes.parquet` |
| 3. Genebass variant list | `python -m process_data.merge_with_vsms --merge-type genebass_vsm --export-variants --skip-merge` | Hail | `genebass_variants.tsv.bgz` |
| 4. Genebass x predictors | `python -m process_data.merge_with_vsms --merge-type genebass_vsm` | steps 1, 3; memory | `genebass_w_vsm.tsv.gz` |
| 5. ClinVar variant list | `python -m process_data.merge_with_vsms --merge-type clinvar_vsm --export-variants --skip-merge` | Hail | `clinvar.ht`, `clinvar_variants.tsv.bgz` |
| 6. ClinVar x predictors | `python -m process_data.merge_with_vsms --merge-type clinvar_vsm` | step 5, scallion step 1; memory | `clinvar_w_vsm.tsv.gz` |
| 7. variant to protein residue | `python -m process_data.build_references --protein-bridge` | step 4; memory | `protein_bridge.parquet` |

Steps skip what already exists unless `--overwrite` is given. The Hail steps only export; a large
`to_pandas()` fails on Query on Batch, so each merge reads the export and runs in pandas.

## Files written

### `gencode_v29_genes.parquet`

- **Derived:** the GENCODE v29 GTF, gene rows only (ID, name, type, position). The GTF is kept in
  `{ROOT}/external/`.
- **Used:** scallion step 1 (`scallion_inputs.py --build-table`). It gives the v29 symbol of each
  selected gene, by Ensembl ID. When variants in the gene's region carry that older symbol, it is
  added to the gene's `aliases`, and `run_scallion.py` accepts variants labelled with any alias.
- **Why:** the Genebass gene-level results name genes with current symbols, but the variant table
  labels some of them with the v29 symbol (all VARS1 rows are VARS, the H2BC6 pLoF rows are
  HIST1H2BE, most H2AZ2 rows are H2AFV). A filter on the current symbol drops these rows, and a
  gene without pLoF or missense rows cannot be scored.

### `gene_symbol_to_ensg.tsv`

- **Derived:** from the Genebass VEP table, each gene symbol with its Ensembl ID (the lowest when a
  symbol has several; all of them in `all_ids`).
- **Used:** only in step 4, for deduplication. The predictor table can hold the same variant under
  several Ensembl IDs, and the map says which copy is the gene's own.
- **Why:** one row per (variant, gene), with the right `ensg` on it. Without the deduplication the
  merge has 97,688 duplicate rows.

### `genebass_variants.tsv.bgz`

- **Derived:** Hail export of every Genebass variant with its gene and annotation (8,074,878 rows).
- **Used:** left side of the merge of step 4.
- **Why:** it is the only part of the merge that needs Hail; exporting once lets the merge run in
  pandas on a machine with enough memory.

### `genebass_w_vsm.tsv.gz`

- **Derived:** the variant list joined to the predictor table on variant and gene, then
  deduplicated (5,122,710 missense rows, 19,666 genes, 17 predictors).
- **Used:**
  - scallion step 3 (`build_tables.py --build-scores`) joins the scored variants to it on variant
    and Ensembl ID, which gives each variant its predictor scores for the comparisons in the figures;
  - step 7 takes its list of (variant, gene) from it.
- **Why:** the single source of predictor scores per variant. The `ensg` column matters because the
  join is on the gene ID.

### `clinvar.ht`, `clinvar_variants.tsv.bgz`

- **Derived:** the gnomAD ClinVar resource, release `20250504`, and its export (1,490,877 rows).
- **Used:** input of step 6.
- **Why:** same split as for Genebass: Hail for the export, pandas for the merge.

### `clinvar_w_vsm.tsv.gz`

- **Derived:** the ClinVar export joined to the predictor table, with the flag `in_scallion_genes`
  from the gene list of scallion step 1 (200,364 rows).
- **Used:** scallion step 3 (prior of the score; ClinVar labels of the annotated table) and
  `scallion/figures.py` (ClinVar validation).
- **Why:** the ClinVar classification of each variant, with the predictors on the same rows.

### `protein_bridge.parquet`

- **Derived:** for every (variant, gene) of `genebass_w_vsm.tsv.gz`, the UniProt protein and
  amino-acid change looked up in the AlphaMissense hg38 file (4,882,002 rows, 18,289 proteins).
  AlphaMissense is used here only as a lookup of variant to residue, not for its score.
- **Used:** scallion step 3 (`build_tables.py --annotate`) attaches `uniprot_id`, `protein_variant`
  and `prot_pos` to each scored variant, taking the row of the scored gene when a variant sits in
  several.
- **Why:** the protein position of each scored variant. It is annotation only and does not change
  any score.

## Read in place

Not copied; the paths are constants in `utils/resources.py`.

| source | used for |
|---|---|
| Genebass (`gs://ukbb-exome-public/500k/`) | variant list, gene symbol to Ensembl ID |
| predictor table (17 predictors per missense variant) | right side of the two merges |
| gnomAD ClinVar resource | ClinVar variant list |
| AlphaMissense hg38 | variant to protein residue |
| gnomAD v4.1 constraint | gene summary of scallion step 3 |

## Code

| file | content |
|---|---|
| `build_references.py` | the tables that are not merges with the predictor table (steps 1, 2, 7) |
| `merge_with_vsms.py` | exports and merges with the predictor table (steps 3 to 6) |
| `utils/processing.py` | `dedupe_genebass_vsm` |
| `utils/clinvar_enrichment.py` | ClinVar table and labels |
