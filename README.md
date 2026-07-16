# ChemStd Benchmark Audit

This repository contains a small, reproducible workflow for auditing how molecular structure standardization choices change duplicate handling, dataset consistency, split integrity, and downstream benchmark scores.

## Prototype

`chemstd_preexperiment.py` downloads seven public benchmark datasets, applies five standardization profiles, deduplicates standardized structures, and runs two evaluation modes:

- `resplit_after_standardization`: standardize, deduplicate, then rebuild scaffold splits
- `fixed_raw_split`: freeze the split on raw canonical structures, then standardize and drop cross-split collisions

Profiles:

- `raw`
- `rdkit_cleanup`
- `rdkit_parent`
- `rdkit_tautomer`
- `chembl_parent`

Datasets:

- `Delaney / ESOL`
- `SAMPL`
- `Lipophilicity`
- `BBBP`
- `BACE`
- `ClinTox (CT_TOX)`
- `SIDER (Hepatobiliary disorders)`

## Reproducibility

```bash
python -m pip install -r requirements.txt
python chemstd_preexperiment.py --smoke-test
python chemstd_preexperiment.py --n-splits 10
```

Outputs:

- `artifacts/preexperiment/profile_results.csv`
- `artifacts/preexperiment/processed_rows.parquet`
- `artifacts/preexperiment/summary.json`
- `artifacts/preexperiment/preexperiment_assessment.md`
- `artifacts/preexperiment/split_integrity_table.csv`
- `artifacts/preexperiment/profile_stage_ablation.csv`

See `REPRODUCIBILITY.md` for the full output schema and smoke-test contract.

## Public GitHub boundary

This is a code-only public package. Generated outputs are created locally when the workflow is run and are intentionally not included in the GitHub release asset.
