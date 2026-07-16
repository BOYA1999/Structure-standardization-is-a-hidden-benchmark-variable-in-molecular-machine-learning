# Reproducibility guide

## Environment

This workflow was verified with Python 3.12 and the package versions pinned in `requirements.txt`.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Smoke test

Run a small check before the full benchmark:

```bash
python chemstd_preexperiment.py --smoke-test
```

Expected outputs:

- `artifacts/smoke_test/profile_results.csv`
- `artifacts/smoke_test/processed_rows.parquet`
- `artifacts/smoke_test/analysis_effect_summary.csv`
- `artifacts/smoke_test/split_integrity_table.csv`
- `artifacts/smoke_test/summary.json`

## Full benchmark

Run the full 10-split benchmark matrix:

```bash
python chemstd_preexperiment.py --n-splits 10
```

Expected outputs:

- `artifacts/preexperiment/profile_results.csv`
- `artifacts/preexperiment/processed_rows.parquet`
- `artifacts/preexperiment/analysis_effect_summary.csv`
- `artifacts/preexperiment/analysis_summary_tables.md`
- `artifacts/preexperiment/split_integrity_table.csv`
- `artifacts/preexperiment/split_integrity_table.md`
- `artifacts/preexperiment/profile_stage_ablation.csv`
- `artifacts/preexperiment/profile_stage_ablation.md`
- `artifacts/preexperiment/profile_stage_ablation_summary.csv`
- `artifacts/preexperiment/summary.json`

## Output schema

`profile_results.csv` contains one row per dataset, profile, model family, and evaluation protocol. The key columns are:

- `dataset`, `task`, `profile`, `model_family`, `eval_mode`
- `rows_valid`, `rows_changed_by_profile`, `unique_raw_molecules`, `unique_standardized_molecules`
- `duplicate_rows_removed`, `rows_dropped_for_label_conflict`
- `cross_split_collision_groups`, `cross_split_rows_dropped`
- `folds_used`
- `roc_auc`, `average_precision`, `rmse`, `r2`
- matching `_std` and `_ci95` columns for split-level uncertainty where applicable

`split_integrity_table.csv` links effect shrinkage to collision and label-conflict accounting.

`profile_stage_ablation.csv` contains adjacent profile contrasts used to attribute benchmark-composition changes to cleanup, parent extraction, tautomer handling, and alternative ChEMBL parent standardization.

## Public GitHub boundary

The files listed above are local generated outputs. They are not included in the code-only GitHub release package.
