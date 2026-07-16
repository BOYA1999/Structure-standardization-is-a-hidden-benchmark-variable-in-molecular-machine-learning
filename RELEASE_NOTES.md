# ChemStd Benchmark Audit Code v0.1.0

This release contains the public processing code for the benchmark-audit workflow.

It intentionally excludes:

- private working materials
- generated images
- derived result tables
- raw cached datasets
- local-only working files

The scripts download public benchmark datasets from the URLs listed in `DATA_SOURCES.md`.

## Reproduce locally

```bash
python -m pip install -r requirements.txt
python chemstd_preexperiment.py --smoke-test
python chemstd_preexperiment.py --n-splits 10
```

Generated outputs are local artifacts and are not included in this GitHub release package.
