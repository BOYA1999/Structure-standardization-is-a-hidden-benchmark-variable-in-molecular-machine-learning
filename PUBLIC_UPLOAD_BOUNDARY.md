# Public upload boundary

## Upload to GitHub

Upload only:

- `chemstd_preexperiment.py`
- `README.md`
- `REPRODUCIBILITY.md`
- `requirements.txt`
- `DATA_SOURCES.md`
- `PUBLIC_UPLOAD_BOUNDARY.md`
- `.gitignore`

## Do not upload to GitHub

Do not upload:

- private working materials
- generated images and image source tables
- cached raw datasets under `work/datasets/`
- derived result files under `artifacts/`
- local workspace metadata such as `.codex/`, `.agents/`, and `__pycache__/`

## Rationale

The GitHub repository is a public code and metadata-address repository. Private working materials, images, and derived analysis outputs should remain outside the public GitHub upload.
