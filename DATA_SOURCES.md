# Data sources

This repository contains processing scripts only. It does not redistribute private working materials, generated images, cached raw datasets, or derived result tables.

The workflow downloads public benchmark datasets from the DeepChem/MoleculeNet mirrors:

| Dataset | Task | Source URL |
| --- | --- | --- |
| BACE | binary classification | `https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv` |
| BBBP | binary classification | `https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv` |
| ClinTox CT_TOX | binary classification | `https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/clintox.csv.gz` |
| Delaney / ESOL | regression | `https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv` |
| Lipophilicity | regression | `https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv` |
| SAMPL | regression | `https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/SAMPL.csv` |
| SIDER hepatobiliary disorders | binary classification | `https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/sider.csv.gz` |

These files are cached locally under `work/datasets/` when the workflow is run, but that cache is intentionally excluded from the public GitHub package.
