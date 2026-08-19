# Feature Preprocessing: Uni-Mol Drug Representations & scFoundation Expression Features

The RMMDRP pipeline described in the manuscript relies on two pretrained feature extractors:

1. **Uni-Mol** drug representations (512-dim) for drug molecular encoding.
2. **scFoundation** gene-expression representations for cell line profiles.

The pretrained models and their outputs are not redistributed here (size/licensing).
This document describes how to regenerate both feature sets from raw inputs, and how to
switch the pipeline to use them.

## Expected feature formats

| Feature | File (place under `data/gdsc_preprocessed/`) | Format |
|---|---|---|
| Drug representation | `unimol.pkl` | Python dict `{pubchem_id (int): np.ndarray, shape (512,)}` |
| Cell line expression | `exp_scfoudation.csv` | CSV indexed by cell line ID (e.g. `ACH-000001`), one column per embedding dimension |

## 1. Uni-Mol drug representations

Uni-Mol: <https://github.com/dptech-corp/Uni-Mol>

```bash
# 1) Install Uni-Mol (reference environment in the upstream repo)
pip install unimol_tools

# 2) Obtain drug SMILES for the 169 GDSC2 drugs (e.g. from the GDSC drug table,
#    or reuse data/drug_info.csv shipped in the original BANDRP release).

# 3) Run Uni-Mol inference with the pretrained molecular model
python - <<'EOF'
import pickle
import numpy as np
from unimol_tools import UniMolRepr

clf = UniMolRepr(data_type='molecule')
smiles = ...          # list of [pubchem_id, smiles]
embeddings = {}
for cid, smi in smiles:
    embeddings[int(cid)] = np.array(clf.get_repr([smi], return_atomic_reprs=False), dtype=np.float32)[0]
with open('data/gdsc_preprocessed/unimol.pkl', 'wb') as f:
    pickle.dump(embeddings, f)
EOF
```

Then point the config at the new file and dimension:

```python
# rmmdrp/config.py
_C.path.morgan = str(PROJECT_ROOT / "data/gdsc_preprocessed/unimol.pkl")
_C.drug.drug_in_dim = 512
```

## 2. scFoundation gene-expression representations

scFoundation: <https://github.com/biomap-research/scFoundation>

```bash
# 1) Clone and install scFoundation, download the pretrained checkpoint as
#    described in the upstream README.

# 2) Encode the CCLE gene-expression matrix (one row per cell line) with the
#    scFoundation model, saving one embedding vector per cell line.

# 3) Save the result as a CSV indexed by cell line ID:
#    data/gdsc_preprocessed/exp_scfoudation.csv
```

Then point the config at the new file (the expression input dimension is read
from the data automatically, no model change required):

```python
# rmmdrp/config.py
_C.path.expression = str(PROJECT_ROOT / "data/gdsc_preprocessed/exp_scfoudation.csv")
```

## Default (quick start) features

For a self-contained quick start, the repository ships with, and defaults to:

- Morgan fingerprints (`morgan_encoding.pkl`, 2048-dim) as the drug representation,
- CCLE-derived gene-expression profiles (`geo_expression_cosmic.csv`).

To reproduce the manuscript configuration, generate the Uni-Mol and scFoundation
features as described above and update the two config entries accordingly.
