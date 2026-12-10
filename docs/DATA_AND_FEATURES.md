# Data sources and local feature extraction

Run these commands from the repository root after activating `catres-graphplm`. Prepare sequences, residue labels, and ID lists first, then generate features locally.

## External resources

| Resource | Public source | Use |
| --- | --- | --- |
| SCREEN benchmark | [Biocollab/SCREEN](https://huggingface.co/datasets/Biocollab/SCREEN/tree/main) | Original benchmark source and reference data |
| Experimental structures | [RCSB PDB](https://www.rcsb.org/) | Structures fetched by `download_missing_pdbs.py` |
| ProtT5 | [Rostlab/prot_t5_xl_uniref50](https://huggingface.co/Rostlab/prot_t5_xl_uniref50) | Residue embeddings |
| ESM-2 | [facebook/esm2_t33_650M_UR50D](https://huggingface.co/facebook/esm2_t33_650M_UR50D) | Residue embeddings; this identifier currently redirects to `biohub/esm2_t33_650M_UR50D` |

Obtain the benchmark sequences, residue labels, and ID lists from the SCREEN dataset page above. Place the input files under a local dataset root with this layout:

```text
Dataset/raw_dataset/
├── training_data/
│   ├── training_id_withEC.txt
│   └── training_label.txt
├── EF_fold/
│   ├── test-EF_fold_id.txt
│   └── EF_fold_enzyme_label.txt
├── EF_superfamily/
├── HA_superfamily/
├── NN/
└── PC/
```

Each test directory follows the same naming rule: `test-<dataset>_id.txt` and `<dataset>_enzyme_label.txt`. Label files use three-line records: an ID header starting with `>`, an amino-acid sequence, and a string of residue labels. The training loader preserves ID-list order and uses the first 90% for training and the remainder for validation by default. Exact reproduction of a recorded run requires matching its input IDs, sequences, labels, ordering, and preprocessing versions; an upstream download is not by itself evidence that these match.

## 1. Select a dataset and get the embedding models

```bash
export CATRES_DATASET="$PWD/Dataset/raw_dataset"
export CATRES_MODELS="$PWD/external_models"
```

Set `CATRES_DATASET` to the directory containing your prepared training and test input files. That directory is created locally and is ignored by Git.

Download the official model assets with the installed `huggingface_hub` library:

```bash
python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

model_root = Path(os.environ["CATRES_MODELS"])
for repo_id, folder in [
    ("Rostlab/prot_t5_xl_uniref50", "prot_t5_xl_uniref50"),
    ("facebook/esm2_t33_650M_UR50D", "esm2_t33_650M_UR50D"),
]:
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(model_root / folder),
        allow_patterns=["*.json", "*.txt", "*.model", "*.bin", "*.safetensors"],
    )
PY
```

These are current public download sources. Historical preprocessing records do not pin upstream model revisions.

## 2. Download structures and extract local features

```bash
python Data_processed/download_missing_pdbs.py \
  --dataset-root "$CATRES_DATASET" \
  --datasets training_data EF_fold EF_superfamily HA_superfamily NN PC \
  --include-pc --single-chain-remap

python Data_processed/extract_cpu_features.py \
  --dataset-root "$CATRES_DATASET" \
  --datasets training_data EF_fold EF_superfamily HA_superfamily NN PC \
  --include-contact-map --num-workers 4
```

The downloader uses RCSB files, requested chain IDs, and the existing obsolete-ID/chain-remapping rules. Inspect its failure report if structures or chains cannot be resolved. Structure versions and chain remapping can affect regenerated features.

## 3. Extract ProtT5 and ESM-2 embeddings

```bash
python Data_processed/extract_prot5_features.py \
  --dataset-root "$CATRES_DATASET" --out-root "$CATRES_DATASET" \
  --model-path "$CATRES_MODELS/prot_t5_xl_uniref50" --device cuda \
  --datasets training_data EF_fold EF_superfamily HA_superfamily NN PC

python Data_processed/extract_esm2_features.py \
  --dataset-root "$CATRES_DATASET" --out-root "$CATRES_DATASET" \
  --model-path "$CATRES_MODELS/esm2_t33_650M_UR50D" --device cuda \
  --datasets training_data EF_fold EF_superfamily HA_superfamily NN PC
```

The scripts retain the experimental preprocessing defaults. They generate these inputs beneath each dataset group:

| Path | Main-model input |
| --- | --- |
| `Prot5/train_per_residue_embeddings.h5` | ProtT5 residue embeddings |
| `esm2_raw/<ID>.npy` | ESM-2 residue embeddings |
| `Atom_feas/matched_atomfea/<ID>.npy` | Matched atom features |
| `seqfea/<ID>.npy` | Sequence-derived features |
| `contact_map/<ID>.npy` | Structural contact/distance information |

## 4. Inspect completeness

```bash
python Data_processed/audit_feature_completeness.py \
  --dataset-root "$CATRES_DATASET" \
  --datasets training_data EF_fold EF_superfamily HA_superfamily NN PC
```

The audit also checks auxiliary feature families. Interpret PSSM, HHM, and SaProt entries against the selected model's inputs; the main model uses the five families listed above. Preserve your chosen partition lists when addressing missing files.

## Additional preprocessing utilities

Original server examples, optional SaProt extraction, and CD-HIT filtering commands remain in `Data_processed/FEATURE_COMMANDS.md`. Adapt their absolute paths to your installation. SaProt is an auxiliary option and is not an input of the final CatRes-GraphPLM model.
