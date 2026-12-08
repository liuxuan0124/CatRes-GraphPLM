# Data sources and local feature extraction

Run these commands from the repository root after activating `catres-graphplm`. Select one dataset variant at a time. Features are generated locally from the packaged sequences, labels, and IDs.

## External resources

| Resource | Public source | Use |
| --- | --- | --- |
| SCREEN benchmark | [Biocollab/SCREEN](https://huggingface.co/datasets/Biocollab/SCREEN/tree/main) | Original benchmark source and reference data |
| Experimental structures | [RCSB PDB](https://www.rcsb.org/) | Structures fetched by `download_missing_pdbs.py` |
| ProtT5 | [Rostlab/prot_t5_xl_uniref50](https://huggingface.co/Rostlab/prot_t5_xl_uniref50) | Residue embeddings |
| ESM-2 | [facebook/esm2_t33_650M_UR50D](https://huggingface.co/facebook/esm2_t33_650M_UR50D) | Residue embeddings; this identifier currently redirects to `biohub/esm2_t33_650M_UR50D` |
| BLAST+ | [NCBI downloads](https://ftp.ncbi.nlm.nih.gov/blast/executables/LATEST/) | Alignment features for relevant baselines |
| HH-suite | [soedinglab/hh-suite](https://github.com/soedinglab/hh-suite) | HMM profiles for relevant baselines |

Use the repository's experiment-specific ID lists and labels for the published partitions. The SCREEN archive is a source reference, not a replacement for those partitions. The main-model commands below do not require downloading the full SCREEN feature archive.

## 1. Select a dataset and get the embedding models

```bash
export CATRES_DATASET="$PWD/Dataset/raw_dataset"
export CATRES_MODELS="$PWD/external_models"
```

For CD-HIT experiments, select `Dataset/CD-HIT_dataset` instead. Filtered IDs are already packaged; extracting features does not require rerunning the filtering step.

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

The audit also checks auxiliary feature families. Interpret PSSM, HHM, and SaProt entries against the selected model's inputs; the main model uses the five families listed above. Keep the packaged partition lists when addressing missing files.

## Baseline preprocessing

SCREEN and other adapted baselines require additional evolutionary inputs. The original SCREEN feature-generation code and database instructions are in `CDHIT_experiments/SCREEN/feature_extract.py` and its README. Configure the BLAST/HH-suite binaries and databases for your machine. `Data_processed/place_result_pssm_hhm.py` places and parses existing PSSM/HHM outputs; it does not run the sequence searches.

Original server examples, optional SaProt extraction, and CD-HIT filtering commands remain in `Data_processed/FEATURE_COMMANDS.md`. Adapt their absolute paths to your installation. SaProt is an auxiliary option and is not an input of the final CatRes-GraphPLM model.
