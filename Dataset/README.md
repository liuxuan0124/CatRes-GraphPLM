# Dataset partitions

This directory contains the original ordered ID lists, sequences, residue labels, and small EC annotation mappings. PDB structures and precomputed features are not included.

| Dataset variant | Training pool | Training | Validation |
| --- | ---: | ---: | ---: |
| `raw_dataset` | 1055 | 949 | 106 |
| `CD-HIT_dataset` | 578 | 520 | 58 |

Each variant contains five external test sets: EF_fold (189), EF_superfamily (236), HA_superfamily (282), NN (163), and PC (81).

## File definitions

- `training_data/training_id_withEC.txt`: ordered training-pool IDs consumed by the loaders.
- `training_data/training_label.txt`: three-line records consisting of an ID header, sequence, and residue labels.
- `training_data/training_PDB2EC1.npy`: EC annotation mapping needed by SCREEN.
- `<test-set>/test-<test-set>_id.txt`: test-set IDs.
- `<test-set>/<test-set>_enzyme_label.txt`: test sequences and residue labels.
- `splits/train_ids.txt` and `splits/valid_ids.txt`: normalized IDs derived from the packaged current training-pool lists using the main model's default split.
- `splits/split_manifest.json`: derivation rule, source-list checksum, and counts.
- `CD-HIT_dataset/cdhit_work/`: retained filtering inputs, outputs, removal list, and summary records.

## Training/validation rule

The main model loads the training-pool list in its existing order and computes:

```python
split_index = int(number_of_proteins * (1.0 - 0.1))
train = ordered_ids[:split_index]
validation = ordered_ids[split_index:]
```

The derived split lists document this default rule; they are not recovered historical split files and are not read directly by the unchanged training scripts. The original ID lists remain the runtime inputs. Changing `--valid-ratio` changes the split.

No IDs, labels, sequence versions, ordering, or filtering decisions were corrected during packaging. Partition names and filtering filenames are retained from the original workspace and do not constitute an independent validation of sequence disjointness.
