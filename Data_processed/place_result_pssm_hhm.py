#!/usr/bin/env python3
import argparse
import shutil
from pathlib import Path

import numpy as np


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = DEFAULT_PROJECT_ROOT / "Dataset" / "raw_dataset"
DEFAULT_RESULT_ROOT = DEFAULT_DATASET_ROOT / "result"

DATASETS = [
    ("training_data", "training_label", "training_id_withEC.txt"),
    ("NN", "NN_enzyme_label", "test-NN_id.txt"),
    ("HA_superfamily", "HA_superfamily_enzyme_label", "test-HA_superfamily_id.txt"),
    ("EF_superfamily", "EF_superfamily_enzyme_label", "test-EF_superfamily_id.txt"),
    ("PC", "PC_enzyme_label", "test-PC_id.txt"),
    ("EF_fold", "EF_fold_enzyme_label", "test-EF_fold_id.txt"),
]


def normalize_id(value):
    value = value.strip().replace(">", "").split()[0]
    if "_" in value and "-" not in value:
        pdb_id, chain = value.split("_", 1)
        chain = chain[:1]
        if chain in {"", "-", "_"}:
            chain = "_"
        return pdb_id.lower() + "-" + chain.upper()
    if "-" in value:
        pdb_id, chain = value.split("-", 1)
        chain = chain[:1]
        if chain in {"", "-", "_"}:
            chain = "_"
        return pdb_id.lower() + "-" + chain.upper()
    if len(value) >= 6:
        chain = value[5]
        if chain in {"", "-", "_"}:
            chain = "_"
        return value[:4].lower() + "-" + chain.upper()
    return value.lower()


def read_expected_ids(dataset_root, dataset_name, id_file_name):
    id_path = dataset_root / dataset_name / id_file_name
    ids = []
    for line in id_path.read_text().splitlines():
        protein_id = line.strip()
        if not protein_id:
            continue
        if dataset_name == "training_data":
            protein_id = protein_id[:4].lower() + "-" + protein_id[5].upper()
        ids.append(normalize_id(protein_id))
    return ids


def label_file(dataset_root, dataset_name):
    dataset_dir = dataset_root / dataset_name
    if dataset_name == "training_data":
        return dataset_dir / "training_label.txt"
    return dataset_dir / f"{dataset_name}_enzyme_label.txt"


def read_label_records(dataset_root, dataset_name):
    path = label_file(dataset_root, dataset_name)
    lines = path.read_text().splitlines()
    records = []
    idx = 0
    while idx < len(lines):
        if lines[idx].startswith(">") and idx + 2 < len(lines):
            records.append(
                {
                    "id": normalize_id(lines[idx][1:]),
                    "sequence": lines[idx + 1].strip(),
                    "label": lines[idx + 2].strip(),
                }
            )
            idx += 3
        else:
            idx += 1
    return records


def build_result_index(result_dataset_dir):
    sequence_dir = result_dataset_dir / "sequence"
    result_index = {}
    exact_index = {}
    for path in sequence_dir.iterdir():
        if not path.is_file() or path.name.startswith("."):
            continue
        lines = path.read_text(errors="ignore").splitlines()
        if not lines or not lines[0].startswith(">"):
            continue
        protein_id = normalize_id(lines[0][1:])
        sequence = "".join(line.strip() for line in lines[1:] if line.strip())
        result_index.setdefault(protein_id, []).append(path.stem)
        exact_index.setdefault((protein_id, sequence), []).append(path.stem)
    return result_index, exact_index


def parse_pssm(pssm_path):
    lines = pssm_path.read_text(errors="ignore").splitlines()
    body_lines = []
    for line in lines:
        fields = line.split()
        if len(fields) >= 22 and fields[0].isdigit():
            body_lines.append(fields)
    if not body_lines:
        raise ValueError(f"Cannot locate PSSM body in {pssm_path}")
    feature = np.zeros((len(body_lines), 20), dtype=np.float32)
    for out_i, fields in enumerate(body_lines):
        feature[out_i] = np.asarray([float(x) for x in fields[2:22]], dtype=np.float32)
    return feature


def parse_hhm(hhm_path):
    lines = hhm_path.read_text(errors="ignore").splitlines()
    begin = None
    end = None
    for i, line in enumerate(lines):
        if line.startswith("#"):
            begin = i + 5
        elif line.startswith("//"):
            end = i
            break
    if begin is None or end is None or end <= begin:
        raise ValueError(f"Cannot locate HHM body in {hhm_path}")
    feature = np.zeros(((end - begin) // 3, 30), dtype=np.float32)
    out_i = 0
    for line_i in range(begin, end, 3):
        raw = lines[line_i].split()[2:22] + lines[line_i + 1].split()[0:10]
        if len(raw) != 30:
            raise ValueError(f"Malformed HHM row in {hhm_path}: line {line_i + 1}")
        values = [0.0 if x == "*" else float(x) for x in raw]
        feature[out_i] = np.asarray(values, dtype=np.float32)
        out_i += 1
    return feature


def expected_length(dataset_root, dataset_name, protein_id):
    seqfea_path = dataset_root / dataset_name / "seqfea" / f"{protein_id}.npy"
    if not seqfea_path.exists():
        return None
    return int(np.load(seqfea_path, mmap_mode="r").shape[0])


def choose_stem(dataset_root, dataset_name, protein_id, sequence, stems, exact_index, result_dataset_dir):
    exact_stems = exact_index.get((protein_id, sequence))
    if exact_stems:
        return exact_stems[0]

    expected_len = expected_length(dataset_root, dataset_name, protein_id)
    if expected_len is None and sequence:
        expected_len = len(sequence)
    if len(stems) == 1 or expected_len is None:
        return stems[0]
    for stem in stems:
        pssm_path = result_dataset_dir / "pssm_profile_uniref50" / stem
        hhm_path = result_dataset_dir / "phmm_profile" / f"{stem}.hhm"
        try:
            if parse_pssm(pssm_path).shape[0] == expected_len and parse_hhm(hhm_path).shape[0] == expected_len:
                return stem
        except Exception:
            continue
    return stems[0]


def process_dataset(dataset_root, result_root, dataset_name, result_name, id_file_name, overwrite):
    ids = read_expected_ids(dataset_root, dataset_name, id_file_name)
    result_dataset_dir = result_root / result_name
    result_index, exact_index = build_result_index(result_dataset_dir)
    label_records = read_label_records(dataset_root, dataset_name)

    target_pssm = dataset_root / dataset_name / "pssm"
    target_hhm = dataset_root / dataset_name / "hhm"
    processed_pssm = target_pssm / "processed_pssm"
    processed_hhm = target_hhm / "processed_hhm"
    for directory in [target_pssm, target_hhm, processed_pssm, processed_hhm]:
        directory.mkdir(parents=True, exist_ok=True)

    stats = {
        "ids": len(ids),
        "raw_pssm_written": 0,
        "raw_hhm_written": 0,
        "processed_pssm_written": 0,
        "processed_hhm_written": 0,
        "already_exists": 0,
    }
    failures = []

    for record in label_records:
        protein_id = record["id"]
        sequence = record["sequence"]
        stems = result_index.get(protein_id)
        if not stems:
            failures.append((protein_id, "missing result sequence mapping"))
            continue
        stem = choose_stem(dataset_root, dataset_name, protein_id, sequence, stems, exact_index, result_dataset_dir)
        source_pssm = result_dataset_dir / "pssm_profile_uniref50" / stem
        source_hhm = result_dataset_dir / "phmm_profile" / f"{stem}.hhm"
        if not source_pssm.exists():
            failures.append((protein_id, f"missing pssm source {source_pssm}"))
            continue
        if not source_hhm.exists():
            failures.append((protein_id, f"missing hhm source {source_hhm}"))
            continue

        raw_pssm_path = target_pssm / f"{protein_id}.pssm"
        raw_hhm_path = target_hhm / f"{protein_id}.hhm"
        processed_pssm_path = processed_pssm / f"{protein_id}.npy"
        processed_hhm_path = processed_hhm / f"{protein_id}.npy"
        if not overwrite and all(p.exists() for p in [raw_pssm_path, raw_hhm_path, processed_pssm_path, processed_hhm_path]):
            stats["already_exists"] += 1
            continue

        try:
            pssm_feature = parse_pssm(source_pssm)
            hhm_feature = parse_hhm(source_hhm)
            exp_len = expected_length(dataset_root, dataset_name, protein_id)
            if exp_len is None:
                exp_len = len(sequence)
            if exp_len is not None:
                if pssm_feature.shape[0] != exp_len:
                    raise ValueError(f"PSSM length {pssm_feature.shape[0]} != expected {exp_len}")
                if hhm_feature.shape[0] != exp_len:
                    raise ValueError(f"HHM length {hhm_feature.shape[0]} != expected {exp_len}")
            shutil.copyfile(source_pssm, raw_pssm_path)
            shutil.copyfile(source_hhm, raw_hhm_path)
            np.save(processed_pssm_path, pssm_feature)
            np.save(processed_hhm_path, hhm_feature)
        except Exception as exc:
            failures.append((protein_id, str(exc)))
            continue

        stats["raw_pssm_written"] += 1
        stats["raw_hhm_written"] += 1
        stats["processed_pssm_written"] += 1
        stats["processed_hhm_written"] += 1

    return stats, failures


def main():
    parser = argparse.ArgumentParser(description="Place SCREEN result PSSM/HHM files into each Dataset split.")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--result-root", default=str(DEFAULT_RESULT_ROOT))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    result_root = Path(args.result_root)
    any_failure = False
    for dataset_name, result_name, id_file_name in DATASETS:
        stats, failures = process_dataset(dataset_root, result_root, dataset_name, result_name, id_file_name, args.overwrite)
        print(f"\n========== {dataset_name} ==========")
        for key, value in stats.items():
            print(f"{key}: {value}")
        print(f"failures: {len(failures)}")
        for protein_id, reason in failures[:50]:
            print(f"{protein_id}\t{reason}")
        if len(failures) > 50:
            print(f"... {len(failures) - 50} more")
        any_failure = any_failure or bool(failures)
    raise SystemExit(1 if any_failure else 0)


if __name__ == "__main__":
    main()
