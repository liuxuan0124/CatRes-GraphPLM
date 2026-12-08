#!/usr/bin/env python3
import argparse
import json
import shutil
import subprocess
from collections import OrderedDict
from pathlib import Path

import numpy as np


TEST_DATASETS = ["EF_fold", "EF_superfamily", "HA_superfamily", "NN", "PC"]
LABEL_FILES = {
    "training_data": "training_label.txt",
    "EF_fold": "EF_fold_enzyme_label.txt",
    "EF_superfamily": "EF_superfamily_enzyme_label.txt",
    "HA_superfamily": "HA_superfamily_enzyme_label.txt",
    "NN": "NN_enzyme_label.txt",
    "PC": "PC_enzyme_label.txt",
}
ID_FILES = {
    "training_data": "training_id_withEC.txt",
    "EF_fold": "test-EF_fold_id.txt",
    "EF_superfamily": "test-EF_superfamily_id.txt",
    "HA_superfamily": "test-HA_superfamily_id.txt",
    "NN": "test-NN_id.txt",
    "PC": "test-PC_id.txt",
}


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DATASET = DEFAULT_PROJECT_ROOT / "Dataset" / "raw_dataset"
DEFAULT_OUT_DATASET = DEFAULT_PROJECT_ROOT / "Dataset" / "CD-HIT_dataset"


def log(message):
    print(message, flush=True)


def normalize_id(raw_id):
    value = str(raw_id).strip().replace(">", "").split()[0]
    if value.endswith(".npy"):
        value = value[:-4]
    if value.startswith("seq_"):
        value = value[4:]

    if "-" in value:
        pdb_id, chain = value.split("-", 1)
    elif "_" in value:
        pdb_id, chain = value.split("_", 1)
    elif len(value) >= 6:
        pdb_id, chain = value[:4], value[5:6]
    else:
        return value.lower()

    chain = chain[:1] if chain else "_"
    if chain in {"", "-", "_"}:
        chain = "_"
    return pdb_id.lower() + "-" + chain.upper()


def read_label_records(label_path):
    lines = Path(label_path).read_text().splitlines()
    records = OrderedDict()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if not line.startswith(">"):
            raise ValueError(f"Malformed label file {label_path} line {index + 1}: expected FASTA header")
        if index + 2 >= len(lines):
            raise ValueError(f"Malformed label file {label_path} line {index + 1}: incomplete 3-line record")
        header = line[1:].strip()
        sequence = lines[index + 1].strip()
        label = lines[index + 2].strip()
        if len(sequence) != len(label):
            raise ValueError(
                f"Length mismatch in {label_path}: {header} sequence={len(sequence)} label={len(label)}"
            )
        protein_id = normalize_id(header)
        records[protein_id] = {
            "header": header,
            "id": protein_id,
            "sequence": sequence,
            "label": label,
        }
        index += 3
    return records


def read_id_order(id_path):
    rows = []
    for line in Path(id_path).read_text().splitlines():
        value = line.strip()
        if value:
            rows.append((value, normalize_id(value)))
    return rows


def ordered_records(dataset_root, dataset_name):
    data_dir = Path(dataset_root) / dataset_name
    records = read_label_records(data_dir / LABEL_FILES[dataset_name])
    id_rows = read_id_order(data_dir / ID_FILES[dataset_name])

    ordered = []
    missing = []
    for raw_id, protein_id in id_rows:
        if protein_id not in records:
            missing.append(raw_id)
            continue
        item = dict(records[protein_id])
        item["raw_id"] = raw_id
        ordered.append(item)
    if missing:
        raise KeyError(f"{dataset_name}: missing labels for {len(missing)} IDs, examples: {missing[:10]}")
    return ordered


def write_fasta(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for item in records:
            handle.write(f">{item['id']}\n{item['sequence']}\n")


def parse_fasta_ids(path):
    ids = []
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            ids.append(normalize_id(line[1:]))
    return ids


def copy_dataset(raw_dataset, out_dataset, overwrite):
    raw_dataset = Path(raw_dataset)
    out_dataset = Path(out_dataset)
    if not raw_dataset.exists():
        raise FileNotFoundError(f"Raw dataset does not exist: {raw_dataset}")

    if out_dataset.exists():
        has_content = any(out_dataset.iterdir())
        if has_content and not overwrite:
            raise FileExistsError(
                f"Output dataset already exists and is not empty: {out_dataset}. "
                "Use --overwrite to replace it."
            )
        if overwrite:
            shutil.rmtree(out_dataset)

    ignore = shutil.ignore_patterns(".DS_Store", "__pycache__")
    shutil.copytree(raw_dataset, out_dataset, ignore=ignore)


def write_filtered_training_files(out_dataset, train_records, retained_ids):
    out_train = Path(out_dataset) / "training_data"
    retained_set = set(retained_ids)
    retained_records = [item for item in train_records if item["id"] in retained_set]

    with (out_train / ID_FILES["training_data"]).open("w") as handle:
        for item in retained_records:
            handle.write(item["raw_id"] + "\n")

    with (out_train / LABEL_FILES["training_data"]).open("w") as handle:
        for item in retained_records:
            handle.write(f">{item['header']}\n{item['sequence']}\n{item['label']}\n")

    ec_path = out_train / "training_PDB2EC1.npy"
    if ec_path.exists():
        ec_map = np.load(ec_path, allow_pickle=True).item()
        filtered = {key: value for key, value in ec_map.items() if normalize_id(key) in retained_set}
        np.save(ec_path, filtered)

    return retained_records


def write_removed_report(path, removed_records):
    with Path(path).open("w") as handle:
        handle.write("protein_id\theader\tlength\tpositive_residues\n")
        for item in removed_records:
            handle.write(
                "{}\t{}\t{}\t{}\n".format(
                    item["id"],
                    item["header"],
                    len(item["sequence"]),
                    item["label"].count("1"),
                )
            )


def run_cd_hit_2d(args, reference_fasta, candidate_fasta, output_fasta):
    cmd = [
        args.cd_hit_bin,
        "-i",
        str(reference_fasta),
        "-i2",
        str(candidate_fasta),
        "-o",
        str(output_fasta),
        "-c",
        str(args.identity),
        "-n",
        str(args.word_size),
        "-d",
        "0",
        "-T",
        str(args.threads),
        "-M",
        str(args.memory),
    ]
    log("[CD-HIT] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Build a CD-HIT filtered dataset by removing training proteins with "
            "sequence identity >= threshold to any test protein."
        )
    )
    parser.add_argument("--raw-dataset", default=str(DEFAULT_RAW_DATASET))
    parser.add_argument("--out-dataset", default=str(DEFAULT_OUT_DATASET))
    parser.add_argument("--cd-hit-bin", default="cd-hit-2d")
    parser.add_argument("--identity", type=float, default=0.4, help="CD-HIT sequence identity threshold")
    parser.add_argument("--word-size", type=int, default=2, help="CD-HIT word size; 2 is recommended for 40 percent identity")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--memory", type=int, default=0, help="CD-HIT memory limit in MB; 0 means unlimited")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Write FASTA files and commands, but do not run cd-hit-2d or copy/filter the dataset.",
    )
    args = parser.parse_args()

    raw_dataset = Path(args.raw_dataset).resolve()
    out_dataset = Path(args.out_dataset).resolve()
    prep_work_dir = out_dataset.parent / ".cdhit_work_tmp"
    if prep_work_dir.exists():
        shutil.rmtree(prep_work_dir)
    prep_work_dir.mkdir(parents=True, exist_ok=True)

    train_records = ordered_records(raw_dataset, "training_data")
    test_records = []
    seen_test_ids = set()
    for dataset_name in TEST_DATASETS:
        for item in ordered_records(raw_dataset, dataset_name):
            if item["id"] in seen_test_ids:
                continue
            seen_test_ids.add(item["id"])
            test_records.append(item)

    reference_fasta = prep_work_dir / "all_test_reference.fasta"
    candidate_fasta = prep_work_dir / "training_candidates.fasta"
    filtered_fasta = prep_work_dir / "training_filtered_lt40_to_tests.fasta"
    removed_tsv = prep_work_dir / "removed_train_ge40_to_tests.tsv"

    write_fasta(reference_fasta, test_records)
    write_fasta(candidate_fasta, train_records)

    if args.prepare_only:
        log("[PREPARE ONLY] FASTA files written:")
        log(f"  reference: {reference_fasta}")
        log(f"  candidate: {candidate_fasta}")
        log(
            "Run: {} -i {} -i2 {} -o {} -c {} -n {} -d 0 -T {} -M {}".format(
                args.cd_hit_bin,
                reference_fasta,
                candidate_fasta,
                filtered_fasta,
                args.identity,
                args.word_size,
                args.threads,
                args.memory,
            )
        )
        return

    run_cd_hit_2d(args, reference_fasta, candidate_fasta, filtered_fasta)
    retained_ids = parse_fasta_ids(filtered_fasta)
    retained_set = set(retained_ids)
    all_train_ids = [item["id"] for item in train_records]
    removed_records = [item for item in train_records if item["id"] not in retained_set]

    copy_dataset(raw_dataset, out_dataset, overwrite=args.overwrite)
    work_dir = out_dataset / "cdhit_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    summary_json = work_dir / "cdhit_filter_summary.json"
    write_fasta(work_dir / reference_fasta.name, test_records)
    write_fasta(work_dir / candidate_fasta.name, train_records)
    shutil.copy2(filtered_fasta, work_dir / filtered_fasta.name)
    write_removed_report(work_dir / removed_tsv.name, removed_records)
    retained_records = write_filtered_training_files(out_dataset, train_records, retained_ids)

    summary = {
        "raw_dataset": str(raw_dataset),
        "out_dataset": str(out_dataset),
        "identity_threshold": args.identity,
        "comparison": "remove training sequences with identity >= threshold to any test sequence",
        "test_reference_datasets": TEST_DATASETS,
        "test_reference_unique_ids": len(test_records),
        "test_reference_unique_sequences": len({item["sequence"] for item in test_records}),
        "training_before": len(train_records),
        "training_after": len(retained_records),
        "training_removed": len(removed_records),
        "retained_fasta": str(work_dir / filtered_fasta.name),
        "removed_report": str(work_dir / removed_tsv.name),
        "cd_hit_command": {
            "bin": args.cd_hit_bin,
            "identity": args.identity,
            "word_size": args.word_size,
            "threads": args.threads,
            "memory": args.memory,
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    log("[DONE] CD-HIT filtered dataset written.")
    log(f"  raw dataset: {raw_dataset}")
    log(f"  output dataset: {out_dataset}")
    log(f"  test reference unique IDs: {len(test_records)}")
    log(f"  test reference unique sequences: {len({item['sequence'] for item in test_records})}")
    log(f"  training before: {len(all_train_ids)}")
    log(f"  training after: {len(retained_records)}")
    log(f"  training removed: {len(removed_records)}")
    log(f"  summary: {summary_json}")
    log(f"  removed list: {work_dir / removed_tsv.name}")


if __name__ == "__main__":
    main()
