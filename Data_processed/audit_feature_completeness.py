#!/usr/bin/env python3
import argparse
import shutil
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


DATASETS = ["training_data", "EF_fold", "EF_superfamily", "HA_superfamily", "NN", "PC"]
DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = DEFAULT_PROJECT_ROOT / "Dataset" / "raw_dataset"
EXPECTED_RECORDS = {
    "training_data": 1055,
    "EF_fold": 189,
    "EF_superfamily": 236,
    "HA_superfamily": 282,
    "NN": 163,
    "PC": 81,
}

FEATURE_DIRS = [
    ("seqfea", "seqfea", [".npy"]),
    ("hhm_raw", "hhm", [".hhm"]),
    ("hhm_processed", "hhm/processed_hhm", [".npy"]),
    ("atom_raw", "Atom_feas", [".csv.pkl"]),
    ("atom_processed", "Atom_feas/processed_atomfea", [".npy"]),
    ("atom_matched", "Atom_feas/matched_atomfea", [".npy"]),
    ("contact_map", "contact_map", [".npy"]),
    ("pssm_raw", "pssm", [".pssm"]),
    ("pssm_processed", "pssm/processed_pssm", [".npy"]),
    ("saprot_raw", "saprot_raw", [".npy"]),
    ("pdb_savechain", "PDB/SavechainPDB", [".pdb"]),
    ("esm2_raw", "esm2_raw", [".npy"]),
]


def normalize_id(raw_id):
    value = raw_id.strip().replace(">", "").split()[0]
    if not value:
        return ""
    if "-" in value:
        pdb_id, chain = value.split("-", 1)
    elif "_" in value:
        pdb_id, chain = value.split("_", 1)
    elif len(value) >= 6:
        pdb_id, chain = value[:4], value[5]
    else:
        return value.lower()
    chain = chain[:1] if chain else "_"
    if chain in {"", "-", "_"}:
        chain = "_"
    return pdb_id.lower() + "-" + chain.upper()


def id_path(dataset_root, dataset_name):
    dataset_dir = dataset_root / dataset_name
    if dataset_name == "training_data":
        return dataset_dir / "training_id_withEC.txt"
    return dataset_dir / ("test-" + dataset_name + "_id.txt")


def label_path(dataset_root, dataset_name):
    dataset_dir = dataset_root / dataset_name
    if dataset_name == "training_data":
        return dataset_dir / "training_label.txt"
    return dataset_dir / (dataset_name + "_enzyme_label.txt")


def read_id_lines(path):
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def read_label_records(path):
    records = []
    if not path.exists():
        return records
    lines = path.read_text().splitlines()
    idx = 0
    while idx < len(lines):
        if not lines[idx].startswith(">"):
            idx += 1
            continue
        header = lines[idx][1:].strip()
        sequence = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
        label = lines[idx + 2].strip() if idx + 2 < len(lines) else ""
        records.append(
            {
                "raw_id": header,
                "id": normalize_id(header),
                "sequence": sequence,
                "label": label,
                "text": ">{}\n{}\n{}\n".format(header, sequence, label),
            }
        )
        idx += 3
    return records


def first_record_by_id(records):
    by_id = {}
    for record in records:
        by_id.setdefault(record["id"], record)
    return by_id


def timestamped_backup(path):
    if not path.exists():
        return None
    backup = path.with_name(path.name + ".bak_repair_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    shutil.copyfile(path, backup)
    return backup


def write_if_changed(path, content, repair):
    old = path.read_text() if path.exists() else None
    if old == content:
        return "unchanged"
    if not repair:
        return "would_update"
    timestamped_backup(path)
    path.write_text(content)
    return "updated"


def desired_training_records(dataset_root):
    dataset_dir = dataset_root / "training_data"
    current_records = read_label_records(dataset_dir / "training_label.txt")
    backup_label = dataset_dir / "training_label.txt.bak_20260611_163247"
    backup_id = dataset_dir / "training_id_withEC.txt.bak_20260611_163247"

    if backup_id.exists() and backup_label.exists():
        desired_lines = read_id_lines(backup_id)
        current_by_id = first_record_by_id(current_records)
        backup_by_id = first_record_by_id(read_label_records(backup_label))
        records = []
        missing_labels = []
        for raw_id in desired_lines:
            protein_id = normalize_id(raw_id)
            record = current_by_id.get(protein_id) or backup_by_id.get(protein_id)
            if record is None:
                missing_labels.append(protein_id)
                continue
            records.append(record)
        return desired_lines, records, missing_labels

    desired_lines = [record["raw_id"] for record in current_records]
    return desired_lines, current_records, []


def desired_dataset_records(dataset_root, dataset_name):
    if dataset_name == "training_data":
        return desired_training_records(dataset_root)
    records = read_label_records(label_path(dataset_root, dataset_name))
    return [record["raw_id"] for record in records], records, []


def repair_dataset_text(dataset_root, dataset_name, repair):
    desired_lines, records, missing_labels = desired_dataset_records(dataset_root, dataset_name)
    id_status = write_if_changed(id_path(dataset_root, dataset_name), "\n".join(desired_lines) + "\n", repair)
    label_status = "unchanged"
    if dataset_name == "training_data" and records:
        label_status = write_if_changed(
            label_path(dataset_root, dataset_name),
            "".join(record["text"] for record in records),
            repair,
        )
        ec_backup = dataset_root / "training_data" / "training_PDB2EC1.npy.bak_20260611_163247"
        ec_path = dataset_root / "training_data" / "training_PDB2EC1.npy"
        if repair and ec_backup.exists():
            timestamped_backup(ec_path)
            shutil.copyfile(ec_backup, ec_path)
    return id_status, label_status, missing_labels


def feature_file_ids(directory, suffixes):
    result = defaultdict(list)
    if not directory.exists():
        return result
    for path in directory.iterdir():
        if not path.is_file() or path.name.startswith("."):
            continue
        stem = None
        for suffix in suffixes:
            if path.name.endswith(suffix):
                stem = path.name[: -len(suffix)]
                break
        if stem is None:
            continue
        if stem.startswith("seq_"):
            stem = stem[4:]
        result[normalize_id(stem)].append(path.name)
    return result


def h5_key_ids(path):
    if not path.exists():
        return set(), "missing"
    try:
        import h5py  # type: ignore

        with h5py.File(path, "r") as handle:
            return {normalize_id(key) for key in handle.keys()}, "ok"
    except Exception:
        pass
    try:
        output = subprocess.check_output(["h5dump", "-n", str(path)], text=True, stderr=subprocess.DEVNULL)
    except Exception as exc:
        return set(), "skipped: {}".format(exc)
    ids = set()
    for line in output.splitlines():
        line = line.strip()
        if line.startswith("dataset"):
            ids.add(normalize_id(line.split("/", 1)[1]))
    return ids, "ok"


def audit_dataset(dataset_root, dataset_name):
    id_lines = read_id_lines(id_path(dataset_root, dataset_name))
    label_records = read_label_records(label_path(dataset_root, dataset_name))
    desired_lines, desired_records, missing_labels = desired_dataset_records(dataset_root, dataset_name)
    desired_ids = {normalize_id(line) for line in desired_lines}
    label_ids = [record["id"] for record in label_records]
    duplicate_label_ids = [protein_id for protein_id, count in Counter(label_ids).items() if count > 1]

    rows = []
    for feature_name, rel_dir, suffixes in FEATURE_DIRS:
        ids_by_file = feature_file_ids(dataset_root / dataset_name / rel_dir, suffixes)
        have_ids = set(ids_by_file)
        rows.append(
            {
                "feature": feature_name,
                "files": sum(len(names) for names in ids_by_file.values()),
                "unique": len(have_ids),
                "missing": sorted(desired_ids - have_ids),
                "extra": sorted(have_ids - desired_ids),
                "duplicates": sorted(protein_id for protein_id, names in ids_by_file.items() if len(names) > 1),
                "status": "ok",
            }
        )

    prot5_path = dataset_root / dataset_name / "Prot5" / "train_per_residue_embeddings.h5"
    prot5_ids, prot5_status = h5_key_ids(prot5_path)
    rows.append(
        {
            "feature": "prot5_h5_keys",
            "files": 1 if prot5_path.exists() else 0,
            "unique": len(prot5_ids),
            "missing": sorted(desired_ids - prot5_ids),
            "extra": sorted(prot5_ids - desired_ids),
            "duplicates": [],
            "status": prot5_status,
        }
    )

    return {
        "dataset": dataset_name,
        "expected_records": EXPECTED_RECORDS.get(dataset_name),
        "id_lines": len(id_lines),
        "id_unique": len({normalize_id(line) for line in id_lines}),
        "label_headers": len(label_records),
        "label_unique": len(set(label_ids)),
        "desired_records": len(desired_records),
        "desired_unique": len(desired_ids),
        "missing_labels": missing_labels,
        "duplicate_label_ids": duplicate_label_ids,
        "features": rows,
    }


def print_audit(results):
    print("DATASET\texpected_records\tid_lines\tid_unique\tlabel_headers\tlabel_unique\tdesired_records\tdesired_unique\tduplicate_label_ids")
    for result in results:
        print(
            "{dataset}\t{expected_records}\t{id_lines}\t{id_unique}\t{label_headers}\t{label_unique}\t{desired_records}\t{desired_unique}\t{dups}".format(
                dataset=result["dataset"],
                expected_records=result["expected_records"],
                id_lines=result["id_lines"],
                id_unique=result["id_unique"],
                label_headers=result["label_headers"],
                label_unique=result["label_unique"],
                desired_records=result["desired_records"],
                desired_unique=result["desired_unique"],
                dups=len(result["duplicate_label_ids"]),
            )
        )
    print("\nFEATURES")
    print("dataset\tfeature\tstatus\tfiles\tunique\tmissing\textra\tduplicates")
    for result in results:
        for row in result["features"]:
            print(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}".format(
                    result["dataset"],
                    row["feature"],
                    row["status"],
                    row["files"],
                    row["unique"],
                    len(row["missing"]),
                    len(row["extra"]),
                    len(row["duplicates"]),
                )
            )
            if row["missing"]:
                print("  missing examples: " + ",".join(row["missing"][:20]))
            if row["extra"]:
                print("  extra examples: " + ",".join(row["extra"][:20]))


def print_fill_commands():
    print("\nSuggested fill commands:")
    print("python3 Data_processed/audit_feature_completeness.py --dataset-root Dataset/raw_dataset --repair")
    print(
        "python3 Data_processed/download_missing_pdbs.py --dataset-root Dataset/raw_dataset "
        "--datasets training_data EF_fold EF_superfamily HA_superfamily NN PC --include-pc --single-chain-remap"
    )
    print(
        "python3 Data_processed/extract_cpu_features.py --dataset-root Dataset/raw_dataset "
        "--datasets training_data EF_fold EF_superfamily HA_superfamily NN PC --include-contact-map"
    )
    print(
        "python3 Data_processed/place_result_pssm_hhm.py --dataset-root Dataset/raw_dataset --result-root Dataset/raw_dataset/result"
    )
    print(
        "python3 Data_processed/extract_esm2_features.py --dataset-root Dataset/raw_dataset --out-root Dataset/raw_dataset "
        "--datasets training_data EF_fold EF_superfamily HA_superfamily NN PC"
    )
    print(
        "python3 Data_processed/extract_saprot_features.py --dataset-root Dataset/raw_dataset --out-root Dataset/raw_dataset "
        "--datasets training_data EF_fold EF_superfamily HA_superfamily NN PC --allow-unknown-structure"
    )


def main():
    parser = argparse.ArgumentParser(description="Audit CatRes-GraphPLM raw dataset counts and optionally repair ID/label text files.")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--repair", action="store_true", help="rewrite id files from label headers and restore training_data to 1055 records")
    parser.add_argument("--commands", action="store_true", help="print commands for filling missing feature files")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    for dataset_name in args.datasets:
        if args.repair:
            id_status, label_status, missing_labels = repair_dataset_text(dataset_root, dataset_name, repair=True)
            print("{} repair: id={}, label={}, missing_labels={}".format(dataset_name, id_status, label_status, len(missing_labels)))
        else:
            id_status, label_status, missing_labels = repair_dataset_text(dataset_root, dataset_name, repair=False)
            if id_status == "would_update" or label_status == "would_update" or missing_labels:
                print("{} pending repair: id={}, label={}, missing_labels={}".format(dataset_name, id_status, label_status, len(missing_labels)))

    results = [audit_dataset(dataset_root, dataset_name) for dataset_name in args.datasets]
    print_audit(results)
    if args.commands:
        print_fill_commands()


if __name__ == "__main__":
    main()
