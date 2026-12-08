#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np
import torch
from tqdm import tqdm
from transformers import T5EncoderModel, T5Tokenizer

try:
    from server_model_paths import PROTT5_XL_UNIREF50
except ImportError:
    PROTT5_XL_UNIREF50 = Path("/home/liuxuan/liuxuan/models/prot_t5_xl_uniref50")


DATASETS = ["training_data", "NN", "HA_superfamily", "EF_superfamily", "PC", "EF_fold"]
DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[1] / "Dataset" / "raw_dataset"
AA_NORMALIZE = re.compile(r"[UZOB]")


def normalize_id(raw_id):
    value = raw_id.strip().replace(">", "").split()[0]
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


def id_file(dataset_dir, dataset_name):
    if dataset_name == "training_data":
        return dataset_dir / "training_id_withEC.txt"
    return dataset_dir / f"test-{dataset_name}_id.txt"


def label_file(dataset_dir, dataset_name):
    if dataset_name == "training_data":
        return dataset_dir / "training_label.txt"
    return dataset_dir / f"{dataset_name}_enzyme_label.txt"


def read_ids(dataset_dir, dataset_name):
    return [normalize_id(line) for line in id_file(dataset_dir, dataset_name).read_text().splitlines() if line.strip()]


def read_sequences(dataset_dir, dataset_name):
    lines = label_file(dataset_dir, dataset_name).read_text().splitlines()
    sequences = {}
    idx = 0
    while idx < len(lines):
        if lines[idx].startswith(">") and idx + 1 < len(lines):
            sequences.setdefault(normalize_id(lines[idx]), lines[idx + 1].strip())
            idx += 3
        else:
            idx += 1
    return sequences


def choose_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def prot5_input(sequence):
    sequence = AA_NORMALIZE.sub("X", sequence)
    return " ".join(sequence)


@torch.no_grad()
def embed_sequence(sequence, tokenizer, model, device, max_length):
    chunk_size = max_length - 2
    residue_chunks = []
    for start in range(0, len(sequence), chunk_size):
        chunk = sequence[start : start + chunk_size]
        encoded = tokenizer(
            prot5_input(chunk),
            add_special_tokens=True,
            padding=False,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        output = model(**encoded)
        hidden = output.last_hidden_state[0].detach().cpu()
        residue_chunks.append(hidden[: len(chunk)])
    residue = torch.cat(residue_chunks, dim=0)
    if residue.shape[0] != len(sequence):
        raise ValueError(f"Prot5 embedding length {residue.shape[0]} != sequence length {len(sequence)}")
    residue_np = residue.numpy().astype(np.float32)
    protein_np = residue_np.mean(axis=0).astype(np.float32)
    return residue_np, protein_np


def write_h5_dataset(handle, key, value, overwrite):
    if key in handle:
        if not overwrite:
            return "exists"
        del handle[key]
    handle.create_dataset(key, data=value, compression="gzip")
    return "written"


def extract_dataset(args, dataset_name, tokenizer, model, device):
    dataset_dir = Path(args.dataset_root) / dataset_name
    ids = read_ids(dataset_dir, dataset_name)
    sequences = read_sequences(dataset_dir, dataset_name)
    out_dir = Path(args.out_root) / dataset_name / "Prot5"
    out_dir.mkdir(parents=True, exist_ok=True)
    residue_path = out_dir / "train_per_residue_embeddings.h5"
    protein_path = out_dir / "train_per_protein_embeddings.h5"

    written = 0
    skipped = 0
    failures = []
    seen = set()
    with h5py.File(residue_path, "a") as residue_h5, h5py.File(protein_path, "a") as protein_h5:
        for protein_id in tqdm(ids, desc=dataset_name):
            if protein_id in seen:
                continue
            seen.add(protein_id)
            if protein_id in residue_h5 and protein_id in protein_h5 and not args.overwrite:
                skipped += 1
                continue
            try:
                sequence = sequences[protein_id]
                residue_emb, protein_emb = embed_sequence(sequence, tokenizer, model, device, args.max_length)
                write_h5_dataset(residue_h5, protein_id, residue_emb, args.overwrite)
                write_h5_dataset(protein_h5, protein_id, protein_emb, args.overwrite)
                written += 1
            except Exception as exc:
                failures.append(f"{protein_id}\t{exc}")

    return {
        "dataset": dataset_name,
        "ids": len(ids),
        "unique": len(seen),
        "written": written,
        "skipped": skipped,
        "failures": failures,
    }


def main():
    parser = argparse.ArgumentParser(description="Extract ProtT5 residue/protein embeddings into Dataset/*/Prot5 HDF5 files.")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--out-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--model-path", default=str(PROTT5_XL_UNIREF50), help="Local ProtT5 model directory")
    parser.add_argument("--device", default="auto", help="auto, cuda, mps, or cpu")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    device = choose_device(args.device)
    print("Dataset root:", Path(args.dataset_root).resolve())
    print("Output root:", Path(args.out_root).resolve())
    print("ProtT5 model:", Path(args.model_path).resolve())
    print("Device:", device)

    tokenizer = T5Tokenizer.from_pretrained(args.model_path, do_lower_case=False, local_files_only=True)
    model = T5EncoderModel.from_pretrained(args.model_path, local_files_only=True).to(device)
    model.eval()
    if device.type == "cuda":
        model.half()

    summary = []
    failures = []
    for dataset_name in args.datasets:
        result = extract_dataset(args, dataset_name, tokenizer, model, device)
        summary.append({key: result[key] for key in ["dataset", "ids", "unique", "written", "skipped"]})
        failures.extend(f"{dataset_name}\t{item}" for item in result["failures"])
        print(
            "{dataset}: ids={ids}, unique={unique}, written={written}, skipped={skipped}, failures={failures}".format(
                dataset=result["dataset"],
                ids=result["ids"],
                unique=result["unique"],
                written=result["written"],
                skipped=result["skipped"],
                failures=len(result["failures"]),
            )
        )

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "prot5_extract_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if failures:
        fail_path = out_root / "prot5_failed.tsv"
        fail_path.write_text("\n".join(failures) + "\n", encoding="utf-8")
        print("Failures:", fail_path)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
