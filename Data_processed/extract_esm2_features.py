#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


DATASETS = ["training_data", "NN", "HA_superfamily", "EF_superfamily", "PC", "EF_fold"]
DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = DEFAULT_PROJECT_ROOT / "Dataset" / "raw_dataset"
try:
    from server_model_paths import ESM2_T33_650M_UR50D
except ImportError:
    ESM2_T33_650M_UR50D = Path("/home/liuxuan/liuxuan/models/esm2_t33_650M_UR50D")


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
    return dataset_dir / ("test-" + dataset_name + "_id.txt")


def label_file(dataset_dir, dataset_name):
    if dataset_name == "training_data":
        return dataset_dir / "training_label.txt"
    return dataset_dir / (dataset_name + "_enzyme_label.txt")


def read_ids(dataset_dir, dataset_name):
    return [normalize_id(line) for line in id_file(dataset_dir, dataset_name).read_text().splitlines() if line.strip()]


def read_label_sequences(dataset_dir, dataset_name):
    lines = label_file(dataset_dir, dataset_name).read_text().splitlines()
    sequences = {}
    idx = 0
    while idx < len(lines):
        if lines[idx].startswith(">"):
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


def residue_positions(input_ids, attention_mask, tokenizer):
    special_ids = {
        tokenizer.cls_token_id,
        tokenizer.eos_token_id,
        tokenizer.pad_token_id,
        tokenizer.mask_token_id,
    }
    return [
        idx
        for idx, (token_id, mask) in enumerate(zip(input_ids.tolist(), attention_mask.tolist()))
        if mask and token_id not in special_ids
    ]


@torch.no_grad()
def embed_sequence(sequence, tokenizer, model, device, max_length):
    chunk_size = max_length - 2
    chunks = []
    for start in range(0, len(sequence), chunk_size):
        chunk = sequence[start : start + chunk_size]
        encoded = tokenizer(chunk, return_tensors="pt", add_special_tokens=True, truncation=False)
        encoded = {key: value.to(device) for key, value in encoded.items()}
        output = model(**encoded)
        hidden = output.last_hidden_state[0].detach().cpu()
        keep = residue_positions(encoded["input_ids"][0].cpu(), encoded["attention_mask"][0].cpu(), tokenizer)
        chunks.append(hidden[keep])
    embedding = torch.cat(chunks, dim=0)
    if embedding.shape[0] != len(sequence):
        raise ValueError("ESM2 embedding length {} != sequence length {}".format(embedding.shape[0], len(sequence)))
    return embedding.numpy().astype(np.float32)


def extract_dataset(args, dataset_name, tokenizer, model, device):
    dataset_dir = Path(args.dataset_root) / dataset_name
    ids = read_ids(dataset_dir, dataset_name)
    sequences = read_label_sequences(dataset_dir, dataset_name)
    out_dir = Path(args.out_root) / dataset_name / "esm2_raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    failures = []
    seen = set()
    for protein_id in tqdm(ids, desc=dataset_name):
        if protein_id in seen:
            continue
        seen.add(protein_id)
        out_path = out_dir / (protein_id + ".npy")
        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            sequence = sequences[protein_id]
            np.save(out_path, embed_sequence(sequence, tokenizer, model, device, args.max_length))
            written += 1
        except Exception as exc:
            failures.append("{}\t{}".format(protein_id, exc))
    return {"dataset": dataset_name, "ids": len(ids), "unique": len(seen), "written": written, "skipped": skipped, "failures": failures}


def main():
    parser = argparse.ArgumentParser(description="Extract missing ESM2 residue embeddings for CatRes-GraphPLM datasets.")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--out-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--model-path", default=str(ESM2_T33_650M_UR50D))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    device = choose_device(args.device)
    print("Dataset root:", Path(args.dataset_root).resolve())
    print("Output root:", Path(args.out_root).resolve())
    print("ESM2 model:", Path(args.model_path).resolve())
    print("Device:", device)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModel.from_pretrained(args.model_path, local_files_only=True).to(device)
    model.eval()

    summary = []
    failures = []
    for dataset_name in args.datasets:
        result = extract_dataset(args, dataset_name, tokenizer, model, device)
        summary.append({key: result[key] for key in ["dataset", "ids", "unique", "written", "skipped"]})
        failures.extend("{}\t{}".format(dataset_name, item) for item in result["failures"])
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
    (out_root / "esm2_extract_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if failures:
        fail_path = out_root / "esm2_failed.tsv"
        fail_path.write_text("\n".join(failures) + "\n", encoding="utf-8")
        print("Failures:", fail_path)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
