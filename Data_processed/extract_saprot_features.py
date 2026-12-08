import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


DATASETS = ["training_data", "NN", "HA_superfamily", "EF_superfamily", "PC", "EF_fold"]
AA_SET = set("ACDEFGHIKLMNPQRSTVWYBXZUO")
DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = DEFAULT_PROJECT_ROOT / "Dataset" / "raw_dataset"
try:
    from server_model_paths import FOLDSEEK_BIN, SAPROT_650M_PDB
except ImportError:
    FOLDSEEK_BIN = Path("/home/liuxuan/liuxuan/models/foldseek-prebuilt/bin/foldseek")
    SAPROT_650M_PDB = Path("/home/liuxuan/liuxuan/models/SaProt_650M_PDB")

DEFAULT_MODEL_PATH = SAPROT_650M_PDB
DEFAULT_FOLDSEEK_BIN = FOLDSEEK_BIN


def normalize_id(raw_id):
    raw_id = raw_id.strip().replace(">", "").split()[0]
    if not raw_id:
        raise ValueError("empty protein id")
    if "-" in raw_id:
        pdb_id, chain = raw_id.split("-", 1)
    elif "_" in raw_id:
        pdb_id, chain = raw_id.split("_", 1)
    else:
        pdb_id, chain = raw_id[:4], raw_id[5:6]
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
    path = id_file(dataset_dir, dataset_name)
    return [normalize_id(line) for line in path.read_text().splitlines() if line.strip()]


def read_label_sequences(dataset_dir, dataset_name):
    path = label_file(dataset_dir, dataset_name)
    lines = path.read_text().splitlines()
    sequences = {}
    for idx, line in enumerate(lines):
        if line.startswith(">"):
            protein_id = normalize_id(line)
            sequences[protein_id] = lines[idx + 1].strip()
    return sequences


def candidate_pdb_paths(dataset_dir, protein_id):
    pdb_id, chain_id = protein_id.split("-", 1)
    stems = [
        protein_id,
        pdb_id + "_" + chain_id,
        pdb_id.upper() + "-" + chain_id,
        pdb_id.upper() + "_" + chain_id,
    ]
    paths = []
    for stem in stems:
        paths.append(dataset_dir / "PDB" / "SavechainPDB" / (stem + ".pdb"))
    for stem in [pdb_id, pdb_id.upper()]:
        paths.append(dataset_dir / "PDB" / (stem + ".pdb"))
        paths.append(dataset_dir / "PDB" / (stem + ".pdb.gz"))
    return paths


def resolve_pdb_path(dataset_dir, protein_id):
    for path in candidate_pdb_paths(dataset_dir, protein_id):
        if path.exists() and path.stat().st_size > 0:
            return path
    return None


def parse_foldseek_tsv(path):
    if not path.exists():
        return None
    for line in path.read_text(errors="ignore").splitlines():
        parts = line.strip().split("\t")
        for part in reversed(parts):
            token = part.strip()
            if token and all(ch.isalpha() or ch == "#" for ch in token):
                return token.lower()
    return None


def run_foldseek(foldseek_bin, pdb_path, length):
    if shutil.which(foldseek_bin) is None:
        raise RuntimeError("foldseek executable not found: {}".format(foldseek_bin))

    with tempfile.TemporaryDirectory() as tmp:
        out_tsv = Path(tmp) / "3di.tsv"
        commands = [
            [foldseek_bin, "structureto3didescriptor", str(pdb_path), str(out_tsv), "--threads", "1"],
            [foldseek_bin, "structureto3didescriptor", "-v", "0", str(pdb_path), str(out_tsv)],
        ]
        last_error = None
        for command in commands:
            try:
                subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                token = parse_foldseek_tsv(out_tsv)
                if token:
                    if len(token) >= length:
                        return token[:length]
                    return token + "#" * (length - len(token))
            except Exception as exc:
                last_error = exc
        raise RuntimeError("foldseek failed for {}: {}".format(pdb_path, last_error))


def get_foldseek_3di(args, dataset_name, protein_id, pdb_path, sequence_length):
    cache_dir = Path(args.foldseek_cache_root) / dataset_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / (protein_id + ".3di")
    if cache_path.exists() and not args.overwrite_3di:
        token = cache_path.read_text().strip().lower()
        if len(token) == sequence_length:
            return token

    token = run_foldseek(args.foldseek_bin, pdb_path, sequence_length)
    cache_path.write_text(token + "\n")
    return token


def build_saprot_tokens(sequence, foldseek_3di, allow_unknown_structure):
    if len(sequence) != len(foldseek_3di):
        raise ValueError("sequence length {} != Foldseek 3Di length {}".format(len(sequence), len(foldseek_3di)))
    if "#" in foldseek_3di and not allow_unknown_structure:
        raise ValueError("Foldseek 3Di contains '#'; pass --allow-unknown-structure to keep padded unknown tokens")

    tokens = []
    for aa, di in zip(sequence, foldseek_3di):
        aa = aa.upper()
        if aa not in AA_SET:
            aa = "X"
        tokens.append(aa + di.lower())
    return " ".join(tokens)


def residue_token_indices(input_ids, attention_mask, tokenizer):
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
def extract_chunk(sequence, foldseek_3di, tokenizer, model, device, max_length, allow_unknown_structure):
    saprot_input = build_saprot_tokens(sequence, foldseek_3di, allow_unknown_structure)
    encoded = tokenizer(
        saprot_input,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=False,
    )
    if encoded["input_ids"].shape[1] > max_length:
        raise ValueError("chunk token length {} exceeds max length {}".format(encoded["input_ids"].shape[1], max_length))
    encoded = {key: value.to(device) for key, value in encoded.items()}
    output = model(**encoded)
    hidden = output.last_hidden_state[0].detach().cpu()
    keep = residue_token_indices(encoded["input_ids"][0].cpu(), encoded["attention_mask"][0].cpu(), tokenizer)
    return hidden[keep].contiguous()


@torch.no_grad()
def extract_residue_embedding(sequence, foldseek_3di, tokenizer, model, device, max_length, allow_unknown_structure):
    chunk_size = max_length - 2
    chunks = []
    for start in range(0, len(sequence), chunk_size):
        end = min(start + chunk_size, len(sequence))
        chunks.append(
            extract_chunk(
                sequence[start:end],
                foldseek_3di[start:end],
                tokenizer,
                model,
                device,
                max_length,
                allow_unknown_structure,
            )
        )
    residue_embedding = torch.cat(chunks, dim=0)
    if residue_embedding.shape[0] != len(sequence):
        raise ValueError(
            "SaProt embedding length {} != sequence length {}".format(residue_embedding.shape[0], len(sequence))
        )
    return residue_embedding.numpy().astype(np.float32)


def choose_device(device_name):
    if device_name != "auto":
        return torch.device(device_name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def extract_dataset(args, dataset_name, tokenizer, model, device):
    dataset_dir = Path(args.dataset_root) / dataset_name
    sequences = read_label_sequences(dataset_dir, dataset_name)
    ids = read_ids(dataset_dir, dataset_name)
    out_dir = Path(args.out_root) / dataset_name / "saprot_raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    failures = []
    written = 0
    skipped = 0
    for protein_id in tqdm(ids, desc=dataset_name):
        out_path = out_dir / (protein_id + ".npy")
        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            sequence = sequences[protein_id]
            pdb_path = resolve_pdb_path(dataset_dir, protein_id)
            if pdb_path is None:
                if not args.allow_unknown_structure:
                    raise FileNotFoundError("missing PDB chain file")
                foldseek_3di = "#" * len(sequence)
            else:
                foldseek_3di = get_foldseek_3di(args, dataset_name, protein_id, pdb_path, len(sequence))
            residue_embedding = extract_residue_embedding(
                sequence,
                foldseek_3di,
                tokenizer,
                model,
                device,
                args.max_length,
                args.allow_unknown_structure,
            )
            np.save(out_path, residue_embedding)
            written += 1
        except Exception as exc:
            failures.append("{}\t{}".format(protein_id, exc))

    return {"dataset": dataset_name, "ids": len(ids), "written": written, "skipped": skipped, "failures": failures}


def main():
    parser = argparse.ArgumentParser(description="Extract SaProt residue embeddings for CatRes-GraphPLM SCREEN data.")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT), help="CatRes-GraphPLM raw dataset directory")
    parser.add_argument("--out-root", default=str(DEFAULT_DATASET_ROOT), help="Output root; writes <out-root>/<split>/saprot_raw/*.npy")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Local SaProt_650M_PDB model path")
    parser.add_argument("--foldseek-bin", default=str(DEFAULT_FOLDSEEK_BIN))
    parser.add_argument("--foldseek-cache-root", default=str(DEFAULT_PROJECT_ROOT / "Data_processed" / "saprot_3di_cache"))
    parser.add_argument("--device", default="auto", help="auto, cuda, mps, or cpu")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing saprot_raw npy files")
    parser.add_argument("--overwrite-3di", action="store_true", help="Regenerate cached Foldseek 3Di tokens")
    parser.add_argument("--allow-unknown-structure", action="store_true", help="Allow padded '#' Foldseek structure tokens")
    args = parser.parse_args()

    device = choose_device(args.device)
    print("Dataset root:", Path(args.dataset_root).resolve())
    print("Output root:", Path(args.out_root).resolve())
    print("SaProt model:", Path(args.model_path).resolve())
    print("Foldseek cache:", Path(args.foldseek_cache_root).resolve())
    print("Device:", device)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModel.from_pretrained(args.model_path, local_files_only=True).to(device)
    model.eval()

    summary = []
    all_failures = []
    for dataset_name in args.datasets:
        result = extract_dataset(args, dataset_name, tokenizer, model, device)
        summary.append({key: result[key] for key in ["dataset", "ids", "written", "skipped"]})
        all_failures.extend("{}\t{}".format(dataset_name, item) for item in result["failures"])
        print(
            "{dataset}: ids={ids}, written={written}, skipped={skipped}, failures={failures}".format(
                dataset=result["dataset"],
                ids=result["ids"],
                written=result["written"],
                skipped=result["skipped"],
                failures=len(result["failures"]),
            )
        )

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "saprot_extract_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Summary:", summary_path)

    if all_failures:
        fail_path = out_root / "saprot_failed.tsv"
        fail_path.write_text("\n".join(all_failures) + "\n", encoding="utf-8")
        print("Failures:", fail_path)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
