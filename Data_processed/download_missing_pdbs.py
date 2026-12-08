import argparse
import gzip
import shutil
import time
import http.client
import urllib.error
import urllib.request
from pathlib import Path


DATASETS = ["training_data", "NN", "HA_superfamily", "EF_superfamily", "EF_fold"]
ALL_DATASETS = DATASETS + ["PC"]
DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[1] / "Dataset" / "raw_dataset"
OBSOLETE_PDB_REPLACEMENTS = {
    "1qla": "2bs2",
}


def normalize_id(raw_id, training=False):
    raw_id = raw_id.strip()
    if not raw_id:
        raise ValueError("empty protein id")
    raw_id = raw_id.split()[0]
    if training:
        if "-" in raw_id:
            pdb_id, chain = raw_id.split("-", 1)
        elif "_" in raw_id:
            pdb_id, chain = raw_id.split("_", 1)
        else:
            pdb_id, chain = raw_id[:4], raw_id[5:6]
        return pdb_id.lower() + "-" + chain.upper()
    if "-" in raw_id:
        pdb_id, chain = raw_id.split("-", 1)
    else:
        pdb_id, chain = raw_id.split("_", 1)
    return pdb_id.lower() + "-" + chain.upper()


def dataset_id_file(dataset_dir, dataset_name):
    if dataset_name == "training_data":
        return dataset_dir / "training_id_withEC.txt"
    return dataset_dir / ("test-" + dataset_name + "_id.txt")


def load_ids(dataset_root, dataset_name):
    dataset_dir = dataset_root / dataset_name
    id_file = dataset_id_file(dataset_dir, dataset_name)
    training = dataset_name == "training_data"
    return [normalize_id(line, training) for line in id_file.read_text().splitlines() if line.strip()]


def candidate_names(seq_id, suffix):
    pdb_id, chain_id = seq_id.split("-")
    stems = [
        seq_id,
        pdb_id + "_" + chain_id,
        pdb_id.upper() + "-" + chain_id,
        pdb_id.upper() + "_" + chain_id,
    ]
    return [stem + suffix for stem in stems]


def find_existing(path_dir, names):
    for name in names:
        path = path_dir / name
        if path.exists() and path.stat().st_size > 0:
            return path
    return None


def find_raw_pdb(pdb_id, pdb_dir):
    names = [
        pdb_id + ".pdb.gz",
        pdb_id + ".pdb",
        pdb_id.upper() + ".pdb.gz",
        pdb_id.upper() + ".pdb",
    ]
    return find_existing(pdb_dir, names)


def find_savechain(seq_id, save_dir):
    return find_existing(save_dir, candidate_names(seq_id, ".pdb"))


def canonicalize_existing_savechain(seq_id, save_dir):
    existing = find_savechain(seq_id, save_dir)
    canonical = save_dir / (seq_id + ".pdb")
    if existing is None:
        return None, "missing"
    if existing == canonical:
        return canonical, "canonical"
    save_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(existing, canonical)
    return canonical, "canonicalized from {}".format(existing.name)


def download_raw_pdb(pdb_id, pdb_dir, retries=3, sleep_seconds=0.5):
    pdb_dir.mkdir(parents=True, exist_ok=True)
    out_path = pdb_dir / (pdb_id + ".pdb.gz")
    existing = find_raw_pdb(pdb_id, pdb_dir)
    if existing is not None:
        return existing, "exists"

    url = "https://files.rcsb.org/download/{}.pdb.gz".format(pdb_id.upper())
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            if not data:
                raise RuntimeError("empty response")
            out_path.write_bytes(data)
            return out_path, "downloaded"
        except (urllib.error.URLError, urllib.error.HTTPError, http.client.HTTPException, TimeoutError, RuntimeError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(sleep_seconds)
    return None, "failed: {}".format(last_error)


def read_pdb(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", errors="replace") as handle:
            return handle.readlines()
    return path.read_text(errors="replace").splitlines(keepends=True)


def infer_single_chain(pdb_lines):
    chains = []
    seen = set()
    for line in pdb_lines:
        if line.startswith("ATOM"):
            chain = line[21]
            if chain not in seen:
                chains.append(chain)
                seen.add(chain)
    return chains[0] if len(chains) == 1 else None


def rewrite_chain_id(line, chain_id):
    if line.startswith(("ATOM", "HETATM", "TER")) and len(line) > 21:
        return line[:21] + chain_id + line[22:]
    return line


def write_chain_pdb(seq_id, raw_pdb_gz, save_dir, overwrite=False, allow_single_chain_remap=False):
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / (seq_id + ".pdb")
    if not overwrite:
        _, existing_status = canonicalize_existing_savechain(seq_id, save_dir)
        if existing_status != "missing":
            return existing_status

    pdb_id, requested_chain_id = seq_id.split("-")
    pdb_lines = read_pdb(raw_pdb_gz)
    actual_chain_id = requested_chain_id
    output_chain_id = "A" if requested_chain_id == "_" else requested_chain_id

    if requested_chain_id == "_":
        inferred = infer_single_chain(pdb_lines)
        if inferred is None:
            return "failed: chain '_' but structure has multiple chains"
        actual_chain_id = inferred
    else:
        chains = []
        seen = set()
        for line in pdb_lines:
            if line.startswith("ATOM"):
                chain = line[21]
                if chain not in seen:
                    chains.append(chain)
                    seen.add(chain)
        if requested_chain_id not in seen and allow_single_chain_remap and len(chains) == 1:
            actual_chain_id = chains[0]

    selected = []
    for line in pdb_lines:
        if line.startswith("ATOM") and line[21] == actual_chain_id:
            selected.append(rewrite_chain_id(line, output_chain_id))
        if line.startswith("TER") and line[21] == actual_chain_id:
            selected.append(rewrite_chain_id(line, output_chain_id))
            break

    if not selected:
        return "failed: chain {} not found".format(requested_chain_id)

    selected.append("TER\n")
    selected.append("END\n")
    out_path.write_text("".join(selected))
    if actual_chain_id != output_chain_id:
        return "written: remapped chain {} to {}".format(actual_chain_id, output_chain_id)
    return "written"


def main():
    parser = argparse.ArgumentParser(description="Download missing RCSB PDB files and write SCREEN SavechainPDB files.")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT), help="SCREEN Dataset directory")
    parser.add_argument("--datasets", nargs="+", default=DATASETS, help="datasets to process")
    parser.add_argument("--include-pc", action="store_true", help="allow processing PC if PC is listed in --datasets")
    parser.add_argument("--check-only", action="store_true", help="only check ID/file matching; do not download")
    parser.add_argument("--overwrite-savechain", action="store_true", help="rewrite existing SavechainPDB files")
    parser.add_argument("--single-chain-remap", action="store_true", help="remap a single available ATOM chain to the requested chain id")
    parser.add_argument("--failed-report", default="./reports/pdb_download_failed.tsv", help="where to write failed or unextracted PDB chains")
    parser.add_argument("--sleep", type=float, default=0.5, help="seconds to sleep between downloads")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    failed = []

    for dataset_name in args.datasets:
        if dataset_name not in ALL_DATASETS:
            failed.append((dataset_name, "-", "unknown dataset"))
            continue
        if dataset_name == "PC" and not args.include_pc:
            print("\n========== PC skipped: PC does not need PDB download ==========")
            continue

        dataset_dir = dataset_root / dataset_name
        ids = load_ids(dataset_root, dataset_name)
        pdb_dir = dataset_dir / "PDB"
        save_dir = pdb_dir / "SavechainPDB"
        print("\n========== {}: {} chain IDs ==========".format(dataset_name, len(ids)))
        missing_before = 0
        canonicalized = 0

        for seq_id in ids:
            raw_pdb_id = seq_id.split("-")[0]
            download_pdb_id = OBSOLETE_PDB_REPLACEMENTS.get(raw_pdb_id, raw_pdb_id)
            if args.check_only:
                existing_path = find_savechain(seq_id, save_dir)
                existing_status = "canonical" if existing_path is not None else "missing"
            else:
                _, existing_status = canonicalize_existing_savechain(seq_id, save_dir)
            if existing_status.startswith("canonicalized"):
                canonicalized += 1
                print(seq_id, existing_status)
            if existing_status != "missing" and not args.overwrite_savechain:
                continue
            missing_before += 1

            if args.check_only:
                print(seq_id, "missing SavechainPDB")
                continue

            raw_path, download_status = download_raw_pdb(download_pdb_id, pdb_dir)
            if raw_path is None:
                print(seq_id, download_status)
                failed.append((dataset_name, seq_id, download_status))
                continue

            chain_status = write_chain_pdb(
                seq_id,
                raw_path,
                save_dir,
                args.overwrite_savechain,
                allow_single_chain_remap=args.single_chain_remap,
            )
            if chain_status.startswith("failed"):
                print(seq_id, chain_status)
                failed.append((dataset_name, seq_id, chain_status))
            elif chain_status.startswith("written"):
                print(seq_id, chain_status)

            time.sleep(args.sleep)

        print(
            "{} summary: missing_savechain_before_download={}, canonicalized_existing={}".format(
                dataset_name, missing_before, canonicalized
            )
        )

    if failed:
        failed_report = Path(args.failed_report)
        failed_report.parent.mkdir(parents=True, exist_ok=True)
        failed_report.write_text(
            "dataset\tprotein_id\treason\n"
            + "\n".join("{}\t{}\t{}".format(dataset_name, seq_id, status) for dataset_name, seq_id, status in failed)
            + "\n"
        )
        print("\n========== Failed ==========")
        for dataset_name, seq_id, status in failed:
            print("{}\t{}\t{}".format(dataset_name, seq_id, status))
        print("Failed report written to", failed_report)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
