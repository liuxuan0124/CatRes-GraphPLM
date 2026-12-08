import argparse
import math
import pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np


DATASETS = ["training_data", "NN", "HA_superfamily", "EF_superfamily", "PC", "EF_fold"]
DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[1] / "Dataset" / "raw_dataset"

RES3_TO_1 = {
    "GLY": "G", "ALA": "A", "VAL": "V", "ILE": "I", "LEU": "L",
    "PHE": "F", "PRO": "P", "MET": "M", "TRP": "W", "CYS": "C",
    "SER": "S", "THR": "T", "ASN": "N", "GLN": "Q", "TYR": "Y",
    "HIS": "H", "ASP": "D", "GLU": "E", "LYS": "K", "ARG": "R",
}

AA_ORDER = ["A", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y"]

AA_ASSIGN = np.array([
    [3.854415274463007246e-01, 0.0, 0.0, 1.0, 3.333333333333333703e-01, 3.701467387488588390e-01, 1.843457636052180382e-01],
    [2.684964200477326091e-01, 3.333333333333333148e-01, 0.0, 1.0, 3.333333333333333703e-01, 3.701467387488588390e-01, 1.843457636052180382e-01],
    [0.0, 6.666666666666666297e-01, 5.0e-01, 1.0, 3.333333333333333703e-01, 2.103840483044302490e-01, 6.758466201080510771e-01],
    [5.369928400954654402e-02, 6.666666666666666297e-01, 5.0e-01, 1.0, 3.333333333333333703e-01, 3.473285122516323042e-01, 6.758466201080510771e-01],
    [3.233890214797136564e-01, 0.0, 0.0, 0.0, 0.0, 8.310398090289965456e-01, 1.843457636052180382e-01],
    [3.818615751789976032e-01, 3.333333333333333148e-01, 0.0, 0.0, 0.0, 2.653935266446673658e-01, 1.843457636052180382e-01],
    [5.608591885441527314e-01, 1.0, 1.0, 1.0, 3.333333333333333703e-01, 3.827845257319384409e-01, 5.622611674792461489e-01],
    [3.782816229116945927e-01, 0.0, 0.0, 0.0, 0.0, 7.620234501158462681e-01, 1.843457636052181492e-01],
    [8.138424821002385734e-01, 1.0, 1.0, 1.0, 3.333333333333333703e-01, 4.400758267218984887e-01, 5.272104361575966625e-01],
    [3.830548926014320510e-01, 0.0, 0.0, 0.0, 0.0, 7.620234501158462681e-01, 1.843457636052181492e-01],
    [3.544152744630071905e-01, 0.0, 0.0, 1.0, 0.0, 6.591659060591167352e-01, 1.843457636052180382e-01],
    [3.150357995226730767e-01, 3.333333333333333148e-01, 0.0, 1.0, 3.333333333333333703e-01, 0.0, 7.521412570826193633e-01],
    [4.212410501193317169e-01, 0.0, 0.0, 0.0, 0.0, 5.438812048023590195e-01, 0.0],
    [3.436754176610978262e-01, 3.333333333333333148e-01, 0.0, 1.0, 3.333333333333333703e-01, 1.369444639472022773e-01, 7.521412570826193633e-01],
    [1.0, 1.0, 1.0, 1.0, 9.999999999999998890e-01, 1.361616232535282078e-01, 1.0],
    [3.472553699284009476e-01, 3.333333333333333148e-01, 0.0, 1.0, 3.333333333333333703e-01, 4.103770273116591483e-02, 4.509157991830281542e-01],
    [3.424821002386633784e-01, 3.333333333333333148e-01, 0.0, 1.0, 3.333333333333333703e-01, 1.774204872568978519e-01, 4.509157991830281542e-01],
    [3.806682577565632664e-01, 0.0, 0.0, 0.0, 0.0, 6.250789861686442128e-01, 1.843457636052181492e-01],
    [3.723150357995225757e-01, 0.0, 0.0, 0.0, 3.333333333333333703e-01, 9.999999999999998890e-01, 3.924100672025299108e-01],
    [3.448687350835322740e-01, 3.333333333333333148e-01, 0.0, 1.0, 3.333333333333333703e-01, 7.276907954784807009e-01, 4.509157991830281542e-01],
], dtype=np.float32)

AA_TO_ASSIGN = {aa: AA_ASSIGN[i] for i, aa in enumerate(AA_ORDER)}

RELATIVE_ATOMIC_MASS = {
    "H": 1, "C": 12, "O": 16, "N": 14, "S": 32, "FE": 56, "P": 31,
    "BR": 80, "F": 19, "CO": 59, "V": 51, "I": 127, "CL": 35.5,
    "CA": 40, "B": 10.8, "ZN": 65.5, "MG": 24.3, "NA": 23, "HG": 200.6,
    "MN": 55, "K": 39.1, "AP": 31, "AC": 227, "AL": 27, "W": 183.9,
    "SE": 79, "NI": 58.7,
}

VDW = {
    "C": 1.7, "O": 1.52, "N": 1.55, "S": 1.85, "H": 1.2, "D": 1.2,
    "SE": 1.9, "P": 1.8, "FE": 2.23, "BR": 1.95, "F": 1.47, "CO": 2.23,
    "V": 2.29, "I": 1.98, "CL": 1.75, "CA": 2.81, "B": 2.13,
    "ZN": 2.29, "MG": 1.73, "NA": 2.27, "HG": 1.7, "MN": 2.24,
    "K": 2.75, "AC": 3.08, "AL": 2.51, "W": 2.39, "NI": 2.22,
}
VDW = {key: (value - 1.52) / (1.85 - 1.52) for key, value in VDW.items()}


def atom_feature_templates():
    templates = {
        "A": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 3, 0]},
        "V": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 1, 0], "CG1": [0, 3, 0], "CG2": [0, 3, 0]},
        "F": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 2, 0], "CG": [0, 0, 1], "CD1": [0, 1, 1], "CD2": [0, 1, 1], "CE1": [0, 1, 1], "CE2": [0, 1, 1], "CZ": [0, 1, 1]},
        "P": {"N": [0, 0, 1], "CA": [0, 1, 1], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 2, 1], "CG": [0, 2, 1], "CD": [0, 2, 1]},
        "L": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 2, 0], "CG": [0, 1, 0], "CD1": [0, 3, 0], "CD2": [0, 3, 0]},
        "I": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 1, 0], "CG1": [0, 2, 0], "CG2": [0, 3, 0], "CD1": [0, 3, 0]},
        "R": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 2, 0], "CG": [0, 2, 0], "CD": [0, 2, 0], "NE": [0, 1, 0], "CZ": [1, 0, 0], "NH1": [0, 2, 0], "NH2": [0, 2, 0]},
        "D": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 2, 0], "CG": [-1, 0, 0], "OD1": [-1, 0, 0], "OD2": [-1, 0, 0]},
        "E": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 2, 0], "CG": [0, 2, 0], "CD": [-1, 0, 0], "OE1": [-1, 0, 0], "OE2": [-1, 0, 0]},
        "S": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 2, 0], "OG": [0, 1, 0]},
        "T": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 1, 0], "OG1": [0, 1, 0], "CG2": [0, 3, 0]},
        "C": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 2, 0], "SG": [-1, 1, 0]},
        "N": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 2, 0], "CG": [0, 0, 0], "OD1": [0, 0, 0], "ND2": [0, 2, 0]},
        "Q": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 2, 0], "CG": [0, 2, 0], "CD": [0, 0, 0], "OE1": [0, 0, 0], "NE2": [0, 2, 0]},
        "H": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 2, 0], "CG": [0, 0, 1], "ND1": [-1, 1, 1], "CD2": [0, 1, 1], "CE1": [0, 1, 1], "NE2": [-1, 1, 1]},
        "K": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 2, 0], "CG": [0, 2, 0], "CD": [0, 2, 0], "CE": [0, 2, 0], "NZ": [0, 3, 1]},
        "Y": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 2, 0], "CG": [0, 0, 1], "CD1": [0, 1, 1], "CD2": [0, 1, 1], "CE1": [0, 1, 1], "CE2": [0, 1, 1], "CZ": [0, 0, 1], "OH": [-1, 1, 0]},
        "M": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 2, 0], "CG": [0, 2, 0], "SD": [0, 0, 0], "CE": [0, 3, 0]},
        "W": {"N": [0, 1, 0], "CA": [0, 1, 0], "C": [0, 0, 0], "O": [0, 0, 0], "CB": [0, 2, 0], "CG": [0, 0, 1], "CD1": [0, 1, 1], "CD2": [0, 0, 1], "NE1": [0, 1, 1], "CE2": [0, 0, 1], "CE3": [0, 1, 1], "CZ2": [0, 1, 1], "CZ3": [0, 1, 1], "CH2": [0, 1, 1]},
        "G": {"N": [0, 1, 0], "CA": [0, 2, 0], "C": [0, 0, 0], "O": [0, 0, 0]},
    }
    for residue_template in templates.values():
        for atom_name, values in residue_template.items():
            residue_template[atom_name] = [values[0] / 2 + 0.5, values[1] / 3, values[2]]
    return templates


ATOM_TEMPLATES = atom_feature_templates()


def normalize_id(raw_id, training=False):
    raw_id = raw_id.strip().split()[0]
    if training:
        if "-" in raw_id:
            pdb_id, chain = raw_id.split("-", 1)
        elif "_" in raw_id:
            pdb_id, chain = raw_id.split("_", 1)
        else:
            pdb_id, chain = raw_id[:4], raw_id[5:6]
    else:
        pdb_id, chain = raw_id.split("-", 1) if "-" in raw_id else raw_id.split("_", 1)
    return pdb_id.lower() + "-" + chain.upper()


def id_file(dataset_dir, dataset_name):
    if dataset_name == "training_data":
        return dataset_dir / "training_id_withEC.txt"
    return dataset_dir / ("test-" + dataset_name + "_id.txt")


def label_file(dataset_dir, dataset_name):
    if dataset_name == "training_data":
        return dataset_dir / "training_label.txt"
    return dataset_dir / (dataset_name + "_enzyme_label.txt")


def load_ids_and_sequences(dataset_root, dataset_name):
    dataset_dir = dataset_root / dataset_name
    training = dataset_name == "training_data"
    ids = [normalize_id(line, training) for line in id_file(dataset_dir, dataset_name).read_text().splitlines() if line.strip()]
    sequences = {}
    lines = label_file(dataset_dir, dataset_name).read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith(">"):
            sequences[normalize_id(line[1:], False)] = lines[i + 1].strip()
    return ids, sequences


def atom_type_from_line(line):
    atom_type = line[76:78].strip()
    if atom_type:
        return atom_type.upper()
    atom_name = line[12:16].strip()
    return "".join(ch for ch in atom_name if ch.isalpha())[:2].upper()


def parse_pdb(pdb_path):
    residues = []
    atoms_by_residue = defaultdict(list)
    seen = set()
    with pdb_path.open(errors="replace") as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            res3 = line[17:20].strip()
            if res3 not in RES3_TO_1:
                continue
            residue_key = (line[21], line[22:26], line[26])
            if residue_key not in seen:
                seen.add(residue_key)
                residues.append({"key": residue_key, "aa": RES3_TO_1[res3], "ca": None})
            atom_name = line[12:16].strip()
            atom_type = atom_type_from_line(line)
            try:
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float32)
                b_factor = float(line[60:66])
            except ValueError:
                continue
            atom = {
                "name": atom_name,
                "type": atom_type,
                "aa": RES3_TO_1[res3],
                "xyz": xyz,
                "b_factor": b_factor,
                "is_sidechain": 0 if atom_name in {"N", "CA", "C", "O", "H"} else 1,
            }
            atoms_by_residue[residue_key].append(atom)
            if atom_name == "CA":
                residues[-1]["ca"] = xyz
    return residues, atoms_by_residue


def ref_to_pdb_mapping(ref_seq, pdb_seq):
    if ref_seq == pdb_seq:
        return {i: i for i in range(len(ref_seq))}
    matcher = SequenceMatcher(None, ref_seq, pdb_seq, autojunk=False)
    mapping = {}
    for ref_start, pdb_start, size in matcher.get_matching_blocks():
        for offset in range(size):
            mapping[ref_start + offset] = pdb_start + offset
    return mapping


def per_residue_atom_features(residues, atoms_by_residue):
    atom_rows = []
    row_residue_indices = []
    b_factors = []
    atom_records = []
    for residue_index, residue in enumerate(residues):
        for atom in atoms_by_residue[residue["key"]]:
            if atom["type"] == "H" or atom["type"] not in RELATIVE_ATOMIC_MASS:
                continue
            atom_records.append((residue_index, atom))
            b_factors.append(atom["b_factor"])
    if not atom_records:
        return np.zeros((len(residues), 7), dtype=np.float32)

    b_factors = np.array(b_factors, dtype=np.float32)
    b_min, b_max = float(np.min(b_factors)), float(np.max(b_factors))
    b_norm = np.full_like(b_factors, 0.5) if b_max == b_min else (b_factors - b_min) / (b_max - b_min)

    for i, (residue_index, atom) in enumerate(atom_records):
        aa = atom["aa"]
        atom_name = atom["name"]
        charge, num_h, ring = ATOM_TEMPLATES.get(aa, {}).get(atom_name, [0.5, 0.5, 0.5])
        row = [
            RELATIVE_ATOMIC_MASS[atom["type"]] / 32,
            float(b_norm[i]),
            atom["is_sidechain"],
            charge,
            num_h,
            ring,
            VDW.get(atom["type"], VDW["C"]),
        ]
        atom_rows.append(row)
        row_residue_indices.append(residue_index)

    atom_rows = np.array(atom_rows, dtype=np.float32)
    result = np.zeros((len(residues), 7), dtype=np.float32)
    for residue_index in range(len(residues)):
        selected = atom_rows[np.array(row_residue_indices) == residue_index]
        if len(selected):
            result[residue_index] = np.mean(selected, axis=0)
    return result


def write_seqfea(seq_id, ref_seq, dataset_dir, overwrite):
    out_dir = dataset_dir / "seqfea"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (seq_id + ".npy")
    if out_path.exists() and not overwrite:
        return "exists"
    result = np.zeros((len(ref_seq), 7), dtype=np.float32)
    for i, aa in enumerate(ref_seq):
        if aa in AA_TO_ASSIGN:
            result[i] = AA_TO_ASSIGN[aa]
    np.save(out_path, result)
    return "written"


def write_contact_map(seq_id, ref_seq, residues, mapping, dataset_dir, overwrite):
    out_dir = dataset_dir / "contact_map"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (seq_id + ".npy")
    if out_path.exists() and not overwrite:
        return "exists"
    coords = [None] * len(ref_seq)
    for ref_i, pdb_i in mapping.items():
        if pdb_i < len(residues):
            coords[ref_i] = residues[pdb_i]["ca"]
    matrix = np.full((len(ref_seq), len(ref_seq)), -1.0, dtype=np.float32)
    valid = [i for i, coord in enumerate(coords) if coord is not None]
    for i in valid:
        ci = coords[i]
        for j in valid:
            matrix[i, j] = float(np.linalg.norm(ci - coords[j]))
    np.save(out_path, matrix)
    return "written"


def write_atom_features(seq_id, ref_seq, residues, atoms_by_residue, mapping, dataset_dir, overwrite):
    processed_dir = dataset_dir / "Atom_feas" / "processed_atomfea"
    matched_dir = dataset_dir / "Atom_feas" / "matched_atomfea"
    processed_dir.mkdir(parents=True, exist_ok=True)
    matched_dir.mkdir(parents=True, exist_ok=True)
    processed_path = processed_dir / (seq_id + ".npy")
    matched_path = matched_dir / (seq_id + ".npy")
    if matched_path.exists() and processed_path.exists() and not overwrite:
        return "exists"

    processed = per_residue_atom_features(residues, atoms_by_residue)
    matched = np.zeros((len(ref_seq), 7), dtype=np.float32)
    for ref_i, pdb_i in mapping.items():
        if pdb_i < len(processed):
            matched[ref_i] = processed[pdb_i]
    np.save(processed_path, processed)
    np.save(matched_path, matched)

    # Keep a compact pickle for auditing. The model does not consume this file.
    raw_path = dataset_dir / "Atom_feas" / (seq_id + ".csv.pkl")
    if overwrite or not raw_path.exists():
        with raw_path.open("wb") as handle:
            pickle.dump({"pdb_sequence": "".join(r["aa"] for r in residues), "ref_sequence": ref_seq}, handle)
    return "written"


def write_missing_pdb_fallback(seq_id, ref_seq, dataset_dir, overwrite, include_contact_map):
    stats = defaultdict(int)
    stats["seqfea_" + write_seqfea(seq_id, ref_seq, dataset_dir, overwrite)] += 1

    processed_dir = dataset_dir / "Atom_feas" / "processed_atomfea"
    matched_dir = dataset_dir / "Atom_feas" / "matched_atomfea"
    processed_dir.mkdir(parents=True, exist_ok=True)
    matched_dir.mkdir(parents=True, exist_ok=True)
    processed_path = processed_dir / (seq_id + ".npy")
    matched_path = matched_dir / (seq_id + ".npy")
    raw_path = dataset_dir / "Atom_feas" / (seq_id + ".csv.pkl")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite or not (processed_path.exists() and matched_path.exists() and raw_path.exists()):
        fallback = np.zeros((len(ref_seq), 7), dtype=np.float32)
        np.save(processed_path, fallback)
        np.save(matched_path, fallback)
        with raw_path.open("wb") as handle:
            pickle.dump(
                {
                    "pdb_sequence": "",
                    "ref_sequence": ref_seq,
                    "missing_pdb_fallback": True,
                },
                handle,
            )
        stats["atom_fallback_written"] += 1
    else:
        stats["atom_fallback_exists"] += 1

    if include_contact_map:
        out_dir = dataset_dir / "contact_map"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / (seq_id + ".npy")
        if overwrite or not out_path.exists():
            np.save(out_path, np.full((len(ref_seq), len(ref_seq)), -1.0, dtype=np.float32))
            stats["contact_fallback_written"] += 1
        else:
            stats["contact_fallback_exists"] += 1
    return stats


def process_one(args):
    dataset_dir, seq_id, ref_seq, overwrite, include_contact_map, allow_missing_pdb_fallback = args
    dataset_dir = Path(dataset_dir)
    stats = defaultdict(int)

    pdb_path = dataset_dir / "PDB" / "SavechainPDB" / (seq_id + ".pdb")
    if ref_seq is None:
        return seq_id, stats, "missing label sequence"
    if not pdb_path.exists():
        if allow_missing_pdb_fallback:
            fallback_stats = write_missing_pdb_fallback(seq_id, ref_seq, dataset_dir, overwrite, include_contact_map)
            fallback_stats["missing_pdb_fallback"] += 1
            return seq_id, fallback_stats, None
        return seq_id, stats, "missing SavechainPDB"
    residues, atoms_by_residue = parse_pdb(pdb_path)
    if not residues:
        return seq_id, stats, "no parseable ATOM residues"
    pdb_seq = "".join(r["aa"] for r in residues)
    mapping = ref_to_pdb_mapping(ref_seq, pdb_seq)
    if len(mapping) == 0:
        return seq_id, stats, "no sequence mapping"

    stats["seqfea_" + write_seqfea(seq_id, ref_seq, dataset_dir, overwrite)] += 1
    stats["atom_" + write_atom_features(seq_id, ref_seq, residues, atoms_by_residue, mapping, dataset_dir, overwrite)] += 1
    if include_contact_map:
        stats["contact_" + write_contact_map(seq_id, ref_seq, residues, mapping, dataset_dir, overwrite)] += 1
    if len(mapping) != len(ref_seq):
        stats["partial_sequence_mapping"] += 1
    return seq_id, stats, None


def process_dataset(dataset_root, dataset_name, overwrite, num_workers, include_contact_map, allow_missing_pdb_fallback):
    dataset_dir = dataset_root / dataset_name
    ids, sequences = load_ids_and_sequences(dataset_root, dataset_name)
    tasks = [
        (str(dataset_dir), seq_id, sequences.get(seq_id), overwrite, include_contact_map, allow_missing_pdb_fallback)
        for seq_id in ids
    ]
    stats = defaultdict(int)
    failures = []

    if num_workers <= 1:
        results = [process_one(task) for task in tasks]
    else:
        results = []
        try:
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                future_to_id = {executor.submit(process_one, task): task[1] for task in tasks}
                for future in as_completed(future_to_id):
                    results.append(future.result())
        except PermissionError as exc:
            print("ProcessPoolExecutor unavailable: {}; falling back to --num-workers 1".format(exc))
            results = [process_one(task) for task in tasks]

    for seq_id, one_stats, failure in results:
        for key, value in one_stats.items():
            stats[key] += value
        if failure is not None:
            failures.append((seq_id, failure))
    return len(ids), stats, failures


def main():
    parser = argparse.ArgumentParser(description="Extract CPU-only SCREEN atom and sequence features from SavechainPDB and label sequences.")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--num-workers", type=int, default=1, help="parallel CPU workers per dataset")
    parser.add_argument("--include-contact-map", action="store_true", help="also generate contact_map with the local fallback implementation")
    parser.add_argument(
        "--allow-missing-pdb-fallback",
        action="store_true",
        help="for missing SavechainPDB, write seqfea plus zero atom features and -1 contact map placeholders",
    )
    parser.add_argument("--failed-report", default="./reports/cpu_feature_failed.tsv")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    all_failures = []
    for dataset_name in args.datasets:
        total, stats, failures = process_dataset(
            dataset_root,
            dataset_name,
            args.overwrite,
            args.num_workers,
            args.include_contact_map,
            args.allow_missing_pdb_fallback,
        )
        print("\n========== {} ==========".format(dataset_name))
        print("proteins:", total)
        for key in sorted(stats):
            print(key + ":", stats[key])
        print("failures:", len(failures))
        for seq_id, reason in failures[:20]:
            print(seq_id, reason)
        all_failures.extend((dataset_name, seq_id, reason) for seq_id, reason in failures)

    if all_failures:
        failed_report = Path(args.failed_report)
        failed_report.parent.mkdir(parents=True, exist_ok=True)
        failed_report.write_text(
            "dataset\tprotein_id\treason\n"
            + "\n".join("{}\t{}\t{}".format(*row) for row in all_failures)
            + "\n"
        )
        print("\nFailed report written to", failed_report)
    else:
        failed_report = Path(args.failed_report)
        if failed_report.exists():
            failed_report.unlink()


if __name__ == "__main__":
    main()
