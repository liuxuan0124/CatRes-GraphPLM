#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import math
import shutil
import shlex
import subprocess
import sys
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np


RES3_TO_1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}

COLORS = {
    "protein": (0.84, 0.89, 0.89),  # #D5E4E4
    "active_site": (0.54, 0.54, 0.54),  # #8A8A8A
    "tp": (0.95, 0.56, 0.17),  # #F28E2B
    "fp": (0.69, 0.48, 0.63),  # #B07AA1
    "fn": (0.31, 0.47, 0.65),  # #4E79A7
}

TEST_DATASETS = ["EF_fold", "EF_superfamily", "HA_superfamily", "NN", "PC"]
SCRIPT_DIR = Path(__file__).resolve().parent
DRAW_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = DRAW_DIR.parent
MAX_ZOOM_LABELS = 3


@dataclass
class PdbResidue:
    chain: str
    resi: str
    icode: str
    aa: str
    resn: str
    ca: tuple[float, float, float] | None


def normalize_id(raw_id: str) -> str:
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


def split_id(protein_id: str) -> tuple[str, str]:
    normalized = normalize_id(protein_id)
    if "-" not in normalized:
        return normalized[:4], "_"
    pdb_id, chain = normalized.split("-", 1)
    return pdb_id.lower(), chain[:1] if chain else "_"


def read_text(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", errors="replace") as handle:
            return handle.read()
    return path.read_text(errors="replace")


def locate_pdb(dataset_root: Path, dataset: str, protein_id: str) -> Path:
    pdb_id, chain = split_id(protein_id)
    candidates = [
        dataset_root / dataset / "PDB" / "SavechainPDB" / f"{pdb_id}-{chain}.pdb",
        dataset_root / dataset / "PDB" / f"{pdb_id}.pdb",
        dataset_root / dataset / "PDB" / f"{pdb_id}.pdb.gz",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No PDB file found for {protein_id} in {dataset_root / dataset / 'PDB'}")


def parse_pdb_residues(pdb_path: Path) -> tuple[str, list[PdbResidue]]:
    residues: list[PdbResidue] = []
    residue_index: dict[tuple[str, str, str], int] = {}
    for line in read_text(pdb_path).splitlines():
        if not line.startswith("ATOM"):
            continue
        res3 = line[17:20].strip()
        if res3 not in RES3_TO_1:
            continue
        key = (line[21].strip() or "_", line[22:26].strip(), line[26].strip())
        if key not in residue_index:
            residue_index[key] = len(residues)
            residues.append(
                PdbResidue(
                    chain=key[0],
                    resi=key[1],
                    icode=key[2],
                    aa=RES3_TO_1[res3],
                    resn=res3,
                    ca=None,
                )
            )
        if line[12:16].strip() == "CA":
            idx = residue_index[key]
            residues[idx].ca = (
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            )
    if not residues:
        raise ValueError(f"No protein residues were parsed from {pdb_path}")
    return "".join(item.aa for item in residues), residues


def read_label_record(dataset_root: Path, dataset: str, protein_id: str) -> tuple[str, str]:
    label_path = dataset_root / dataset / f"{dataset}_enzyme_label.txt"
    target = normalize_id(protein_id)
    lines = label_path.read_text().splitlines()
    index = 0
    while index < len(lines):
        if not lines[index].startswith(">"):
            index += 1
            continue
        current = normalize_id(lines[index])
        if current == target:
            return lines[index + 1].strip(), lines[index + 2].strip()
        index += 3
    raise KeyError(f"{protein_id} was not found in {label_path}")


def label_to_pdb_map(label_sequence: str, pdb_sequence: str) -> dict[int, int]:
    matcher = SequenceMatcher(None, label_sequence, pdb_sequence, autojunk=False)
    mapping: dict[int, int] = {}
    for label_start, pdb_start, size in matcher.get_matching_blocks():
        for offset in range(size):
            mapping[label_start + offset] = pdb_start + offset
    return mapping


def selection_for_residues(residues: list[PdbResidue]) -> str:
    terms = []
    for item in residues:
        resi = item.resi + item.icode
        if item.chain == "_":
            terms.append(f"resi {resi}")
        else:
            terms.append(f"(chain {item.chain} and resi {resi})")
    return " or ".join(terms) if terms else "none"


def load_core_module(model_code_dir: Path):
    core_path = model_code_dir / "catres_graphplm_core.py"
    if not core_path.exists():
        raise FileNotFoundError(core_path)
    spec = importlib.util.spec_from_file_location("figure3_catres_graphplm_core", core_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {core_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def export_predictions(args: argparse.Namespace, prediction_path: Path, case_metrics_path: Path) -> None:
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "The current Python environment does not contain torch, so per-residue prediction export cannot run. "
            "Use a Python environment that can run CatRes-GraphPLM, for example: "
            "PYTHON_BIN=/path/to/your/conda/env/bin/python bash run_figure3_pymol.sh --no-render. "
            "After the prediction TSV is generated, PyMOL rendering can be run with --no-export."
        ) from exc

    core = load_core_module(Path(args.model_code_dir).resolve())
    dataset_root = Path(args.dataset_root).resolve()
    model_dir = Path(args.model_dir).resolve()
    config = core.load_json(model_dir / "config.json")
    checkpoint = torch.load(model_dir / "best_model.pt", map_location="cpu")

    pos_weight = float(args.pos_weight if args.pos_weight is not None else config.get("pos_weight", 30.0))
    logit_shift = math.log(pos_weight)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = core.DualPLMGatedGraphGCN(
        input_dim=int(config["input_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        num_gcn_layers=int(config["num_gcn_layers"]),
        dropout=float(config["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, str]] = []
    case_rows: list[dict[str, str]] = []
    selected_datasets = args.datasets

    for dataset in selected_datasets:
        dataframe, data_path = core.load_test_dataframe(dataset_root, dataset)
        graph_dataset = core.DualPLMGraphDataset(dataframe, data_path, float(config["map_cutoff"]))

        dataset_true: list[int] = []
        dataset_prob: list[float] = []
        per_protein: dict[str, list[dict[str, str]]] = {}
        with torch.no_grad():
            for idx in range(len(graph_dataset)):
                protein_id, sequence, labels, node_features, graph = graph_dataset[idx]
                labels_t = torch.as_tensor(labels, dtype=torch.float32, device=device)
                node_t = torch.as_tensor(node_features, dtype=torch.float32, device=device)
                graph_t = torch.as_tensor(graph, dtype=torch.float32, device=device)
                logits = model(node_t, graph_t)
                probs = torch.sigmoid(logits - logit_shift).detach().cpu().numpy()
                labels_np = labels_t.detach().cpu().numpy().astype(int)

                rows = []
                for position, (aa, label, prob) in enumerate(zip(sequence[: len(probs)], labels_np, probs), start=1):
                    row = {
                        "dataset": dataset,
                        "protein_id": normalize_id(protein_id),
                        "sequence_index": str(position),
                        "aa": aa,
                        "true_label": str(int(label)),
                        "prob": f"{float(prob):.8f}",
                        "pred_label": "0",
                    }
                    rows.append(row)
                    dataset_true.append(int(label))
                    dataset_prob.append(float(prob))
                per_protein[normalize_id(protein_id)] = rows

        result = core.evaluate_predictions(dataset_true, dataset_prob, threshold=None)
        threshold = float(result["threshold"])
        for protein_id, rows in per_protein.items():
            y_true = np.array([int(row["true_label"]) for row in rows])
            y_prob = np.array([float(row["prob"]) for row in rows])
            y_pred = (y_prob >= threshold).astype(int)
            for row, pred in zip(rows, y_pred):
                row["pred_label"] = str(int(pred))
                row["threshold"] = f"{threshold:.2f}"
                all_rows.append(row)

            tp = int(((y_true == 1) & (y_pred == 1)).sum())
            fp = int(((y_true == 0) & (y_pred == 1)).sum())
            fn = int(((y_true == 1) & (y_pred == 0)).sum())
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            try:
                pdb_path = locate_pdb(dataset_root, dataset, protein_id)
                has_pdb = "1"
            except FileNotFoundError:
                pdb_path = Path("")
                has_pdb = "0"
            case_rows.append(
                {
                    "dataset": dataset,
                    "protein_id": protein_id,
                    "threshold": f"{threshold:.2f}",
                    "tp": str(tp),
                    "fp": str(fp),
                    "fn": str(fn),
                    "true_positive_count": str(int(y_true.sum())),
                    "predicted_positive_count": str(int(y_pred.sum())),
                    "precision": f"{precision:.6f}",
                    "recall": f"{recall:.6f}",
                    "f1": f"{f1:.6f}",
                    "has_pdb": has_pdb,
                    "pdb_path": str(pdb_path),
                }
            )

    with prediction_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["dataset", "protein_id", "sequence_index", "aa", "true_label", "prob", "pred_label", "threshold"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(all_rows)

    with case_metrics_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(case_rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(case_rows)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def choose_cases(case_metrics_path: Path, datasets: list[str], min_tp: int) -> list[dict[str, str]]:
    rows = read_tsv(case_metrics_path)
    chosen = []
    used = set()
    for dataset in datasets:
        candidates = [
            row
            for row in rows
            if row["dataset"] == dataset
            and row["has_pdb"] == "1"
            and int(row["tp"]) >= min_tp
            and int(row["predicted_positive_count"]) > 0
        ]
        if not candidates:
            candidates = [
                row
                for row in rows
                if row["dataset"] == dataset
                and row["has_pdb"] == "1"
                and int(row["tp"]) >= 1
                and int(row["predicted_positive_count"]) > 0
            ]
        candidates.sort(
            key=lambda row: (
                float(row["f1"]),
                int(row["tp"]),
                -int(row["fp"]),
                int(row["true_positive_count"]),
            ),
            reverse=True,
        )
        for candidate in candidates:
            key = (candidate["dataset"], candidate["protein_id"])
            if key not in used:
                chosen.append(candidate)
                used.add(key)
                break
    if len(chosen) < 2:
        fallback = [row for row in rows if row["has_pdb"] == "1" and int(row["tp"]) >= 1]
        fallback.sort(key=lambda row: (float(row["f1"]), int(row["tp"])), reverse=True)
        for candidate in fallback:
            key = (candidate["dataset"], candidate["protein_id"])
            if key not in used:
                chosen.append(candidate)
                used.add(key)
            if len(chosen) >= 2:
                break
    if len(chosen) < 2:
        raise RuntimeError("Could not choose two protein cases with PDB files and true-positive predictions.")
    return chosen[:2]


def write_cases(chosen: list[dict[str, str]], cases_path: Path) -> None:
    with cases_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["case_id", "dataset", "protein_id", "threshold", "tp", "fp", "fn", "precision", "recall", "f1", "pdb_path"],
            delimiter="\t",
        )
        writer.writeheader()
        for index, row in enumerate(chosen, start=1):
            writer.writerow(
                {
                    "case_id": f"case{index}",
                    "dataset": row["dataset"],
                    "protein_id": row["protein_id"],
                    "threshold": row["threshold"],
                    "tp": row["tp"],
                    "fp": row["fp"],
                    "fn": row["fn"],
                    "precision": row["precision"],
                    "recall": row["recall"],
                    "f1": row["f1"],
                    "pdb_path": row["pdb_path"],
                }
            )


def classify_residues(
    dataset_root: Path,
    predictions: list[dict[str, str]],
    dataset: str,
    protein_id: str,
    pdb_path: Path,
) -> dict[str, list[PdbResidue]]:
    label_sequence, _ = read_label_record(dataset_root, dataset, protein_id)
    pdb_sequence, pdb_residues = parse_pdb_residues(pdb_path)
    mapping = label_to_pdb_map(label_sequence, pdb_sequence)

    classes = {"tp": [], "fp": [], "fn": []}
    case_rows = [
        row
        for row in predictions
        if row["dataset"] == dataset and normalize_id(row["protein_id"]) == normalize_id(protein_id)
    ]
    for row in case_rows:
        label_index = int(row["sequence_index"]) - 1
        pdb_index = mapping.get(label_index)
        if pdb_index is None or pdb_index >= len(pdb_residues):
            continue
        true_label = int(row["true_label"])
        pred_label = int(row["pred_label"])
        if true_label == 1 and pred_label == 1:
            classes["tp"].append(pdb_residues[pdb_index])
        elif true_label == 0 and pred_label == 1:
            classes["fp"].append(pdb_residues[pdb_index])
        elif true_label == 1 and pred_label == 0:
            classes["fn"].append(pdb_residues[pdb_index])
    return classes


def pymol_color_command(name: str, rgb: tuple[float, float, float]) -> str:
    return f"set_color {name}, [{rgb[0]:.3f}, {rgb[1]:.3f}, {rgb[2]:.3f}]"


def format_residue_label(residue: PdbResidue) -> str:
    return residue.resn.title() + residue.resi + residue.icode


def selected_label_residues(residue_classes: dict[str, list[PdbResidue]], max_labels: int = MAX_ZOOM_LABELS) -> list[tuple[str, PdbResidue]]:
    labeled: list[tuple[str, PdbResidue]] = []
    for class_name in ["tp", "fp", "fn"]:
        for residue in residue_classes[class_name]:
            labeled.append((class_name, residue))
            if len(labeled) >= max_labels:
                return labeled
    return labeled


def build_pml(
    pdb_path: Path,
    output_name: str,
    residue_classes: dict[str, list[PdbResidue]],
    view: str,
    width: int,
    height: int,
    label_residues: bool,
) -> str:
    tp_sel = selection_for_residues(residue_classes["tp"])
    fp_sel = selection_for_residues(residue_classes["fp"])
    fn_sel = selection_for_residues(residue_classes["fn"])
    catalytic_focus = "tp_res or fn_res"
    if not residue_classes["tp"] and not residue_classes["fn"]:
        catalytic_focus = "fp_res"

    label_lines = []
    if view == "zoom" and label_residues:
        for class_name, item in selected_label_residues(residue_classes):
            resi = item.resi + item.icode
            chain_filter = "" if item.chain == "_" else f" and chain {item.chain}"
            label = format_residue_label(item)
            label_lines.append(f'label {class_name}_res and name CA{chain_filter} and resi {resi}, "{label}"')

    zoom_block = """
orient protein
zoom protein, 1.18
clip slab, 120
"""
    if view == "zoom":
        zoom_block = f"""
select key_res, tp_res or fp_res or fn_res
select pocket, protein and byres ((key_res) around 3.8) and not key_res
hide sticks, pocket
show lines, pocket
color active_site_color, pocket
set line_width, 0.35, pocket
set cartoon_transparency, 0.50, protein
show sticks, key_res
show spheres, key_res and name CA
set stick_radius, 0.18, key_res
set sphere_scale, 0.34, key_res and name CA
color tp_color, tp_res
color fp_color, fp_res
color fn_color, fn_res
orient {catalytic_focus} or fp_res
zoom {catalytic_focus} or fp_res, 8
clip slab, 38
"""

    return f"""
reinitialize
bg_color white
set ray_opaque_background, off
set orthoscopic, 1
set antialias, 2
set ray_trace_mode, 1
set ray_shadow, 0
set ambient, 0.68
set direct, 0.58
set specular, 0.18
set shininess, 18
set depth_cue, 0
set fog, 0
set cartoon_fancy_helices, 1
set cartoon_smooth_loops, 1
set cartoon_flat_sheets, 1
set cartoon_highlight_color, grey88
{pymol_color_command("protein_body", COLORS["protein"])}
{pymol_color_command("active_site_color", COLORS["active_site"])}
{pymol_color_command("tp_color", COLORS["tp"])}
{pymol_color_command("fp_color", COLORS["fp"])}
{pymol_color_command("fn_color", COLORS["fn"])}
load "{pdb_path}", protein
remove solvent
remove not polymer.protein
hide everything, all
show cartoon, protein
color protein_body, protein
set cartoon_transparency, 0.28, protein
select tp_res, {tp_sel}
select fp_res, {fp_sel}
select fn_res, {fn_sel}
show sticks, tp_res or fp_res or fn_res
show spheres, (tp_res or fp_res or fn_res) and name CA
color tp_color, tp_res
color fp_color, fp_res
color fn_color, fn_res
set stick_radius, 0.23, tp_res
set stick_radius, 0.18, fp_res or fn_res
set sphere_scale, 0.50, (tp_res or fp_res or fn_res) and name CA
set sphere_quality, 3
set stick_quality, 22
set label_size, 10
set label_color, black
set label_outline_color, white
set label_position, [0.8, 0.8, 0.8]
{"".join(line + chr(10) for line in label_lines)}
{zoom_block}
ray {width}, {height}
png {output_name}, dpi=600
quit
"""


def resolve_pymol_bin(raw_pymol_bin: str) -> list[str]:
    if " " in raw_pymol_bin.strip():
        parts = shlex.split(raw_pymol_bin)
        if parts:
            executable = shutil.which(parts[0])
            if executable:
                return [executable] + parts[1:]
        return parts
    pymol_path = Path(raw_pymol_bin).expanduser()
    if "/" not in raw_pymol_bin and "\\" not in raw_pymol_bin:
        resolved = shutil.which(raw_pymol_bin)
        if resolved:
            return [resolved]
    if pymol_path.exists():
        return [str(pymol_path)]
    mac_fallback = Path("/Applications/PyMOL.app/Contents/MacOS/PyMOL")
    if mac_fallback.exists():
        return [str(mac_fallback)]
    raise FileNotFoundError(
        f"PyMOL executable was not found: {raw_pymol_bin}. "
        "Set PYMOL_BIN=/path/to/pymol or install a command-line pymol executable."
    )


def run_pymol(pymol_cmd: list[str], pml_path: Path, cwd: Path) -> None:
    subprocess.run(pymol_cmd + ["-cq", str(pml_path)], check=True, cwd=str(cwd))


def render_cases(args: argparse.Namespace, predictions_path: Path, cases_path: Path, output_dir: Path) -> list[dict[str, str]]:
    dataset_root = Path(args.dataset_root).resolve()
    predictions = read_tsv(predictions_path)
    cases = read_tsv(cases_path)
    pymol_bin = resolve_pymol_bin(args.pymol_bin) if not args.no_render else args.pymol_bin

    panel_dir = output_dir / "panels"
    pml_dir = output_dir / "pml"
    panel_dir.mkdir(parents=True, exist_ok=True)
    pml_dir.mkdir(parents=True, exist_ok=True)
    rendered = []
    for case in cases:
        case_id = case["case_id"]
        dataset = case["dataset"]
        protein_id = case["protein_id"]
        pdb_path = Path(case["pdb_path"]) if case.get("pdb_path") else Path("")
        if not pdb_path.exists():
            pdb_path = locate_pdb(dataset_root, dataset, protein_id)
        classes = classify_residues(dataset_root, predictions, dataset, protein_id, pdb_path)

        for view in ["overall", "zoom"]:
            image_path = panel_dir / f"figure3_{case_id}_{dataset}_{protein_id}_{view}.png"
            pml_path = pml_dir / f"figure3_{case_id}_{dataset}_{protein_id}_{view}.pml"
            pml_text = build_pml(
                pdb_path=pdb_path,
                output_name=image_path.name,
                residue_classes=classes,
                view=view,
                width=args.width,
                height=args.height,
                label_residues=not args.no_zoom_labels,
            )
            pml_path.write_text(pml_text)
            if not args.no_render:
                image_path.unlink(missing_ok=True)
                run_pymol(pymol_bin, pml_path, panel_dir)
                if not image_path.exists() or image_path.stat().st_size == 0:
                    raise RuntimeError(
                        "PyMOL finished but did not create the expected PNG: "
                        f"{image_path}. Check the PML file: {pml_path}"
                    )
            rendered.append({**case, "view": view, "image_path": str(image_path), "pml_path": str(pml_path)})
    return rendered


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Figure 3 structural visualization by exporting CatRes-GraphPLM predictions and controlling PyMOL."
    )
    parser.add_argument("--dataset-root", default=str(PROJECT_ROOT / "Dataset" / "raw_dataset"))
    parser.add_argument(
        "--model-code-dir",
        default=str(PROJECT_ROOT / "CatRes-GraphPLM"),
        help="Directory containing catres_graphplm_core.py.",
    )
    parser.add_argument(
        "--model-dir",
        default=str(PROJECT_ROOT / "CatRes-GraphPLM" / "runs" / "seed_1" / "pos_weight_cap_30" / "Model"),
    )
    parser.add_argument("--datasets", nargs="+", default=["EF_fold", "PC"], choices=TEST_DATASETS)
    parser.add_argument("--output-dir", default=str(DRAW_DIR / "outputs" / "figure3"))
    parser.add_argument("--pymol-bin", default="pymol")
    parser.add_argument("--pos-weight", type=float, default=None)
    parser.add_argument("--cpu", action="store_true", help="Force CPU when exporting predictions.")
    parser.add_argument("--width", type=int, default=2400)
    parser.add_argument("--height", type=int, default=1800)
    parser.add_argument("--min-tp", type=int, default=2, help="Minimum true positives preferred when choosing cases.")
    parser.add_argument("--no-zoom-labels", action="store_true", help="Disable sparse key-residue labels in zoom panels.")
    parser.add_argument("--prediction-tsv", default=None, help="Reuse an existing per-residue prediction TSV.")
    parser.add_argument("--cases-tsv", default=None, help="Reuse or provide a case TSV.")
    parser.add_argument("--no-export", action="store_true", help="Skip model prediction export and reuse --prediction-tsv.")
    parser.add_argument("--no-render", action="store_true", help="Write PML files but do not launch PyMOL.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = Path(args.prediction_tsv).resolve() if args.prediction_tsv else data_dir / "figure3_per_residue_predictions.tsv"
    case_metrics_path = data_dir / "figure3_case_metrics.tsv"
    cases_path = Path(args.cases_tsv).resolve() if args.cases_tsv else data_dir / "figure3_selected_cases.tsv"

    if not args.no_export and not prediction_path.exists():
        export_predictions(args, prediction_path, case_metrics_path)
    elif not prediction_path.exists():
        raise FileNotFoundError(f"Prediction TSV does not exist: {prediction_path}")

    if not cases_path.exists():
        if not case_metrics_path.exists():
            raise FileNotFoundError(
                f"Case TSV was not provided and case metrics do not exist: {case_metrics_path}. "
                "Run without --no-export or provide --cases-tsv."
            )
        chosen = choose_cases(case_metrics_path, args.datasets, args.min_tp)
        write_cases(chosen, cases_path)

    rendered = render_cases(args, prediction_path, cases_path, output_dir)
    rendered_path = data_dir / "figure3_rendered_panels.tsv"
    with rendered_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rendered[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rendered)

    print(f"[DONE] predictions: {prediction_path}")
    print(f"[DONE] selected cases: {cases_path}")
    print(f"[DONE] rendered panels: {rendered_path}")
    print(f"[DONE] output directory: {output_dir}")


if __name__ == "__main__":
    main()
