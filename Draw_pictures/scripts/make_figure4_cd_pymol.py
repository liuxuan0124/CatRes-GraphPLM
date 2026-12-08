#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DRAW_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = DRAW_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from make_figure3_pymol import (  # noqa: E402
    PdbResidue,
    classify_residues,
    locate_pdb,
    pymol_color_command,
    read_tsv,
    resolve_pymol_bin,
    run_pymol,
    selection_for_residues,
)

FIGURE4_COLORS = {
    "protein": (0.435, 0.686, 0.702),  # #6FAFB3
    "pocket": (0.498, 0.690, 0.412),  # #7FB069
    "tp": (0.902, 0.494, 0.133),  # #E67E22
    "fp": (0.690, 0.480, 0.630),  # #B07AA1
    "fn": (0.310, 0.470, 0.650),  # #4E79A7
    "ligand": (0.780, 0.486, 0.122),  # #C77C1F
    "grayline": (0.700, 0.700, 0.700),
    "label": (0.130, 0.130, 0.130),  # #222222
}

DEFAULT_PREDICTIONS = DRAW_DIR / "outputs" / "figure3" / "data" / "figure3_per_residue_predictions.tsv"
DEFAULT_CASE_METRICS = DRAW_DIR / "outputs" / "figure3" / "data" / "figure3_case_metrics.tsv"
DEFAULT_OUTPUT_DIR = DRAW_DIR / "outputs" / "figure4"


def write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def choose_case_rows(case_metrics_path: Path) -> list[dict[str, str]]:
    rows = read_tsv(case_metrics_path)
    rows = [row for row in rows if row.get("has_pdb") == "1"]

    success = [
        row
        for row in rows
        if row["dataset"] in {"EF_fold", "EF_superfamily"}
        and int(row["tp"]) >= 3
        and int(row["fp"]) == 0
        and int(row["fn"]) == 0
    ]
    success.sort(key=lambda row: (float(row["f1"]), int(row["tp"]), row["dataset"], row["protein_id"]), reverse=True)

    explanatory = [
        row
        for row in rows
        if row["dataset"] in {"PC", "HA_superfamily", "EF_superfamily", "EF_fold"}
        and int(row["tp"]) >= 2
        and int(row["fp"]) >= 1
    ]
    explanatory.sort(
        key=lambda row: (
            row["dataset"] != "PC",
            -float(row["f1"]),
            -int(row["tp"]),
            int(row["fp"]),
            row["protein_id"],
        )
    )

    chosen: list[dict[str, str]] = []
    if success:
        chosen.append(success[0])
    if explanatory:
        for row in explanatory:
            if not chosen or (row["dataset"], row["protein_id"]) != (chosen[0]["dataset"], chosen[0]["protein_id"]):
                chosen.append(row)
                break

    if len(chosen) < 2:
        fallback = [row for row in rows if int(row["tp"]) >= 1]
        fallback.sort(key=lambda row: (float(row["f1"]), int(row["tp"]), -int(row["fp"])), reverse=True)
        for row in fallback:
            key = (row["dataset"], row["protein_id"])
            if all((old["dataset"], old["protein_id"]) != key for old in chosen):
                chosen.append(row)
            if len(chosen) >= 2:
                break

    if len(chosen) < 2:
        raise RuntimeError(f"Could not choose two suitable Figure 4C/D cases from {case_metrics_path}")

    output_rows = []
    for idx, row in enumerate(chosen[:2], start=1):
        output_rows.append(
            {
                "case_id": f"case{idx}",
                "panel": "C" if idx == 1 else "D",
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
    return output_rows


def preferred_label_residues(
    residue_classes: dict[str, list[PdbResidue]],
    panel: str,
    max_labels: int,
) -> list[tuple[str, PdbResidue]]:
    preferred = {
        "C": {"tp": ["29", "96", "15"]},
        "D": {"tp": ["66", "71", "91"], "fp": ["107"]},
    }
    panel_max_labels = {"C": min(max_labels, 3), "D": min(max_labels, 4)}
    target_max = panel_max_labels.get(panel, max_labels)
    selected: list[tuple[str, PdbResidue]] = []
    used: set[tuple[str, str, str]] = set()
    for class_name in ["tp", "fp", "fn"]:
        by_resi = {item.resi + item.icode: item for item in residue_classes[class_name]}
        for resi in preferred.get(panel, {}).get(class_name, []):
            item = by_resi.get(resi)
            if item is None:
                continue
            key = (class_name, item.chain, item.resi + item.icode)
            if key not in used:
                selected.append((class_name, item))
                used.add(key)
            if len(selected) >= target_max:
                return selected
    for class_name in ["tp", "fp", "fn"]:
        for item in residue_classes[class_name]:
            key = (class_name, item.chain, item.resi + item.icode)
            if key not in used:
                selected.append((class_name, item))
                used.add(key)
            if len(selected) >= target_max:
                return selected
    return selected


def label_lines_for_zoom(residue_classes: dict[str, list[PdbResidue]], panel: str, max_labels: int) -> str:
    lines = []
    for class_name, item in preferred_label_residues(residue_classes, panel, max_labels):
        resi = item.resi + item.icode
        chain_filter = "" if item.chain == "_" else f" and chain {item.chain}"
        label = item.resn.title() + "-" + item.resi + item.icode
        lines.append(f'label {class_name}_res and name CA{chain_filter} and resi {resi}, "{label}"')
    return "\n".join(lines)


def build_pml(
    pdb_path: Path,
    output_name: str,
    object_name: str,
    residue_classes: dict[str, list[PdbResidue]],
    view: str,
    width: int,
    height: int,
    max_zoom_labels: int,
    pocket_radius: float,
) -> str:
    tp_sel = selection_for_residues(residue_classes["tp"])
    fp_sel = selection_for_residues(residue_classes["fp"])
    fn_sel = selection_for_residues(residue_classes["fn"])
    panel = "C" if "Figure4C" in output_name else "D" if "Figure4D" in output_name else ""
    label_block = label_lines_for_zoom(residue_classes, panel, max_zoom_labels) if view == "zoom" else ""

    common = f"""
reinitialize
bg_color white
set ray_opaque_background, off
set orthoscopic, on
set antialias, 2
set specular, 0.2
set ambient, 0.55
set direct, 0.45
set reflect, 0.15
set depth_cue, 0
set cartoon_fancy_helices, 1
set cartoon_sampling, 14
set cartoon_smooth_loops, 1
set stick_quality, 18
set sphere_quality, 3
set label_font_id, 7
set label_size, 18
set label_color, black
set dash_gap, 0.3
set dash_width, 2.0
set dash_radius, 0.08
{pymol_color_command("col_backbone", FIGURE4_COLORS["protein"])}
{pymol_color_command("col_tp", FIGURE4_COLORS["tp"])}
{pymol_color_command("col_fp", FIGURE4_COLORS["fp"])}
{pymol_color_command("col_fn", FIGURE4_COLORS["fn"])}
{pymol_color_command("col_pocket", FIGURE4_COLORS["pocket"])}
{pymol_color_command("col_ligand", FIGURE4_COLORS["ligand"])}
{pymol_color_command("col_grayline", FIGURE4_COLORS["grayline"])}
{pymol_color_command("col_label", FIGURE4_COLORS["label"])}
load "{pdb_path}", {object_name}
remove solvent
hide everything, all
show cartoon, polymer.protein
color col_backbone, polymer.protein
select ligand, hetatm and not solvent
show sticks, ligand
show spheres, ligand and inorganic
color col_ligand, ligand
select tp_res, {tp_sel}
select fp_res, {fp_sel}
select fn_res, {fn_sel}
select key_res, tp_res or fp_res or fn_res
show sticks, key_res
color col_tp, tp_res
color col_fp, fp_res
color col_fn, fn_res
set label_outline_color, white
set label_position, [1.0, 1.0, 1.0]
"""
    if view == "overall":
        view_block = """
set cartoon_transparency, 0.00, polymer.protein
set stick_radius, 0.34, tp_res
set stick_radius, 0.26, fp_res or fn_res
set sphere_scale, 0.70, ligand
hide lines, polymer.protein
hide nonbonded, polymer.protein
orient polymer.protein
zoom polymer.protein, 6
clip slab, 120
"""
    else:
        zoom_distance = 4.5 if panel == "C" else 5.0
        view_block = f"""
set cartoon_transparency, 0.45, polymer.protein
select pocket, byres ((polymer.protein) within {pocket_radius:.1f} of key_res) and not key_res
show sticks, pocket
color col_pocket, pocket
set stick_radius, 0.15, pocket
set stick_radius, 0.34, tp_res
set stick_radius, 0.30, fp_res
set stick_radius, 0.28, fn_res
set sphere_scale, 0.90, ligand
set label_size, 18
set label_color, col_label
{label_block}
orient key_res
zoom key_res, {zoom_distance:.1f}
clip slab, 42
"""
    return (
        common
        + view_block
        + f"""
ray {width}, {height}
png {output_name}, dpi=600
quit
"""
    )


def render(args: argparse.Namespace, cases_path: Path) -> list[dict[str, str]]:
    output_dir = Path(args.output_dir).resolve()
    panel_dir = output_dir / "panels"
    pml_dir = output_dir / "pml"
    data_dir = output_dir / "data"
    panel_dir.mkdir(parents=True, exist_ok=True)
    pml_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    dataset_root = Path(args.dataset_root).resolve()
    predictions = read_tsv(Path(args.prediction_tsv).resolve())
    cases = read_tsv(cases_path)
    pymol_cmd = resolve_pymol_bin(args.pymol_bin) if not args.no_render else []

    rendered = []
    for case in cases:
        dataset = case["dataset"]
        protein_id = case["protein_id"]
        pdb_path = Path(case.get("pdb_path", ""))
        if not pdb_path.exists():
            pdb_path = locate_pdb(dataset_root, dataset, protein_id)
        classes = classify_residues(dataset_root, predictions, dataset, protein_id, pdb_path)
        for view in ["overall", "zoom"]:
            image_name = f"Figure4{case['panel']}_{view}.png"
            image_path = panel_dir / image_name
            pml_path = pml_dir / image_name.replace(".png", ".pml")
            pml_path.write_text(
                build_pml(
                    pdb_path=pdb_path,
                    output_name=image_name,
                    object_name=f"case{case['panel']}",
                    residue_classes=classes,
                    view=view,
                    width=args.width,
                    height=args.height,
                    max_zoom_labels=args.max_zoom_labels,
                    pocket_radius=args.pocket_radius,
                )
            )
            if not args.no_render:
                image_path.unlink(missing_ok=True)
                run_pymol(pymol_cmd, pml_path, panel_dir)
                if not image_path.exists() or image_path.stat().st_size == 0:
                    raise RuntimeError(f"PyMOL did not create {image_path}")
            rendered.append(
                {
                    **case,
                    "view": view,
                    "pdb_path": str(pdb_path),
                    "image_path": str(image_path),
                    "pml_path": str(pml_path),
                }
            )
    rendered_path = data_dir / "figure4_cd_rendered_panels.tsv"
    write_tsv(rendered_path, rendered)
    print(f"[DONE] cases: {cases_path}")
    print(f"[DONE] rendered panels: {rendered_path}")
    print(f"[DONE] panel directory: {panel_dir}")
    return rendered


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render Figure 4C/D overall and active-site zoom panels with PyMOL.")
    parser.add_argument("--dataset-root", default=str(PROJECT_ROOT / "Dataset" / "raw_dataset"))
    parser.add_argument("--prediction-tsv", default=str(DEFAULT_PREDICTIONS))
    parser.add_argument("--case-metrics-tsv", default=str(DEFAULT_CASE_METRICS))
    parser.add_argument("--cases-tsv", default=str(DEFAULT_OUTPUT_DIR / "data" / "figure4_cd_selected_cases.tsv"))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--pymol-bin", default="pymol")
    parser.add_argument("--width", type=int, default=2400)
    parser.add_argument("--height", type=int, default=1800)
    parser.add_argument("--max-zoom-labels", type=int, default=4)
    parser.add_argument("--pocket-radius", type=float, default=3.5, help="Pocket radius in Angstrom for zoom panels.")
    parser.add_argument("--refresh-cases", action="store_true", help="Rechoose C/D cases even if the cases TSV exists.")
    parser.add_argument("--no-render", action="store_true", help="Write PML files but do not launch PyMOL.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases_path = Path(args.cases_tsv).resolve()
    if args.refresh_cases or not cases_path.exists():
        rows = choose_case_rows(Path(args.case_metrics_tsv).resolve())
        write_tsv(cases_path, rows)
    render(args, cases_path)


if __name__ == "__main__":
    main()
