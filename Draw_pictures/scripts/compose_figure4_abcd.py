#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
DRAW_DIR = SCRIPT_DIR.parent
DEFAULT_FINAL_DIR = DRAW_DIR / "outputs" / "figure4" / "final"
DEFAULT_AB = DEFAULT_FINAL_DIR / "Figure4_AB_tsne.png"
DEFAULT_CD = DEFAULT_FINAL_DIR / "Figure4_CD_structural_interpretation.png"


def resize_to_width(image: Image.Image, width: int) -> Image.Image:
    if image.width == width:
        return image
    height = round(image.height * width / image.width)
    return image.resize((width, height), Image.Resampling.LANCZOS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compose Figure 4A-D into a single manuscript-ready image.")
    parser.add_argument("--ab", default=str(DEFAULT_AB), help="Figure 4A/B PNG.")
    parser.add_argument("--cd", default=str(DEFAULT_CD), help="Figure 4C/D PNG.")
    parser.add_argument("--output-dir", default=str(DEFAULT_FINAL_DIR))
    parser.add_argument("--target-width", type=int, default=4800, help="Output image width in pixels.")
    parser.add_argument("--gap", type=int, default=90, help="White gap between A/B and C/D panels in pixels.")
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ab_path = Path(args.ab).resolve()
    cd_path = Path(args.cd).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ab = Image.open(ab_path).convert("RGB")
    cd = Image.open(cd_path).convert("RGB")

    target_width = min(args.target_width, ab.width, cd.width)
    ab = resize_to_width(ab, target_width)
    cd = resize_to_width(cd, target_width)

    canvas_height = ab.height + args.gap + cd.height
    canvas = Image.new("RGB", (target_width, canvas_height), "white")
    canvas.paste(ab, (0, 0))
    canvas.paste(cd, (0, ab.height + args.gap))

    png_path = output_dir / "Figure4_ABCD_combined.png"
    pdf_path = output_dir / "Figure4_ABCD_combined.pdf"
    canvas.save(png_path, dpi=(args.dpi, args.dpi))
    canvas.save(pdf_path, "PDF", resolution=args.dpi)

    print(f"[DONE] {png_path}")
    print(f"[DONE] {pdf_path}")


if __name__ == "__main__":
    main()
