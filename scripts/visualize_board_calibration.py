#!/usr/bin/env python3
"""Draw the fixed-reference terminal-hole grid over the source photograph.

Run from the repository root:
    python -m pip install -r requirements.txt
    $env:PYTHONPATH = "src"  # PowerShell
    python scripts/visualize_board_calibration.py

Outputs:
    data/processed/board_recog/terminal_grid_overlay.png
    data/processed/board_recog/terminal_hole_centers.csv

The reference calibration is approximate. Inspect the PNG carefully; this
script visualizes the current model, it does not automatically detect holes.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = REPOSITORY_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    # Make direct execution work without requiring a separate PYTHONPATH setup.
    sys.path.insert(0, str(SRC_DIRECTORY))

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError as error:  # pragma: no cover - depends on local environment
    raise SystemExit(
        "Pillow is required for the calibration overlay. "
        "Install it with: python -m pip install -r requirements.txt"
    ) from error

from breadboard_buddy.recog.board_recog import NodeMapper


DEFAULT_IMAGE = REPOSITORY_ROOT / "data/raw/board_recog/topdown_830.jpg"
DEFAULT_OUTPUT = REPOSITORY_ROOT / "data/processed/board_recog/terminal_grid_overlay.png"
DEFAULT_CSV = REPOSITORY_ROOT / "data/processed/board_recog/terminal_hole_centers.csv"
EXPECTED_IMAGE_SIZE = (1280, 853)

UPPER_COLOR = (0, 190, 120)
LOWER_COLOR = (30, 150, 255)
OUTLINE_COLOR = (20, 20, 20)


def _load_font(size: int = 12) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def generate_overlay(
    image_path: Path,
    output_path: Path,
    csv_path: Path,
    *,
    radius: int = 4,
    show_labels: bool = True,
) -> int:
    """Render and export all 630 terminal-hole centres.

    Returns the number of terminal holes written to the CSV.
    """
    if radius < 1:
        raise ValueError("Marker radius must be at least 1 pixel.")
    if not image_path.is_file():
        raise FileNotFoundError(f"Reference image not found: {image_path}")

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    if image.size != EXPECTED_IMAGE_SIZE:
        raise ValueError(
            f"Reference calibration expects {EXPECTED_IMAGE_SIZE[0]}x{EXPECTED_IMAGE_SIZE[1]} "
            f"pixels, but received {image.width}x{image.height}. Use the original image "
            "or create a new calibration for the resized/camera image."
        )

    mapper = NodeMapper.for_reference_board()
    draw = ImageDraw.Draw(image)
    font = _load_font()
    rows_by_bank = {
        "upper": tuple("ABCDE"),
        "lower": tuple("FGHIJ"),
    }
    colors = {"upper": UPPER_COLOR, "lower": LOWER_COLOR}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=("bank", "row", "column", "image_x", "image_y", "node_id"),
        )
        writer.writeheader()

        for bank, row_labels in rows_by_bank.items():
            color = colors[bank]
            for row_index, row_label in enumerate(row_labels):
                for column in range(1, 64):
                    x, y = mapper.hole_center(bank, column, row_index)
                    node_id = mapper.profile.node_for_terminal(bank, column)
                    center_x, center_y = round(x), round(y)

                    # A ring plus centre pixel makes alignment errors easy to see
                    # without completely covering the original hole.
                    draw.ellipse(
                        (center_x - radius, center_y - radius,
                         center_x + radius, center_y + radius),
                        outline=OUTLINE_COLOR,
                        width=2,
                    )
                    draw.point((center_x, center_y), fill=color)

                    if show_labels and column in {1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 63} and row_index == 0:
                        label = str(column)
                        label_x = center_x - 5
                        label_y = center_y - 18 if bank == "upper" else center_y - 17
                        draw.text((label_x, label_y), label, fill=color, font=font,
                                  stroke_width=1, stroke_fill=(255, 255, 255))

                    writer.writerow({
                        "bank": bank,
                        "row": row_label,
                        "column": column,
                        "image_x": f"{x:.3f}",
                        "image_y": f"{y:.3f}",
                        "node_id": node_id,
                    })
                    count += 1

    image.save(output_path)
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE,
                        help=f"Source image (default: {DEFAULT_IMAGE})")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help=f"Overlay PNG path (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV,
                        help=f"Hole-coordinate CSV path (default: {DEFAULT_CSV})")
    parser.add_argument("--radius", type=int, default=4,
                        help="Overlay marker radius in pixels (default: 4)")
    parser.add_argument("--no-labels", action="store_true",
                        help="Hide the selected column-number labels")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        count = generate_overlay(
            args.image,
            args.output,
            args.csv,
            radius=args.radius,
            show_labels=not args.no_labels,
        )
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Generated {count} terminal-hole markers.")
    print(f"Overlay: {args.output}")
    print(f"Coordinates: {args.csv}")
    print("Calibration is approximate; visually verify the overlay before relying on pixel coordinates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
