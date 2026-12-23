#!/usr/bin/env python3
"""Detect terminal-hole candidates with OpenCV and compare them with the grid.

Run from the repository root:
    python -m pip install -r requirements.txt
    python scripts/validate_board_calibration.py

The detector finds dark blobs from the image itself inside broad terminal-bank
regions. The mapper is used afterward to associate blobs with expected
rows/columns and calculate positional error.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import cv2
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = REPOSITORY_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from breadboard_buddy.recog.board_recog import NodeMapper
from breadboard_buddy.recog.board_recog.validation.calibration_metrics import calculate_metrics
from breadboard_buddy.recog.board_recog.validation.coordinate_matcher import match_hole_candidates
from breadboard_buddy.recog.board_recog.validation.hole_detector import detect_hole_candidates


DEFAULT_IMAGE = REPOSITORY_ROOT / "data/raw/board_recog/topdown_830.jpg"
DEFAULT_OVERLAY = REPOSITORY_ROOT / "data/processed/board_recog/opencv_detection_overlay.png"
DEFAULT_CSV = REPOSITORY_ROOT / "data/processed/board_recog/calibration_errors.csv"


def terminal_regions(
    mapper: NodeMapper,
    image_shape: tuple[int, ...],
    margin_fraction: float = 0.55,
) -> dict[str, tuple[int, int, int, int]]:
    """Build broad terminal-bank ROIs, not per-hole detection windows."""
    height, width = image_shape[:2]
    regions = {}
    for bank in ("upper", "lower"):
        row_labels = mapper.profile.bank(bank).rows
        points = [
            mapper.hole_center(bank, column, row)
            for column in (1, mapper.profile.columns)
            for row in (0, len(row_labels) - 1)
        ]
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        x_pitch = abs(
            mapper.hole_center(bank, 2, 0)[0] - mapper.hole_center(bank, 1, 0)[0]
        )
        y_pitch = abs(
            mapper.hole_center(bank, 1, 1)[1] - mapper.hole_center(bank, 1, 0)[1]
        )
        margin_x = x_pitch * margin_fraction
        margin_y = y_pitch * margin_fraction
        regions[bank] = (
            max(0, int(np.floor(min(xs) - margin_x))),
            max(0, int(np.floor(min(ys) - margin_y))),
            min(width, int(np.ceil(max(xs) + margin_x))),
            min(height, int(np.ceil(max(ys) + margin_y))),
        )
    return regions


def write_error_csv(path: Path, report) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "status", "bank", "row", "column", "node_id",
        "predicted_x", "predicted_y", "detected_x", "detected_y", "error_px",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for match in report.matches:
            hole = match.expected
            writer.writerow({
                "status": "matched",
                "bank": hole.bank,
                "row": hole.row,
                "column": hole.column,
                "node_id": hole.node_id,
                "predicted_x": f"{hole.x:.3f}",
                "predicted_y": f"{hole.y:.3f}",
                "detected_x": f"{match.detected.x:.3f}",
                "detected_y": f"{match.detected.y:.3f}",
                "error_px": f"{match.error_px:.3f}",
            })
        for hole in report.missed:
            writer.writerow({
                "status": "missed",
                "bank": hole.bank,
                "row": hole.row,
                "column": hole.column,
                "node_id": hole.node_id,
                "predicted_x": f"{hole.x:.3f}",
                "predicted_y": f"{hole.y:.3f}",
            })
        for candidate in report.extra:
            writer.writerow({
                "status": "extra_candidate",
                "bank": candidate.bank,
                "detected_x": f"{candidate.x:.3f}",
                "detected_y": f"{candidate.y:.3f}",
            })


def draw_validation_overlay(image: np.ndarray, report) -> np.ndarray:
    """Draw predicted and image-detected positions without hiding the source."""
    overlay = image.copy()
    # Matched: orange predicted centre, green detected centre, cyan error vector.
    for match in report.matches:
        predicted = (round(match.expected.x), round(match.expected.y))
        detected = (round(match.detected.x), round(match.detected.y))
        cv2.line(overlay, predicted, detected, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.circle(overlay, predicted, 2, (0, 140, 255), -1, cv2.LINE_AA)
        cv2.circle(overlay, detected, 3, (0, 220, 0), 1, cv2.LINE_AA)

    # Missed predictions are red; unassigned image candidates are magenta.
    for hole in report.missed:
        cv2.circle(
            overlay, (round(hole.x), round(hole.y)), 4, (0, 0, 255), 1, cv2.LINE_AA
        )
    for candidate in report.extra:
        cv2.circle(
            overlay, (round(candidate.x), round(candidate.y)), 4,
            (255, 0, 255), 1, cv2.LINE_AA
        )
    return overlay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--overlay", type=Path, default=DEFAULT_OVERLAY)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument(
        "--max-distance",
        type=float,
        default=8.0,
        help="Maximum candidate-to-predicted-hole distance in pixels.",
    )
    parser.add_argument(
        "--blackhat-kernel",
        type=int,
        default=13,
        help="Odd morphology kernel size; larger values target larger dark features.",
    )
    parser.add_argument("--min-contrast", type=float, default=3.0)
    parser.add_argument("--min-circularity", type=float, default=0.30)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.image.is_file():
        print(f"Image not found: {args.image}", file=sys.stderr)
        return 1

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        print(f"OpenCV could not decode image: {args.image}", file=sys.stderr)
        return 1

    mapper = NodeMapper.for_reference_board()
    regions = terminal_regions(mapper, image.shape)
    candidates = detect_hole_candidates(
        image,
        regions,
        blackhat_kernel=args.blackhat_kernel,
        min_contrast=args.min_contrast,
        min_circularity=args.min_circularity,
    )
    report = match_hole_candidates(
        mapper,
        candidates,
        max_distance_px=args.max_distance,
    )
    metrics = calculate_metrics(report, candidate_count=len(candidates))

    args.overlay.parent.mkdir(parents=True, exist_ok=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    overlay = draw_validation_overlay(image, report)
    if not cv2.imwrite(str(args.overlay), overlay):
        print(f"Could not write overlay: {args.overlay}", file=sys.stderr)
        return 1
    write_error_csv(args.csv, report)

    print(f"Expected terminal holes : {metrics.expected_count}")
    print(f"OpenCV candidates       : {metrics.candidate_count}")
    print(f"Matched holes           : {metrics.matched_count}")
    print(f"Missed expected holes   : {metrics.missed_count}")
    print(f"Extra candidates        : {metrics.extra_count}")
    print(f"Detection/match rate    : {metrics.detection_rate:.1%}")
    if metrics.mean_error_px is not None:
        print(f"Mean centre error       : {metrics.mean_error_px:.2f} px")
        print(f"Median centre error     : {metrics.median_error_px:.2f} px")
        print(f"95th percentile error   : {metrics.p95_error_px:.2f} px")
        print(f"Maximum centre error    : {metrics.max_error_px:.2f} px")
    else:
        print("No candidates matched. Try adjusting the detector parameters.")
    print(f"Detection overlay       : {args.overlay}")
    print(f"Error report            : {args.csv}")
    print("Note: this is a classical OpenCV baseline; review detections before trusting calibration.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
