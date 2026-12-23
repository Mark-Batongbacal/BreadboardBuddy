#!/usr/bin/env python3
"""Detect terminal holes and fit the breadboard grid directly from the image.

Run from the repository root:
    python -m pip install -r requirements.txt
    python scripts/validate_board_calibration.py

The historical script name is retained, but this version no longer compares
OpenCV candidates against the manually estimated reference calibration. It
fits the 63 x 5 terminal grids from image candidates instead.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = REPOSITORY_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from breadboard_buddy.recog.board_recog import STANDARD_830
from breadboard_buddy.recog.board_recog.validation.grid_fitter import (
    BoardGridFit,
    fit_board_grid,
)
from breadboard_buddy.recog.board_recog.validation.hole_detector import (
    HoleCandidate,
    detect_hole_candidates,
)


DEFAULT_IMAGE = REPOSITORY_ROOT / "data/raw/board_recog/topdown_830.jpg"
DEFAULT_OVERLAY = REPOSITORY_ROOT / "data/processed/board_recog/opencv_detection_overlay.png"
DEFAULT_CSV = REPOSITORY_ROOT / "data/processed/board_recog/calibration_errors.csv"
DEFAULT_CALIBRATION = REPOSITORY_ROOT / "data/processed/board_recog/opencv_grid_calibration.json"


def terminal_regions(
    image_shape: tuple[int, ...],
    upper_roi: tuple[int, int, int, int] | None = None,
    lower_roi: tuple[int, int, int, int] | None = None,
) -> dict[str, tuple[int, int, int, int]]:
    """Return coarse search strips without consulting a pixel calibration.

    The defaults fit the composition of topdown_830.jpg. They are broad
    terminal-bank regions, not per-hole windows or expected coordinates.
    Other camera views can override them with --upper-roi/--lower-roi.
    """
    height, width = image_shape[:2]
    return {
        "upper": upper_roi or (
            round(width * 0.04), round(height * 0.34),
            round(width * 0.98), round(height * 0.49),
        ),
        "lower": lower_roi or (
            round(width * 0.04), round(height * 0.49),
            round(width * 0.98), round(height * 0.64),
        ),
    }


def draw_grid_fit_overlay(
    image: np.ndarray,
    candidates: list[HoleCandidate],
    result: BoardGridFit,
) -> np.ndarray:
    """Draw the fitted grid, assigned detections, residuals, and unmatched blobs."""
    overlay = image.copy()
    assignments = {
        (item.bank, item.row_index, item.column): item
        for item in result.assignments
    }

    for bank_fit in result.banks:
        for row_index in range(bank_fit.calibration.rows):
            for column in range(1, bank_fit.calibration.columns + 1):
                predicted = bank_fit.calibration.grid_to_image(column, row_index)
                predicted_point = (round(predicted[0]), round(predicted[1]))
                assignment = assignments.get((bank_fit.name, row_index, column))
                if assignment is None:
                    cv2.circle(
                        overlay, predicted_point, 4, (0, 0, 255), 1, cv2.LINE_AA
                    )
                    continue

                detected_point = (
                    round(assignment.detected_x),
                    round(assignment.detected_y),
                )
                cv2.line(
                    overlay, predicted_point, detected_point,
                    (255, 255, 0), 1, cv2.LINE_AA,
                )
                cv2.circle(
                    overlay, predicted_point, 2, (0, 140, 255), -1, cv2.LINE_AA
                )
                cv2.circle(
                    overlay, detected_point, 3, (0, 220, 0), 1, cv2.LINE_AA
                )

    for candidate_index in result.unmatched_candidate_indices:
        candidate = candidates[candidate_index]
        cv2.circle(
            overlay,
            (round(candidate.x), round(candidate.y)),
            4,
            (255, 0, 255),
            1,
            cv2.LINE_AA,
        )

    return overlay


def write_grid_csv(
    path: Path,
    candidates: list[HoleCandidate],
    result: BoardGridFit,
) -> None:
    """Write one row per logical hole plus any unmatched image candidates."""
    path.parent.mkdir(parents=True, exist_ok=True)
    assignment_map = {
        (item.bank, item.row_index, item.column): item
        for item in result.assignments
    }
    fields = (
        "status", "candidate_index", "bank", "row", "column", "node_id",
        "predicted_x", "predicted_y", "detected_x", "detected_y", "error_px",
    )

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        for bank_fit in result.banks:
            bank_profile = STANDARD_830.bank(bank_fit.name)
            for row_index, row_label in enumerate(bank_profile.rows):
                for column in range(1, bank_fit.calibration.columns + 1):
                    assignment = assignment_map.get((bank_fit.name, row_index, column))
                    predicted_x, predicted_y = bank_fit.calibration.grid_to_image(
                        column, row_index
                    )
                    row = {
                        "status": "matched" if assignment else "missing_detection",
                        "bank": bank_fit.name,
                        "row": row_label,
                        "column": column,
                        "node_id": STANDARD_830.node_for_terminal(bank_fit.name, column),
                        "predicted_x": f"{predicted_x:.3f}",
                        "predicted_y": f"{predicted_y:.3f}",
                    }
                    if assignment:
                        row.update({
                            "candidate_index": assignment.candidate_index,
                            "detected_x": f"{assignment.detected_x:.3f}",
                            "detected_y": f"{assignment.detected_y:.3f}",
                            "error_px": f"{assignment.error_px:.3f}",
                        })
                    writer.writerow(row)

        for candidate_index in result.unmatched_candidate_indices:
            candidate = candidates[candidate_index]
            writer.writerow({
                "status": "unmatched_candidate",
                "candidate_index": candidate_index,
                "bank": candidate.bank,
                "detected_x": f"{candidate.x:.3f}",
                "detected_y": f"{candidate.y:.3f}",
            })


def write_calibration_json(
    path: Path,
    result: BoardGridFit,
    image_shape: tuple[int, ...],
    image_path: Path,
) -> None:
    """Persist the fitted affine coefficients and fit diagnostics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": "opencv_candidate_lattice_fit",
        "source_image": str(image_path),
        "image_width": int(image_shape[1]),
        "image_height": int(image_shape[0]),
        "columns": STANDARD_830.columns,
        "rows_per_bank": 5,
        "candidate_count": result.candidate_count,
        "matched_count": result.matched_count,
        "missing_count": result.missing_count,
        "unmatched_candidate_count": len(result.unmatched_candidate_indices),
        "banks": {},
        "interpretation": (
            "Residuals measure agreement between candidates and the fitted grid. "
            "They are not independent ground-truth detection accuracy metrics."
        ),
    }

    for bank_fit in result.banks:
        payload["banks"][bank_fit.name] = {
            "column_coefficients": list(bank_fit.calibration.column_coefficients),
            "row_coefficients": list(bank_fit.calibration.row_coefficients),
            "column_pitch_px": bank_fit.column_pitch_px,
            "row_pitch_px": bank_fit.row_pitch_px,
            "assigned_count": len(bank_fit.assignments),
            "coverage": bank_fit.coverage,
            "median_grid_fit_residual_px": bank_fit.median_residual_px,
            "p95_grid_fit_residual_px": bank_fit.p95_residual_px,
        }

    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--overlay", type=Path, default=DEFAULT_OVERLAY)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--calibration-json", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument(
        "--upper-roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
        help="Override upper-bank search rectangle in image pixels.",
    )
    parser.add_argument(
        "--lower-roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
        help="Override lower-bank search rectangle in image pixels.",
    )
    parser.add_argument("--blackhat-kernel", type=int, default=13)
    parser.add_argument("--min-contrast", type=float, default=3.0)
    parser.add_argument("--min-circularity", type=float, default=0.30)
    parser.add_argument("--fit-iterations", type=int, default=6)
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

    regions = terminal_regions(
        image.shape,
        tuple(args.upper_roi) if args.upper_roi else None,
        tuple(args.lower_roi) if args.lower_roi else None,
    )
    candidates = detect_hole_candidates(
        image,
        regions,
        blackhat_kernel=args.blackhat_kernel,
        min_contrast=args.min_contrast,
        min_circularity=args.min_circularity,
    )

    try:
        result = fit_board_grid(
            candidates,
            profile=STANDARD_830,
            max_iterations=args.fit_iterations,
        )
    except ValueError as error:
        print(f"Grid fitting failed: {error}", file=sys.stderr)
        print(f"OpenCV candidates: {len(candidates)}", file=sys.stderr)
        return 2

    args.overlay.parent.mkdir(parents=True, exist_ok=True)
    overlay = draw_grid_fit_overlay(image, candidates, result)
    if not cv2.imwrite(str(args.overlay), overlay):
        print(f"Could not write overlay: {args.overlay}", file=sys.stderr)
        return 1

    write_grid_csv(args.csv, candidates, result)
    write_calibration_json(args.calibration_json, result, image.shape, args.image)

    print(f"Expected terminal holes     : {STANDARD_830.terminal_point_count}")
    print(f"OpenCV candidates           : {len(candidates)}")
    print(f"Assigned to fitted grid     : {result.matched_count}")
    print(f"Unfilled grid positions     : {result.missing_count}")
    print(f"Unmatched candidates        : {len(result.unmatched_candidate_indices)}")
    for bank_fit in result.banks:
        print(
            f"{bank_fit.name.title():<26}: {len(bank_fit.assignments):3d}/315 assigned, "
            f"median residual {bank_fit.median_residual_px:.2f} px, "
            f"p95 {bank_fit.p95_residual_px:.2f} px"
        )
    print(f"Grid overlay                : {args.overlay}")
    print(f"Grid assignment CSV         : {args.csv}")
    print(f"Fitted calibration JSON     : {args.calibration_json}")
    print(
        "Note: residuals measure fit consistency, not independent detection accuracy. "
        "Inspect the overlay before using the calibration."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
