#!/usr/bin/env python3
"""Detect terminal holes and fit the breadboard grid directly from the image.

Run from the repository root:
    python -m pip install -r requirements.txt
    python scripts/validate_board_calibration.py

The script saves the fitted grid plus detector diagnostics explaining which
contours were rejected. For a missing grid cell, it also saves a zoomed panel
of the source image, black-hat response, and binary mask at that location.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = REPOSITORY_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from breadboard_buddy.recog.board_recog import STANDARD_830
from breadboard_buddy.recog.board_recog.validation.grid_fitter import (
    BoardGridFit,
    RowClusterQualityError,
    fit_board_grid,
)
from breadboard_buddy.recog.board_recog.validation.hole_detector import (
    HoleCandidate,
    detect_hole_candidates,
)
from breadboard_buddy.recog.board_recog.validation.image_orientation import (
    normalize_board_orientation,
)


DEFAULT_IMAGE = REPOSITORY_ROOT / "data/raw/board_recog/topdown_830.jpg"
DEFAULT_OVERLAY = REPOSITORY_ROOT / "data/processed/board_recog/opencv_detection_overlay.png"
DEFAULT_CSV = REPOSITORY_ROOT / "data/processed/board_recog/calibration_errors.csv"
DEFAULT_CALIBRATION = REPOSITORY_ROOT / "data/processed/board_recog/opencv_grid_calibration.json"
DEFAULT_DIAGNOSTICS_JSON = REPOSITORY_ROOT / "data/processed/board_recog/opencv_detector_diagnostics.json"
DEFAULT_DIAGNOSTICS_IMAGE = REPOSITORY_ROOT / "data/processed/board_recog/opencv_missing_hole_diagnostics.png"


def terminal_regions(
    image_shape: tuple[int, ...],
    upper_roi: tuple[int, int, int, int] | None = None,
    lower_roi: tuple[int, int, int, int] | None = None,
) -> dict[str, tuple[int, int, int, int]]:
    """Return coarse search strips without consulting a pixel calibration.

    The defaults fit the composition of topdown_830.png. They are broad
    terminal-bank regions, not per-hole windows or expected coordinates.
    ROI overrides are expressed in source-image pixels and are transformed
    automatically when --rotate-180 is enabled.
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


def _missing_cell_details(
    result: BoardGridFit,
    detector_diagnostics: dict[str, Any],
    *,
    nearby_radius_px: float = 10.0,
) -> list[dict[str, Any]]:
    """Attach nearby rejected/accepted contours to each unfilled grid position."""
    details: list[dict[str, Any]] = []
    for bank_fit in result.banks:
        bank_report = detector_diagnostics.get(bank_fit.name, {})
        contours = bank_report.get("contours", [])
        for row_index, column_index in bank_fit.missing_cells:
            x, y = bank_fit.calibration.grid_to_image(
                column_index + 1, row_index
            )
            nearby = []
            for contour in contours:
                center = contour.get("center")
                if not center:
                    continue
                distance = float(np.hypot(center[0] - x, center[1] - y))
                if distance <= nearby_radius_px:
                    nearby.append({
                        **contour,
                        "distance_to_missing_center_px": round(distance, 3),
                    })
            nearby.sort(key=lambda item: item["distance_to_missing_center_px"])
            row_label = STANDARD_830.bank(bank_fit.name).rows[row_index]
            details.append({
                "bank": bank_fit.name,
                "row": row_label,
                "column": column_index + 1,
                "predicted_x": round(float(x), 3),
                "predicted_y": round(float(y), 3),
                "nearby_radius_px": nearby_radius_px,
                "nearby_contour_count": len(nearby),
                "nearby_contours": nearby,
            })
    return details


def write_detector_diagnostics_json(
    path: Path,
    detector_diagnostics: dict[str, Any],
    missing_cells: list[dict[str, Any]],
    regions: dict[str, tuple[int, int, int, int]],
    parameters: dict[str, Any],
    candidate_count: int,
    fit_quality: dict[str, Any] | None = None,
) -> None:
    """Write detector evidence and optional grid-fit quality diagnostics."""
    payload = {
        "method": "opencv_contour_filter_diagnostics",
        "coordinate_frame": (
            "source image rotated 180 degrees before processing"
            if parameters.get("input_rotation_degrees") == 180
            else "source image"
        ),
        "candidate_count_after_deduplication": candidate_count,
        "detector_parameters": parameters,
        "search_regions": {key: list(value) for key, value in regions.items()},
        "banks": {},
        "missing_grid_cells": missing_cells,
        "fit_quality": fit_quality or {"status": "not_run"},
        "interpretation": (
            "A contour absent near a missing grid cell may have failed at "
            "black-hat/threshold/contour extraction. A nearby contour with a "
            "rejection value identifies the first filter that rejected it."
        ),
    }

    for bank, report in detector_diagnostics.items():
        rejection_counts = report.get("filter_rejections", {})
        payload["banks"][bank] = {
            key: value
            for key, value in report.items()
            if key != "contours"
        }
        payload["banks"][bank]["contour_rejection_counts"] = rejection_counts
        payload["banks"][bank]["contour_summaries"] = report.get("contours", [])

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def _crop_around(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    half_size: int,
    *,
    fill_value: int = 0,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Return a fixed-size crop and its intended top-left image coordinate.

    The requested crop is padded when it crosses an image or ROI boundary.
    Keeping a constant size ensures source, black-hat, and mask panels can be
    displayed side by side even when a missing hole is near an ROI edge.
    """
    center_x_int = int(round(center_x))
    center_y_int = int(round(center_y))
    target_x0 = center_x_int - half_size
    target_y0 = center_y_int - half_size
    target_x1 = center_x_int + half_size + 1
    target_y1 = center_y_int + half_size + 1

    source_x0 = max(0, target_x0)
    source_y0 = max(0, target_y0)
    source_x1 = min(image.shape[1], target_x1)
    source_y1 = min(image.shape[0], target_y1)
    crop = image[source_y0:source_y1, source_x0:source_x1].copy()

    pad_left = source_x0 - target_x0
    pad_top = source_y0 - target_y0
    pad_right = target_x1 - source_x1
    pad_bottom = target_y1 - source_y1
    if any(value > 0 for value in (pad_left, pad_top, pad_right, pad_bottom)):
        crop = cv2.copyMakeBorder(
            crop,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=fill_value,
        )

    expected_size = 2 * half_size + 1
    if crop.shape[0] != expected_size or crop.shape[1] != expected_size:
        raise RuntimeError(
            f"Diagnostic crop has unexpected shape {crop.shape}; "
            f"expected {expected_size}x{expected_size}."
        )
    return crop, (target_x0, target_y0)


def _label_panel(panel: np.ndarray, label: str) -> np.ndarray:
    """Add a readable title strip above a diagnostic image panel."""
    header = np.full((30, panel.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(
        header, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX,
        0.48, (25, 25, 25), 1, cv2.LINE_AA,
    )
    return np.vstack((header, panel))


def write_missing_hole_diagnostic_image(
    path: Path,
    image: np.ndarray,
    debug_images: dict[str, dict[str, np.ndarray]],
    regions: dict[str, tuple[int, int, int, int]],
    missing_cells: list[dict[str, Any]],
) -> bool:
    """Save a zoomed source/black-hat/mask comparison for the first missing cell."""
    if not missing_cells:
        return False

    target = missing_cells[0]
    bank = target["bank"]
    if bank not in debug_images or bank not in regions:
        return False

    half_size = 24
    cx = float(target["predicted_x"])
    cy = float(target["predicted_y"])
    source_crop, source_origin = _crop_around(
        image, cx, cy, half_size, fill_value=255
    )
    roi_x0, roi_y0, _, _ = regions[bank]
    local_x = cx - roi_x0
    local_y = cy - roi_y0

    blackhat_crop, blackhat_origin = _crop_around(
        debug_images[bank]["blackhat"], local_x, local_y, half_size
    )
    mask_crop, mask_origin = _crop_around(
        debug_images[bank]["mask"], local_x, local_y, half_size
    )

    target_source = (round(cx - source_origin[0]), round(cy - source_origin[1]))
    target_blackhat = (round(local_x - blackhat_origin[0]), round(local_y - blackhat_origin[1]))
    target_mask = (round(local_x - mask_origin[0]), round(local_y - mask_origin[1]))

    source_panel = source_crop.copy()
    cv2.drawMarker(
        source_panel, target_source, (0, 0, 255),
        markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2,
    )

    blackhat_panel = cv2.cvtColor(blackhat_crop, cv2.COLOR_GRAY2BGR)
    mask_panel = cv2.cvtColor(mask_crop, cv2.COLOR_GRAY2BGR)
    cv2.drawMarker(
        blackhat_panel, target_blackhat, (0, 0, 255),
        markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2,
    )
    cv2.drawMarker(
        mask_panel, target_mask, (0, 0, 255),
        markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2,
    )

    # Keep all panels the same size even when the target is near an image edge.
    panels = []
    for panel, label in (
        (source_panel, "SOURCE CROP"),
        (blackhat_panel, "BLACK-HAT"),
        (mask_panel, "BINARY MASK"),
    ):
        enlarged = cv2.resize(
            panel, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST
        )
        panels.append(_label_panel(enlarged, label))

    combined = np.hstack(panels)
    caption = (
        f"Missing terminal: {bank.upper()} {target['row']}{target['column']}  "
        f"expected center=({cx:.1f}, {cy:.1f})"
    )
    footer = np.full((36, combined.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(
        footer, caption, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
        0.52, (25, 25, 25), 1, cv2.LINE_AA,
    )
    output = np.vstack((combined, footer))

    path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(path), output))


def write_calibration_json(
    path: Path,
    result: BoardGridFit,
    image_shape: tuple[int, ...],
    image_path: Path,
    parameters: dict[str, Any],
    regions: dict[str, tuple[int, int, int, int]],
) -> None:
    """Persist fitted affine coefficients, detector settings, and search regions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": "opencv_candidate_lattice_fit",
        "source_image": str(image_path),
        "coordinate_frame": (
            "source image rotated 180 degrees before processing"
            if parameters.get("input_rotation_degrees") == 180
            else "source image"
        ),
        "image_width": int(image_shape[1]),
        "image_height": int(image_shape[0]),
        "columns": STANDARD_830.columns,
        "rows_per_bank": 5,
        "candidate_count": result.candidate_count,
        "matched_count": result.matched_count,
        "missing_count": result.missing_count,
        "unmatched_candidate_count": len(result.unmatched_candidate_indices),
        "detector_parameters": parameters,
        "search_regions": {key: list(value) for key, value in regions.items()},
        "banks": {},
        "interpretation": (
            "Residuals measure agreement between candidates and the fitted grid. "
            "They are not independent ground-truth detection metrics."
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
            "row_cluster_diagnostics": bank_fit.row_cluster_diagnostics.to_dict(),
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
    parser.add_argument("--diagnostics-json", type=Path, default=DEFAULT_DIAGNOSTICS_JSON)
    parser.add_argument("--diagnostics-image", type=Path, default=DEFAULT_DIAGNOSTICS_IMAGE)
    parser.add_argument(
        "--upper-roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
        help="Override source-image upper-bank search rectangle in pixels.",
    )
    parser.add_argument(
        "--lower-roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
        help="Override source-image lower-bank search rectangle in pixels.",
    )
    parser.add_argument(
        "--rotate-180",
        action="store_true",
        help="Rotate the input 180 degrees and swap/transform the bank ROIs.",
    )
    parser.add_argument("--blackhat-kernel", type=int, default=13)
    parser.add_argument("--min-contrast", type=float, default=3.0)
    parser.add_argument("--min-circularity", type=float, default=0.30)
    parser.add_argument(
        "--max-elongation",
        type=float,
        default=3.0,
        help="Maximum long-side/short-side contour ratio for a terminal candidate.",
    )
    parser.add_argument("--min-diameter", type=float, default=3.0)
    parser.add_argument("--max-diameter", type=float, default=14.0)
    parser.add_argument("--fit-iterations", type=int, default=6)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.image.is_file():
        print(f"Image not found: {args.image}", file=sys.stderr)
        return 1

    source_image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if source_image is None:
        print(f"OpenCV could not decode image: {args.image}", file=sys.stderr)
        return 1

    source_regions = terminal_regions(
        source_image.shape,
        tuple(args.upper_roi) if args.upper_roi else None,
        tuple(args.lower_roi) if args.lower_roi else None,
    )
    image, regions = normalize_board_orientation(
        source_image,
        source_regions,
        rotate_180=args.rotate_180,
    )
    parameters: dict[str, Any] = {
        "blackhat_kernel": args.blackhat_kernel,
        "min_contrast": args.min_contrast,
        "min_circularity": args.min_circularity,
        "max_elongation": args.max_elongation,
        "min_diameter_px": args.min_diameter,
        "max_diameter_px": args.max_diameter,
        "fit_iterations": args.fit_iterations,
        "input_rotation_degrees": 180 if args.rotate_180 else 0,
    }
    detector_diagnostics: dict[str, Any] = {}
    debug_images: dict[str, dict[str, np.ndarray]] = {}
    candidates = detect_hole_candidates(
        image,
        regions,
        blackhat_kernel=args.blackhat_kernel,
        min_contrast=args.min_contrast,
        min_circularity=args.min_circularity,
        max_elongation=args.max_elongation,
        min_diameter=args.min_diameter,
        max_diameter=args.max_diameter,
        diagnostics=detector_diagnostics,
        debug_images=debug_images,
    )

    try:
        result = fit_board_grid(
            candidates,
            profile=STANDARD_830,
            max_iterations=args.fit_iterations,
        )
    except RowClusterQualityError as error:
        fit_quality = {
            "status": "rejected",
            "bank": error.bank_name,
            "reasons": list(error.reasons),
            "row_clusters": error.diagnostics.to_dict(),
            "message": str(error),
        }
        write_detector_diagnostics_json(
            args.diagnostics_json,
            detector_diagnostics,
            [],
            regions,
            parameters,
            len(candidates),
            fit_quality=fit_quality,
        )
        print(f"Grid fitting rejected: {error}", file=sys.stderr)
        print(f"OpenCV candidates: {len(candidates)}", file=sys.stderr)
        print(f"Fit diagnostics JSON: {args.diagnostics_json}", file=sys.stderr)
        print(
            "No new overlay, CSV, or calibration was written because the row "
            "geometry failed its quality checks.",
            file=sys.stderr,
        )
        return 2
    except ValueError as error:
        print(f"Grid fitting failed: {error}", file=sys.stderr)
        print(f"OpenCV candidates: {len(candidates)}", file=sys.stderr)
        return 2

    missing_details = _missing_cell_details(result, detector_diagnostics)
    args.overlay.parent.mkdir(parents=True, exist_ok=True)
    overlay = draw_grid_fit_overlay(image, candidates, result)
    if not cv2.imwrite(str(args.overlay), overlay):
        print(f"Could not write overlay: {args.overlay}", file=sys.stderr)
        return 1

    write_grid_csv(args.csv, candidates, result)
    write_calibration_json(
        args.calibration_json, result, image.shape, args.image, parameters, regions
    )
    write_detector_diagnostics_json(
        args.diagnostics_json,
        detector_diagnostics,
        missing_details,
        regions,
        parameters,
        len(candidates),
        fit_quality={
            "status": "passed",
            "banks": {
                bank_fit.name: bank_fit.row_cluster_diagnostics.to_dict()
                for bank_fit in result.banks
            },
        },
    )
    diagnostics_image_written = write_missing_hole_diagnostic_image(
        args.diagnostics_image,
        image,
        debug_images,
        regions,
        missing_details,
    )

    print(f"Input rotation              : {parameters['input_rotation_degrees']} degrees")
    coordinate_frame_label = (
        "normalized processing image" if args.rotate_180 else "source image"
    )
    print(f"Coordinate frame            : {coordinate_frame_label}")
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
        row_diag = bank_fit.row_cluster_diagnostics
        centres = ", ".join(f"{value:.1f}" for value in row_diag.projected_centres_px)
        counts = ", ".join(str(value) for value in row_diag.candidate_counts)
        spacings = ", ".join(f"{value:.1f}" for value in row_diag.spacing_px)
        print(
            f"  Row clusters: centres=[{centres}] px; "
            f"candidate counts=[{counts}]; spacing=[{spacings}] px"
        )
    print(f"Grid overlay                : {args.overlay}")
    print(f"Grid assignment CSV         : {args.csv}")
    print(f"Fitted calibration JSON     : {args.calibration_json}")
    print(f"Detector diagnostics JSON  : {args.diagnostics_json}")
    if diagnostics_image_written:
        print(f"Missing-hole diagnostic     : {args.diagnostics_image}")
    else:
        print("Missing-hole diagnostic     : not generated (no missing cells)")
    print(
        "Note: residuals measure fit consistency, not independent detection accuracy. "
        "Inspect the overlay and detector diagnostics before using the calibration."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
