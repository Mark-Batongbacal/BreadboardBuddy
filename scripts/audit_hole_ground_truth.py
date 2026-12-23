#!/usr/bin/env python3
"""Candidate-to-ground-truth audit and manual annotation workflow for topdown_830.jpg."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

import cv2

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = REPOSITORY_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from breadboard_buddy.recog.board_recog import STANDARD_830
from breadboard_buddy.recog.board_recog.validation.ground_truth_audit import (
    GroundTruthHole,
    audit_candidates_against_ground_truth,
    create_empty_ground_truth_template,
    draw_annotation_guide_overlay,
    draw_audit_overlay,
    load_ground_truth,
    save_ground_truth,
)
from breadboard_buddy.recog.board_recog.validation.grid_fitter import (
    RowClusterQualityError,
    fit_board_grid,
)
from breadboard_buddy.recog.board_recog.validation.hole_detector import detect_hole_candidates
from breadboard_buddy.recog.board_recog.validation.image_orientation import (
    normalize_board_orientation,
)

DEFAULT_IMAGE = REPOSITORY_ROOT / "data/raw/board_recog/topdown_830.jpg"
DEFAULT_GROUND_TRUTH = REPOSITORY_ROOT / "data/annotations/board_recog/topdown_830_ground_truth.json"
DEFAULT_AUDIT_JSON = REPOSITORY_ROOT / "data/processed/board_recog/candidate_ground_truth_audit.json"
DEFAULT_AUDIT_OVERLAY = REPOSITORY_ROOT / "data/processed/board_recog/candidate_ground_truth_audit_overlay.png"
DEFAULT_GUIDE_OVERLAY = REPOSITORY_ROOT / "data/processed/board_recog/ground_truth_verification_overlay.png"

DEFAULT_UPPER_ROI = (41, 680, 2007, 785)
DEFAULT_LOWER_ROI = (41, 825, 2007, 930)


def _prepare_image_and_regions(
    image_path: Path,
    *,
    rotate_180: bool,
    upper_roi: tuple[int, int, int, int],
    lower_roi: tuple[int, int, int, int],
) -> tuple[Any, dict[str, tuple[int, int, int, int]]]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    regions = {"upper": upper_roi, "lower": lower_roi}
    return normalize_board_orientation(image, regions, rotate_180=rotate_180)


def _fitted_hole_hints(
    candidates: list[Any],
) -> dict[str, tuple[float, float]]:
    """Return fitted grid centres keyed by hole_id, used only as zoom/navigation hints."""
    try:
        result = fit_board_grid(candidates, profile=STANDARD_830)
    except (RowClusterQualityError, ValueError):
        return {}
    hints: dict[str, tuple[float, float]] = {}
    for bank_fit in result.banks:
        rows = STANDARD_830.bank(bank_fit.name).rows
        for row_index, row_label in enumerate(rows):
            for column in range(1, bank_fit.calibration.columns + 1):
                x, y = bank_fit.calibration.grid_to_image(column, row_index)
                hints[f"{bank_fit.name}:{row_label}{column}"] = (float(x), float(y))
    return hints


def _run_interactive_annotation(
    image: Any,
    ground_truth_path: Path,
    hints: dict[str, tuple[float, float]] | None = None,
) -> None:
    dataset = load_ground_truth(ground_truth_path)
    holes = list(dataset.holes)
    window = "Breadboard Ground-Truth Annotator (click center, n=skip, q=save&quit)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    height, width = image.shape[:2]
    half = 120
    zoom = 4

    for idx, hole in enumerate(holes):
        if hole.verification_status == "verified":
            continue
        clicked: list[tuple[float, float]] = []

        hint = (hints or {}).get(hole.hole_id)
        if hint is not None:
            cx, cy = hint
        else:
            cx, cy = width / 2.0, height / 2.0
        x0 = max(0, min(width - 1, int(round(cx)) - half))
        y0 = max(0, min(height - 1, int(round(cy)) - half))
        x1 = min(width, x0 + 2 * half)
        y1 = min(height, y0 + 2 * half)
        crop = image[y0:y1, x0:x1].copy()
        preview = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)

        def _on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
            if event == cv2.EVENT_LBUTTONDOWN:
                clicked.append((x0 + x / zoom, y0 + y / zoom))

        cv2.setMouseCallback(window, _on_mouse)
        cv2.putText(
            preview,
            f"Annotate {hole.hole_id} ({idx + 1}/{len(holes)}) - click hole center, n=skip, q=quit",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(window, preview)
        while True:
            key = cv2.waitKey(30) & 0xFF
            if clicked:
                gx, gy = clicked[-1]
                holes[idx] = GroundTruthHole(
                    bank=hole.bank,
                    row=hole.row,
                    column=hole.column,
                    x=float(gx),
                    y=float(gy),
                    verification_status="verified",
                    notes=hole.notes,
                )
                break
            if key == ord("n"):
                break
            if key == ord("q"):
                cv2.destroyAllWindows()
                save_ground_truth(
                    type(dataset)(dataset.source_image, dataset.coordinate_frame, tuple(holes)),
                    ground_truth_path,
                )
                return

    cv2.destroyAllWindows()
    save_ground_truth(
        type(dataset)(dataset.source_image, dataset.coordinate_frame, tuple(holes)),
        ground_truth_path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH)
    parser.add_argument("--audit-json", type=Path, default=DEFAULT_AUDIT_JSON)
    parser.add_argument("--audit-overlay", type=Path, default=DEFAULT_AUDIT_OVERLAY)
    parser.add_argument("--guide-overlay", type=Path, default=DEFAULT_GUIDE_OVERLAY)
    parser.add_argument("--no-rotate-180", action="store_true")
    parser.add_argument("--upper-roi", type=int, nargs=4, default=list(DEFAULT_UPPER_ROI))
    parser.add_argument("--lower-roi", type=int, nargs=4, default=list(DEFAULT_LOWER_ROI))
    parser.add_argument("--max-distance-px", type=float, default=8.0)
    parser.add_argument("--init-template", action="store_true", help="Create unverified 630-hole template.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing template with --init-template.")
    parser.add_argument("--annotate-gui", action="store_true", help="Launch interactive click-to-verify UI.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rotate_180 = not args.no_rotate_180
    image, regions = _prepare_image_and_regions(
        args.image,
        rotate_180=rotate_180,
        upper_roi=tuple(args.upper_roi),
        lower_roi=tuple(args.lower_roi),
    )
    candidates = detect_hole_candidates(image, regions)

    if args.init_template or not args.ground_truth.exists():
        if args.ground_truth.exists() and not args.force and args.init_template:
            print(f"Ground-truth file already exists: {args.ground_truth} (pass --force to overwrite)")
        else:
            frame_desc = (
                "source image rotated 180 degrees before processing"
                if rotate_180
                else "source image unrotated"
            )
            template = create_empty_ground_truth_template(str(args.image), frame_desc)
            save_ground_truth(template, args.ground_truth)
            print(f"Created unverified 630-hole template: {args.ground_truth}")

    if args.annotate_gui:
        _run_interactive_annotation(image, args.ground_truth, _fitted_hole_hints(candidates))

    dataset = load_ground_truth(args.ground_truth)
    hints = _fitted_hole_hints(candidates)
    guide = draw_annotation_guide_overlay(
        image, dataset.holes, candidates=candidates, regions=regions, hints=hints
    )
    args.guide_overlay.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.guide_overlay), guide)

    if not dataset.verified_holes:
        pending_payload = {
            "status": "pending_manual_verification",
            "source_image": str(args.image),
            "ground_truth_file": str(args.ground_truth),
            "guide_overlay": str(args.guide_overlay),
            "coordinate_frame": dataset.coordinate_frame,
            "ground_truth_total": len(dataset.holes),
            "verified_count": 0,
            "unverified_count": len(dataset.unverified_holes),
            "candidate_count": len(candidates),
            "max_distance_px": args.max_distance_px,
            "metrics": {
                "overall": {
                    "detection": {
                        "ground_truth_count": 0,
                        "candidate_count": len(candidates),
                        "true_positives": None,
                        "false_positives": None,
                        "false_negatives": None,
                        "precision": None,
                        "recall": None,
                        "f1_score": None,
                    },
                    "localization": {
                        "mean_error_px": None,
                        "median_error_px": None,
                        "p95_error_px": None,
                        "max_error_px": None,
                    },
                },
                "per_bank": {},
                "per_row": {},
            },
            "message": (
                "No independent manually verified ground truth exists yet. "
                "Quantitative precision, recall, F1, and localization metrics are withheld "
                "until holes are manually verified."
            ),
            "annotation_workflow": (
                "Run: python scripts/audit_hole_ground_truth.py --annotate-gui "
                "to verify holes in zoomed crops, then re-run without --annotate-gui."
            ),
        }
        args.audit_json.parent.mkdir(parents=True, exist_ok=True)
        with args.audit_json.open("w", encoding="utf-8") as handle:
            json.dump(pending_payload, handle, indent=2)
            handle.write("\n")
        print(
            f"Pending manual verification: 0/{len(dataset.holes)} holes verified. "
            f"Wrote guide overlay to {args.guide_overlay} and status to {args.audit_json}."
        )
        return 0

    report = audit_candidates_against_ground_truth(
        dataset.holes,
        candidates,
        max_distance_px=args.max_distance_px,
        require_verified=True,
    )
    audit_payload = {
        "status": "completed",
        "source_image": str(args.image),
        "ground_truth_file": str(args.ground_truth),
        "verified_count": report.verified_count,
        "unverified_count": report.unverified_count,
        "max_distance_px": report.max_distance_px,
        "borderline_distance_px": report.borderline_distance_px,
        "metrics": report.metrics,
        "borderline_matches": [
            {
                "hole_id": m.ground_truth.hole_id,
                "candidate_index": m.candidate_index,
                "error_px": m.error_px,
            }
            for m in report.borderline_matches
        ],
        "ambiguous_matches": [
            {
                "hole_id": m.ground_truth.hole_id,
                "candidate_index": m.candidate_index,
                "error_px": m.error_px,
                "competing_candidate_count": m.competing_candidate_count,
                "competing_ground_truth_count": m.competing_ground_truth_count,
                "second_best_distance_px": m.second_best_distance_px,
            }
            for m in report.ambiguous_matches
        ],
        "false_negatives": [asdict(h) for h in report.unmatched_ground_truth],
        "false_positives": [
            {"candidate_index": idx, "bank": c.bank, "x": c.x, "y": c.y}
            for idx, c in report.unmatched_candidates
        ],
    }
    args.audit_json.parent.mkdir(parents=True, exist_ok=True)
    with args.audit_json.open("w", encoding="utf-8") as handle:
        json.dump(audit_payload, handle, indent=2)
        handle.write("\n")

    overlay = draw_audit_overlay(image, report)
    cv2.imwrite(str(args.audit_overlay), overlay)
    det = report.metrics["overall"]["detection"]
    loc = report.metrics["overall"]["localization"]

    def _fmt(value: float | None, spec: str = ".4f") -> str:
        return "n/a" if value is None else format(value, spec)

    print(
        f"Audit complete ({report.verified_count} verified GT holes): "
        f"TP={det['true_positives']}, FP={det['false_positives']}, FN={det['false_negatives']}, "
        f"P={_fmt(det['precision'])}, R={_fmt(det['recall'])}, F1={_fmt(det['f1_score'])}, "
        f"mean_err={_fmt(loc['mean_error_px'], '.3f')}px"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
