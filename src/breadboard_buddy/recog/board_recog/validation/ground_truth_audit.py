"""Ground-truth annotation schema, optimal one-to-one audit matching, and overlays."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .hole_detector import HoleCandidate

VALID_VERIFICATION_STATUSES = ("unverified", "verified")
DEFAULT_ROWS_BY_BANK: dict[str, tuple[str, ...]] = {
    "upper": ("A", "B", "C", "D", "E"),
    "lower": ("F", "G", "H", "I", "J"),
}
EXPECTED_COLUMNS = 63
EXPECTED_HOLE_COUNT = sum(
    len(rows) * EXPECTED_COLUMNS for rows in DEFAULT_ROWS_BY_BANK.values()
)


class GroundTruthValidationError(ValueError):
    """Raised when an annotation dataset is malformed or incomplete."""


def expected_hole_keys() -> set[tuple[str, str, int]]:
    """Return the 630 (bank, row, column) keys of the standard 830-point board."""
    return {
        (bank, row, column)
        for bank, rows in DEFAULT_ROWS_BY_BANK.items()
        for row in rows
        for column in range(1, EXPECTED_COLUMNS + 1)
    }


@dataclass(frozen=True)
class GroundTruthHole:
    """One physical breadboard hole location with explicit verification status."""

    bank: str
    row: str
    column: int
    x: float | None
    y: float | None
    verification_status: str = "unverified"
    notes: str = ""

    def __post_init__(self) -> None:
        if self.bank not in DEFAULT_ROWS_BY_BANK:
            raise ValueError(f"Unsupported bank: {self.bank!r}")
        if self.row not in DEFAULT_ROWS_BY_BANK[self.bank]:
            raise ValueError(
                f"Row {self.row!r} does not belong to bank {self.bank!r}; "
                f"expected one of {DEFAULT_ROWS_BY_BANK[self.bank]}."
            )
        if self.column < 1 or self.column > EXPECTED_COLUMNS:
            raise ValueError(
                f"Column must be in 1..{EXPECTED_COLUMNS}, got {self.column}."
            )
        if self.verification_status not in VALID_VERIFICATION_STATUSES:
            raise ValueError(
                f"verification_status must be one of {VALID_VERIFICATION_STATUSES}, "
                f"got {self.verification_status!r}."
            )
        if self.verification_status == "verified":
            if self.x is None or self.y is None:
                raise ValueError(f"Verified hole {self.hole_id} must have finite x and y.")
            if not (math.isfinite(self.x) and math.isfinite(self.y)):
                raise ValueError(f"Verified hole {self.hole_id} coordinates must be finite.")

    @property
    def hole_id(self) -> str:
        return f"{self.bank}:{self.row}{self.column}"


@dataclass(frozen=True)
class GroundTruthDataset:
    """Collection of ground-truth hole annotations for a specific image frame."""

    source_image: str
    coordinate_frame: str
    holes: tuple[GroundTruthHole, ...]

    @property
    def verified_holes(self) -> tuple[GroundTruthHole, ...]:
        return tuple(hole for hole in self.holes if hole.verification_status == "verified")

    @property
    def unverified_holes(self) -> tuple[GroundTruthHole, ...]:
        return tuple(hole for hole in self.holes if hole.verification_status != "verified")


def create_empty_ground_truth_template(
    source_image: str,
    coordinate_frame: str = "source image rotated 180 degrees before processing",
    columns: int = 63,
) -> GroundTruthDataset:
    """Create a 630-hole unverified template without fabricating coordinates."""
    holes: list[GroundTruthHole] = []
    for bank, row_labels in DEFAULT_ROWS_BY_BANK.items():
        for row in row_labels:
            for column in range(1, columns + 1):
                holes.append(
                    GroundTruthHole(
                        bank=bank,
                        row=row,
                        column=column,
                        x=None,
                        y=None,
                        verification_status="unverified",
                    )
                )
    return GroundTruthDataset(
        source_image=source_image,
        coordinate_frame=coordinate_frame,
        holes=tuple(holes),
    )


def save_ground_truth(dataset: GroundTruthDataset, path: Path) -> None:
    """Persist ground-truth annotations to JSON."""
    payload = {
        "schema_version": 1,
        "source_image": dataset.source_image,
        "coordinate_frame": dataset.coordinate_frame,
        "total_holes": len(dataset.holes),
        "verified_count": len(dataset.verified_holes),
        "unverified_count": len(dataset.unverified_holes),
        "holes": [asdict(hole) for hole in dataset.holes],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def load_ground_truth(path: Path) -> GroundTruthDataset:
    """Load ground-truth annotations from JSON."""
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as error:
        raise GroundTruthValidationError(
            f"Ground-truth file {path} is not valid JSON: {error}"
        ) from error
    if not isinstance(payload, dict):
        raise GroundTruthValidationError(
            f"Ground-truth file {path} must contain a JSON object."
        )

    holes = []
    for index, item in enumerate(payload.get("holes", [])):
        if not isinstance(item, dict):
            raise GroundTruthValidationError(
                f"Hole entry {index} in {path} must be an object."
            )
        missing_fields = [
            field for field in ("bank", "row", "column") if field not in item
        ]
        if missing_fields:
            raise GroundTruthValidationError(
                f"Hole entry {index} in {path} is missing required field(s): "
                f"{', '.join(missing_fields)}."
            )
        try:
            holes.append(
                GroundTruthHole(
                    bank=str(item["bank"]),
                    row=str(item["row"]),
                    column=int(item["column"]),
                    x=None if item.get("x") is None else float(item["x"]),
                    y=None if item.get("y") is None else float(item["y"]),
                    verification_status=str(item.get("verification_status", "unverified")),
                    notes=str(item.get("notes", "")),
                )
            )
        except (TypeError, ValueError) as error:
            raise GroundTruthValidationError(
                f"Hole entry {index} in {path} is invalid: {error}"
            ) from error

    return GroundTruthDataset(
        source_image=str(payload.get("source_image", "")),
        coordinate_frame=str(payload.get("coordinate_frame", "")),
        holes=tuple(holes),
    )


def validate_ground_truth_dataset(dataset: GroundTruthDataset) -> None:
    """Reject malformed or incomplete 630-hole annotation datasets.

    Never repairs data: duplicates, unknown/missing logical holes, invalid
    row-bank combinations and non-finite verified coordinates all raise
    GroundTruthValidationError with the offending hole IDs.
    """
    expected = expected_hole_keys()
    seen: dict[tuple[str, str, int], int] = {}
    duplicates: list[str] = []
    for hole in dataset.holes:
        key = (hole.bank, hole.row, hole.column)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] == 2:
            duplicates.append(hole.hole_id)

    missing = [
        f"{bank}:{row}{column}"
        for (bank, row, column) in sorted(expected - set(seen))
    ]
    problems: list[str] = []
    if duplicates:
        problems.append(f"duplicate hole IDs: {', '.join(sorted(duplicates))}")
    if missing:
        problems.append(
            f"missing {len(missing)} expected hole IDs "
            f"(first: {', '.join(missing[:5])})"
        )
    if problems:
        raise GroundTruthValidationError(
            f"Ground-truth dataset is invalid: {'; '.join(problems)}. "
            f"Expected exactly {EXPECTED_HOLE_COUNT} unique terminal holes for the "
            "standard 830-point board."
        )
    if len(dataset.holes) != EXPECTED_HOLE_COUNT:
        raise GroundTruthValidationError(
            f"Ground-truth dataset has {len(dataset.holes)} holes; "
            f"expected exactly {EXPECTED_HOLE_COUNT}."
        )


def ground_truth_completeness(dataset: GroundTruthDataset) -> dict[str, Any]:
    """Summarise verification progress without inventing missing coordinates."""
    verified = len(dataset.verified_holes)
    total = len(dataset.holes)
    return {
        "expected_count": EXPECTED_HOLE_COUNT,
        "total_count": total,
        "verified_count": verified,
        "unverified_count": total - verified,
        "is_complete": total == EXPECTED_HOLE_COUNT and verified == EXPECTED_HOLE_COUNT,
    }


@dataclass(frozen=True)
class AuditMatch:
    ground_truth: GroundTruthHole
    candidate_index: int
    candidate: HoleCandidate
    error_px: float
    is_borderline: bool
    is_ambiguous: bool
    competing_candidate_count: int
    competing_ground_truth_count: int
    second_best_distance_px: float | None = None


@dataclass(frozen=True)
class AuditReport:
    ground_truth_count: int
    verified_count: int
    unverified_count: int
    candidate_count: int
    max_distance_px: float
    borderline_distance_px: float
    matches: tuple[AuditMatch, ...]
    unmatched_ground_truth: tuple[GroundTruthHole, ...]
    unmatched_candidates: tuple[tuple[int, HoleCandidate], ...]
    borderline_matches: tuple[AuditMatch, ...]
    ambiguous_matches: tuple[AuditMatch, ...]
    metrics: dict[str, Any]


def optimal_one_to_one_assignment(cost_matrix: np.ndarray) -> list[tuple[int, int]]:
    """Solve minimum-cost bipartite assignment using the Hungarian algorithm.

    Returns (row_index, col_index) pairs for every row when rows <= cols,
    or for a subset of rows when rows > cols.
    """
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return []

    transposed = False
    matrix = np.asarray(cost_matrix, dtype=np.float64)
    if n_rows > n_cols:
        matrix = matrix.T
        n_rows, n_cols = matrix.shape
        transposed = True

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        row_costs = matrix[i - 1]
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            cur_row = matrix[i0 - 1] if i0 != i else row_costs
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = cur_row[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r = int(p[j] - 1)
            c = int(j - 1)
            pairs.append((c, r) if transposed else (r, c))
    pairs.sort(key=lambda item: item[0])
    return pairs


def _localization_summary(errors: Sequence[float]) -> dict[str, float | None]:
    if not errors:
        return {
            "mean_error_px": None,
            "median_error_px": None,
            "p95_error_px": None,
            "max_error_px": None,
        }
    arr = np.asarray(errors, dtype=np.float64)
    return {
        "mean_error_px": float(np.mean(arr)),
        "median_error_px": float(np.median(arr)),
        "p95_error_px": float(np.percentile(arr, 95)),
        "max_error_px": float(np.max(arr)),
    }


def _detection_summary(
    gt_count: int,
    cand_count: int | None,
    tp: int,
    fp: int | None,
    fn: int,
) -> dict[str, Any]:
    precision = (tp / (tp + fp)) if (fp is not None and (tp + fp) > 0) else None
    recall = (tp / gt_count) if gt_count > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    elif precision is not None and recall is not None:
        f1 = 0.0
    else:
        f1 = None
    return {
        "ground_truth_count": gt_count,
        "candidate_count": cand_count,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
    }


def audit_candidates_against_ground_truth(
    ground_truth: Sequence[GroundTruthHole],
    candidates: Sequence[HoleCandidate],
    *,
    max_distance_px: float = 8.0,
    borderline_distance_px: float | None = None,
    ambiguity_margin_px: float = 2.0,
    require_verified: bool = True,
    require_complete: bool = False,
) -> AuditReport:
    """Perform optimal one-to-one matching of candidates against ground-truth holes."""
    if max_distance_px <= 0:
        raise ValueError("max_distance_px must be positive.")

    borderline_threshold = (
        0.75 * max_distance_px if borderline_distance_px is None else borderline_distance_px
    )
    if borderline_threshold < 0 or borderline_threshold > max_distance_px:
        raise ValueError("borderline_distance_px must be within [0, max_distance_px].")

    verified_holes = [
        hole for hole in ground_truth if hole.verification_status == "verified"
    ]
    unverified_count = len(ground_truth) - len(verified_holes)
    if require_verified and len(ground_truth) > 0 and len(verified_holes) == 0:
        raise ValueError(
            "No verified ground-truth holes are available; manual verification is required "
            "before computing precision, recall, or F1."
        )
    if require_complete:
        dataset = GroundTruthDataset(
            source_image="", coordinate_frame="", holes=tuple(ground_truth)
        )
        validate_ground_truth_dataset(dataset)
        completeness = ground_truth_completeness(dataset)
        if not completeness["is_complete"]:
            raise ValueError(
                "Ground-truth verification is incomplete "
                f"({completeness['verified_count']}/{EXPECTED_HOLE_COUNT} verified); "
                "global precision, recall, F1, and localization metrics require all "
                f"{EXPECTED_HOLE_COUNT} holes to be verified."
            )

    active_gt = verified_holes if require_verified else [
        hole for hole in ground_truth if hole.x is not None and hole.y is not None
    ]

    gt_by_bank: dict[str, list[GroundTruthHole]] = {}
    for hole in active_gt:
        gt_by_bank.setdefault(hole.bank, []).append(hole)

    cands_by_bank: dict[str, list[tuple[int, HoleCandidate]]] = {}
    for cand_idx, cand in enumerate(candidates):
        cands_by_bank.setdefault(cand.bank, []).append((cand_idx, cand))

    all_banks = sorted(set(gt_by_bank.keys()) | set(cands_by_bank.keys()))
    matches: list[AuditMatch] = []
    unmatched_gt: list[GroundTruthHole] = []
    unmatched_candidates: list[tuple[int, HoleCandidate]] = []

    # Unmatched slots cost more than any total match distance, so the solver
    # maximizes matched cardinality first and minimizes total distance second.

    for bank in all_banks:
        bank_gt = gt_by_bank.get(bank, [])
        bank_cands = cands_by_bank.get(bank, [])
        n_gt = len(bank_gt)
        n_cand = len(bank_cands)

        if n_gt == 0:
            unmatched_candidates.extend(bank_cands)
            continue
        if n_cand == 0:
            unmatched_gt.extend(bank_gt)
            continue

        unmatched_penalty = (n_gt + n_cand + 1) * (max_distance_px + 1.0)
        invalid_cost = unmatched_penalty * (n_gt + 1)

        dists = np.empty((n_gt, n_cand), dtype=np.float64)
        for i, hole in enumerate(bank_gt):
            assert hole.x is not None and hole.y is not None
            for j, (_, cand) in enumerate(bank_cands):
                dists[i, j] = float(math.hypot(hole.x - cand.x, hole.y - cand.y))

        # Columns 0..n_cand-1 are real candidates; columns n_cand..n_cand+n_gt-1 are unmatched slots.
        cost_matrix = np.full((n_gt, n_cand + n_gt), invalid_cost, dtype=np.float64)
        for i in range(n_gt):
            cost_matrix[i, n_cand + i] = unmatched_penalty
            for j in range(n_cand):
                if dists[i, j] <= max_distance_px:
                    cost_matrix[i, j] = dists[i, j]

        assignments = optimal_one_to_one_assignment(cost_matrix)
        matched_gt_indices: set[int] = set()
        matched_cand_local_indices: set[int] = set()

        for i, j in assignments:
            if j < n_cand and cost_matrix[i, j] < unmatched_penalty:
                matched_gt_indices.add(i)
                matched_cand_local_indices.add(j)
                orig_cand_idx, cand = bank_cands[j]
                err = float(dists[i, j])
                competing_cands = [float(dists[i, k]) for k in range(n_cand) if dists[i, k] <= max_distance_px]
                competing_gts = [float(dists[k, j]) for k in range(n_gt) if dists[k, j] <= max_distance_px]
                other_cand_dists = sorted(
                    float(dists[i, k]) for k in range(n_cand) if k != j and dists[i, k] <= max_distance_px
                )
                second_best = other_cand_dists[0] if other_cand_dists else None
                is_borderline = err >= borderline_threshold
                is_ambiguous = (
                    len(competing_cands) > 1
                    or len(competing_gts) > 1
                    or (second_best is not None and (second_best - err) <= ambiguity_margin_px)
                )
                matches.append(
                    AuditMatch(
                        ground_truth=bank_gt[i],
                        candidate_index=orig_cand_idx,
                        candidate=cand,
                        error_px=err,
                        is_borderline=is_borderline,
                        is_ambiguous=is_ambiguous,
                        competing_candidate_count=len(competing_cands),
                        competing_ground_truth_count=len(competing_gts),
                        second_best_distance_px=second_best,
                    )
                )

        for i, hole in enumerate(bank_gt):
            if i not in matched_gt_indices:
                unmatched_gt.append(hole)
        for j, item in enumerate(bank_cands):
            if j not in matched_cand_local_indices:
                unmatched_candidates.append(item)

    matches.sort(key=lambda m: (m.ground_truth.bank, m.ground_truth.row, m.ground_truth.column))
    unmatched_gt.sort(key=lambda h: (h.bank, h.row, h.column))
    unmatched_candidates.sort(key=lambda item: item[0])

    borderline_matches = tuple(m for m in matches if m.is_borderline)
    ambiguous_matches = tuple(m for m in matches if m.is_ambiguous)

    overall_errors = [m.error_px for m in matches]
    per_bank_metrics: dict[str, Any] = {}
    for bank in sorted(DEFAULT_ROWS_BY_BANK.keys() | set(all_banks)):
        b_gt = len(gt_by_bank.get(bank, []))
        b_cand = len(cands_by_bank.get(bank, []))
        b_matches = [m for m in matches if m.ground_truth.bank == bank]
        b_tp = len(b_matches)
        b_fn = sum(1 for h in unmatched_gt if h.bank == bank)
        b_fp = sum(1 for _, c in unmatched_candidates if c.bank == bank)
        per_bank_metrics[bank] = {
            "detection": _detection_summary(b_gt, b_cand, b_tp, b_fp, b_fn),
            "localization": _localization_summary([m.error_px for m in b_matches]),
        }

    per_row_metrics: dict[str, Any] = {}
    row_keys = sorted({h.row for h in active_gt})
    for row in row_keys:
        r_gt = sum(1 for h in active_gt if h.row == row)
        r_matches = [m for m in matches if m.ground_truth.row == row]
        r_tp = len(r_matches)
        r_fn = sum(1 for h in unmatched_gt if h.row == row)
        per_row_metrics[row] = {
            "detection": _detection_summary(r_gt, None, r_tp, None, r_fn),
            "localization": _localization_summary([m.error_px for m in r_matches]),
        }

    metrics = {
        "overall": {
            "detection": _detection_summary(
                len(active_gt), len(candidates), len(matches), len(unmatched_candidates), len(unmatched_gt)
            ),
            "localization": _localization_summary(overall_errors),
            "borderline_match_count": len(borderline_matches),
            "ambiguous_match_count": len(ambiguous_matches),
        },
        "per_bank": per_bank_metrics,
        "per_row": per_row_metrics,
    }

    return AuditReport(
        ground_truth_count=len(active_gt),
        verified_count=len(verified_holes),
        unverified_count=unverified_count,
        candidate_count=len(candidates),
        max_distance_px=max_distance_px,
        borderline_distance_px=borderline_threshold,
        matches=tuple(matches),
        unmatched_ground_truth=tuple(unmatched_gt),
        unmatched_candidates=tuple(unmatched_candidates),
        borderline_matches=borderline_matches,
        ambiguous_matches=ambiguous_matches,
        metrics=metrics,
    )


def draw_audit_overlay(image: np.ndarray, report: AuditReport) -> np.ndarray:
    """Render matched (green), false-positive (red), and missed GT (yellow) markers."""
    overlay = image.copy()

    for match in report.matches:
        gt = match.ground_truth
        assert gt.x is not None and gt.y is not None
        gt_pt = (round(gt.x), round(gt.y))
        det_pt = (round(match.candidate.x), round(match.candidate.y))
        cv2.line(overlay, gt_pt, det_pt, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.circle(overlay, gt_pt, 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(overlay, det_pt, 4, (0, 220, 0), 1, cv2.LINE_AA)
        if match.is_borderline or match.is_ambiguous:
            cv2.putText(
                overlay,
                f"{gt.row}{gt.column}",
                (det_pt[0] + 5, det_pt[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                (0, 200, 255),
                1,
                cv2.LINE_AA,
            )

    for cand_idx, cand in report.unmatched_candidates:
        pt = (round(cand.x), round(cand.y))
        cv2.circle(overlay, pt, 5, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(
            overlay,
            f"FP{cand_idx}",
            (pt[0] + 5, pt[1] + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )

    for gt in report.unmatched_ground_truth:
        assert gt.x is not None and gt.y is not None
        pt = (round(gt.x), round(gt.y))
        cv2.circle(overlay, pt, 5, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(
            overlay,
            f"{gt.row}{gt.column}",
            (pt[0] + 5, pt[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return overlay


def draw_annotation_guide_overlay(
    image: np.ndarray,
    holes: Sequence[GroundTruthHole],
    candidates: Sequence[HoleCandidate] | None = None,
    regions: Mapping[str, tuple[int, int, int, int]] | None = None,
    hints: Mapping[str, tuple[float, float]] | None = None,
) -> np.ndarray:
    """Render an annotation/verification guide with ROIs, candidate crosshairs, and GT status.

    ``hints`` are fitted-position navigation markers, not ground truth. They are
    drawn faintly so a human annotator can locate each logical hole without
    treating the detector's fit as verified.
    """
    overlay = image.copy()
    if regions:
        for bank, (x0, y0, x1, y1) in regions.items():
            cv2.rectangle(overlay, (x0, y0), (x1, y1), (200, 180, 0), 1)
            cv2.putText(
                overlay,
                f"{bank} ROI",
                (x0 + 6, max(18, y0 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 180, 0),
                1,
                cv2.LINE_AA,
            )

    if hints:
        for hole_id, (hx, hy) in hints.items():
            pt = (round(hx), round(hy))
            cv2.drawMarker(overlay, pt, (180, 140, 60), cv2.MARKER_TILTED_CROSS, 5, 1, cv2.LINE_AA)

    if candidates:
        for idx, cand in enumerate(candidates):
            pt = (round(cand.x), round(cand.y))
            cv2.drawMarker(overlay, pt, (255, 220, 0), cv2.MARKER_CROSS, 6, 1, cv2.LINE_AA)
            if idx % 10 == 0:
                cv2.putText(
                    overlay,
                    str(idx),
                    (pt[0] + 4, pt[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.3,
                    (255, 220, 0),
                    1,
                    cv2.LINE_AA,
                )

    for hole in holes:
        if hole.x is None or hole.y is None:
            continue
        pt = (round(hole.x), round(hole.y))
        color = (0, 220, 0) if hole.verification_status == "verified" else (0, 165, 255)
        cv2.circle(overlay, pt, 3, color, 1, cv2.LINE_AA)
        if hole.column in (1, 10, 20, 30, 40, 50, 60, 63) and hole.row in ("A", "E", "F", "J"):
            cv2.putText(
                overlay,
                f"{hole.row}{hole.column}",
                (pt[0] + 4, pt[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                color,
                1,
                cv2.LINE_AA,
            )
    return overlay
