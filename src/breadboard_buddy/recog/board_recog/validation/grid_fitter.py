"""Fit the terminal-hole lattice directly from OpenCV image candidates.

The fitter does not use the existing pixel calibration to locate holes. It
estimates the dominant column/row directions, fits the repeated grid spacing,
assigns candidates to the 63 x 5 lattice, and then refines an affine transform
from those image-derived assignments.

This is intended for a near top-down image with mild perspective. Strong
perspective and lens distortion require a later homography / camera-calibration
stage. A low fit residual is an internal grid-consistency measure, not an
independent measurement of detector precision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..board_calibration import BankCalibration, BoardCalibration, GridAnchor
from ..board_profile import BoardProfile, STANDARD_830
from .hole_detector import HoleCandidate


@dataclass(frozen=True)
class RowClusterDiagnostics:
    """Support and spacing evidence for the detected terminal-row bands."""

    projected_centres_px: tuple[float, ...]
    candidate_counts: tuple[int, ...]
    spacing_px: tuple[float, ...]
    spacing_ratios: tuple[float, ...]
    median_spacing_px: float
    min_candidate_count: int
    min_required_candidate_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "projected_centres_px": list(self.projected_centres_px),
            "candidate_counts": list(self.candidate_counts),
            "spacing_px": list(self.spacing_px),
            "spacing_ratios": list(self.spacing_ratios),
            "median_spacing_px": self.median_spacing_px,
            "min_candidate_count": self.min_candidate_count,
            "min_required_candidate_count": self.min_required_candidate_count,
        }


class RowClusterQualityError(ValueError):
    """Raised when image candidates cannot support a trustworthy row lattice."""

    def __init__(
        self,
        bank_name: str,
        diagnostics: RowClusterDiagnostics,
        reasons: Sequence[str],
    ) -> None:
        self.bank_name = bank_name
        self.diagnostics = diagnostics
        self.reasons = tuple(reasons)
        centres = ", ".join(f"{value:.2f}" for value in diagnostics.projected_centres_px)
        counts = ", ".join(str(value) for value in diagnostics.candidate_counts)
        spacings = ", ".join(f"{value:.2f}" for value in diagnostics.spacing_px)
        super().__init__(
            f"Row-cluster quality failed for {bank_name}: {'; '.join(self.reasons)}. "
            f"Projected centres=[{centres}] px; candidate counts=[{counts}]; "
            f"spacing=[{spacings}] px; minimum row support="
            f"{diagnostics.min_required_candidate_count} candidates."
        )


@dataclass(frozen=True)
class GridAssignment:
    """One detected candidate assigned to a logical terminal hole."""

    candidate_index: int
    bank: str
    row_index: int
    row_label: str
    column: int
    detected_x: float
    detected_y: float
    predicted_x: float
    predicted_y: float
    error_px: float


@dataclass(frozen=True)
class BankGridFit:
    """Automatically fitted geometry and candidate assignments for one bank."""

    name: str
    calibration: BankCalibration
    assignments: tuple[GridAssignment, ...]
    missing_cells: tuple[tuple[int, int], ...]
    unmatched_candidate_indices: tuple[int, ...]
    column_pitch_px: float
    row_pitch_px: float
    row_cluster_diagnostics: RowClusterDiagnostics

    @property
    def expected_count(self) -> int:
        return self.calibration.columns * self.calibration.rows

    @property
    def coverage(self) -> float:
        return len(self.assignments) / self.expected_count if self.expected_count else 0.0

    @property
    def median_residual_px(self) -> float | None:
        if not self.assignments:
            return None
        return float(np.median([item.error_px for item in self.assignments]))

    @property
    def p95_residual_px(self) -> float | None:
        if not self.assignments:
            return None
        return float(np.percentile([item.error_px for item in self.assignments], 95))


@dataclass(frozen=True)
class BoardGridFit:
    """Fitted calibration for both terminal banks."""

    calibration: BoardCalibration
    banks: tuple[BankGridFit, ...]
    candidate_count: int

    @property
    def assignments(self) -> tuple[GridAssignment, ...]:
        return tuple(item for bank in self.banks for item in bank.assignments)

    @property
    def matched_count(self) -> int:
        return sum(len(bank.assignments) for bank in self.banks)

    @property
    def missing_count(self) -> int:
        return sum(len(bank.missing_cells) for bank in self.banks)

    @property
    def unmatched_candidate_indices(self) -> tuple[int, ...]:
        return tuple(
            index
            for bank in self.banks
            for index in bank.unmatched_candidate_indices
        )


def _principal_axes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return centre and image-oriented column/row axes from PCA."""
    centre = np.median(points, axis=0)
    centered = points - centre
    covariance = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    column_axis = eigenvectors[:, int(np.argmax(eigenvalues))].astype(np.float64)

    # The reference board numbers columns from right to left. Make the
    # projected column coordinate increase toward image-right so column 1 is
    # the largest projected coordinate. This also stabilizes PCA's sign.
    if column_axis[0] < 0 or (abs(column_axis[0]) < 1e-8 and column_axis[1] < 0):
        column_axis = -column_axis
    column_axis /= np.linalg.norm(column_axis)

    row_axis = np.array([-column_axis[1], column_axis[0]], dtype=np.float64)
    if row_axis[1] < 0:
        row_axis = -row_axis
    row_axis /= np.linalg.norm(row_axis)
    return centre, column_axis, row_axis, eigenvalues


def _cluster_rows(values: np.ndarray, row_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Cluster projected coordinates into the known number of row bands."""
    if values.size < row_count * 3:
        raise ValueError(
            f"At least {row_count * 3} candidates are required to fit {row_count} rows."
        )

    quantiles = (np.arange(row_count, dtype=np.float64) + 0.5) / row_count
    centres = np.quantile(values, quantiles)
    used_gap_fallback = False

    for _ in range(50):
        labels = np.argmin(np.abs(values[:, None] - centres[None, :]), axis=1)
        updated = centres.copy()
        empty_rows = []
        for row_index in range(row_count):
            members = values[labels == row_index]
            if members.size == 0:
                empty_rows.append(row_index)
            else:
                updated[row_index] = np.median(members)

        if empty_rows:
            if used_gap_fallback:
                raise ValueError(
                    "Could not separate the terminal rows from candidates, "
                    "even after gap-based initialization."
                )

            # Quantiles are robust to scattered outliers when all rows are
            # represented. If a sparse row receives no centre, recover by
            # splitting at the largest projected-coordinate gaps.
            ordered = np.sort(values)
            gaps = np.diff(ordered)
            split_count = row_count - 1
            split_points = np.sort(
                np.argpartition(gaps, -split_count)[-split_count:] + 1
            )
            segments = np.split(ordered, split_points)
            if len(segments) != row_count or any(
                segment.size == 0 for segment in segments
            ):
                raise ValueError(
                    "Could not initialize the expected number of terminal rows."
                )
            centres = np.asarray(
                [np.median(segment) for segment in segments],
                dtype=np.float64,
            )
            used_gap_fallback = True
            continue
        updated.sort()
        if np.max(np.abs(updated - centres)) < 1e-5:
            centres = updated
            break
        centres = updated

    labels = np.argmin(np.abs(values[:, None] - centres[None, :]), axis=1)
    return labels, centres


def _validate_row_clusters(
    bank_name: str,
    centres: np.ndarray,
    labels: np.ndarray,
    columns: int,
) -> RowClusterDiagnostics:
    """Reject row clusters that are too sparse or too unevenly spaced.

    Each row needs enough independent candidates to estimate its column
    periodicity. Spacing ratios also catch a quantile/K-means split that has
    accidentally divided one physical row or merged two neighbouring rows.
    """
    candidate_counts_array = np.bincount(labels, minlength=len(centres))
    spacings_array = np.diff(centres)
    median_spacing = float(np.median(spacings_array)) if spacings_array.size else 0.0
    spacing_ratios_array = (
        spacings_array / median_spacing
        if median_spacing > 0
        else np.zeros_like(spacings_array)
    )
    required_support = max(8, columns // 3)
    diagnostics = RowClusterDiagnostics(
        projected_centres_px=tuple(float(value) for value in centres),
        candidate_counts=tuple(int(value) for value in candidate_counts_array),
        spacing_px=tuple(float(value) for value in spacings_array),
        spacing_ratios=tuple(float(value) for value in spacing_ratios_array),
        median_spacing_px=median_spacing,
        min_candidate_count=int(np.min(candidate_counts_array)),
        min_required_candidate_count=required_support,
    )

    reasons: list[str] = []
    weak_rows = [
        index
        for index, count in enumerate(diagnostics.candidate_counts)
        if count < required_support
    ]
    if weak_rows:
        detail = ", ".join(
            f"row {index + 1} ({diagnostics.candidate_counts[index]} candidates)"
            for index in weak_rows
        )
        reasons.append(
            f"insufficient support in {detail}"
        )

    if spacing_ratios_array.size and (
        float(np.min(spacing_ratios_array)) < 0.65
        or float(np.max(spacing_ratios_array)) > 1.35
    ):
        ratios = ", ".join(f"{value:.2f}" for value in spacing_ratios_array)
        reasons.append(
            f"row spacing is inconsistent (spacing/median ratios=[{ratios}], "
            "expected 0.65–1.35)"
        )

    if reasons:
        raise RowClusterQualityError(bank_name, diagnostics, reasons)
    return diagnostics


def _periodic_fit(
    values: np.ndarray,
    count: int,
    *,
    spacing_hint: float | None = None,
    phase_hint: float | None = None,
) -> tuple[float, float]:
    """Estimate a 1-D lattice pitch and phase with a robust periodic search."""
    if values.size < max(8, count // 3):
        raise ValueError("Not enough candidates in a row to estimate column spacing.")

    low, high = np.quantile(values, [0.005, 0.995])
    span = float(high - low)
    if spacing_hint is None:
        spacing_hint = span / max(count - 1, 1)
    if not np.isfinite(spacing_hint) or spacing_hint <= 0:
        raise ValueError("Could not estimate a positive terminal-column spacing.")

    # A small search around the count-constrained span estimate corrects for
    # missing edge holes and a handful of outlying candidates.
    pitches = np.linspace(spacing_hint * 0.88, spacing_hint * 1.12, 97)
    best: tuple[float, float, float, float] | None = None
    best_pitch = spacing_hint
    best_phase = float(np.mod(values[0], spacing_hint))

    for pitch in pitches:
        phases = np.mod(values, pitch)
        delta = np.abs(
            (phases[:, None] - phases[None, :] + pitch / 2.0) % pitch
            - pitch / 2.0
        )
        tolerance = max(1.5, pitch * 0.19)
        supports = np.sum(delta <= tolerance, axis=1)
        if phase_hint is not None:
            phase_distance = np.abs(
                (phases - phase_hint + pitch / 2.0) % pitch - pitch / 2.0
            )
            allowed = np.flatnonzero(phase_distance <= pitch * 0.24)
            if allowed.size:
                phase_index = int(allowed[np.argmax(supports[allowed])])
            else:
                phase_index = int(np.argmin(phase_distance))
        else:
            phase_index = int(np.argmax(supports))
        phase = float(phases[phase_index])
        residuals = np.abs((values - phase + pitch / 2.0) % pitch - pitch / 2.0)
        inliers = residuals <= tolerance
        inlier_median = float(np.median(residuals[inliers])) if np.any(inliers) else float("inf")
        score = (
            float(np.count_nonzero(inliers)),
            -inlier_median,
            -abs(float(pitch) - spacing_hint),
            -float(np.mean(np.minimum(residuals, pitch / 2.0))),
        )
        if best is None or score > best:
            best = score
            best_pitch = float(pitch)
            best_phase = phase

    return best_pitch, best_phase


def _choose_grid_origin(
    values: np.ndarray,
    pitch: float,
    phase: float,
    count: int,
) -> float:
    """Choose the 63-slot window that explains the most projected points."""
    first_k = int(np.floor((float(np.min(values)) - phase) / pitch)) - 1
    last_k = int(np.ceil((float(np.max(values)) - phase) / pitch)) + 1
    tolerance = max(1.8, pitch * 0.24)
    best_score: tuple[float, ...] | None = None
    best_origin = phase

    for k in range(first_k, last_k + 1):
        origin = phase + k * pitch
        slots = np.rint((origin - values) / pitch).astype(int)
        residuals = np.abs(values - (origin - slots * pitch))
        inliers = (slots >= 0) & (slots < count) & (residuals <= tolerance)
        unique_count = int(np.unique(slots[inliers]).size)
        inlier_count = int(np.count_nonzero(inliers))
        median_error = float(np.median(residuals[inliers])) if inlier_count else float("inf")
        # Prefer coverage, then candidate support, then the rightmost grid
        # origin closest to the rightmost observed candidate.
        score = (
            float(unique_count),
            float(inlier_count),
            -median_error,
            -abs(origin - float(np.max(values))),
        )
        if best_score is None or score > best_score:
            best_score = score
            best_origin = float(origin)

    return best_origin


def _unwrap_row_origins(origins: Sequence[float], pitch: float) -> np.ndarray:
    """Resolve whole-column phase slips using the majority of the five rows."""
    values = np.asarray(origins, dtype=np.float64)
    # Most rows should expose the same rightmost-column phase. If one row is
    # missing an edge hole, its best 63-slot window can slide by one pitch.
    # Align each row to the median origin before fitting the small row shear.
    reference = float(np.median(values))
    return values + np.rint((reference - values) / pitch) * pitch


def _make_anchors(
    points: np.ndarray,
    assignments: dict[tuple[int, int], tuple[int, float]],
) -> list[GridAnchor]:
    return [
        GridAnchor(
            image_x=float(points[candidate_index, 0]),
            image_y=float(points[candidate_index, 1]),
            column=float(column_index + 1),
            row_index=float(row_index),
        )
        for (row_index, column_index), (candidate_index, _) in assignments.items()
    ]


def _fit_robust_calibration(
    name: str,
    points: np.ndarray,
    assignments: dict[tuple[int, int], tuple[int, float]],
    columns: int,
    rows: int,
    gate_px: float,
) -> BankCalibration:
    """Fit an affine calibration while pruning large-residual assignments."""
    if len(assignments) < 6:
        raise ValueError(f"Not enough grid assignments to fit the {name} bank.")

    active = dict(assignments)
    calibration: BankCalibration | None = None
    for _ in range(4):
        anchors = _make_anchors(points, active)
        calibration = BankCalibration.fit(name, anchors, columns, rows)
        errors: list[tuple[tuple[int, int], float]] = []
        for cell, (candidate_index, _) in active.items():
            anchor = points[candidate_index]
            column_value, row_value = calibration.image_to_grid(
                float(anchor[0]), float(anchor[1])
            )
            predicted = calibration.grid_to_image(round(column_value), round(row_value))
            error = float(np.hypot(anchor[0] - predicted[0], anchor[1] - predicted[1]))
            errors.append((cell, error))

        residual_values = np.asarray([error for _, error in errors], dtype=np.float64)
        median = float(np.median(residual_values))
        mad = float(np.median(np.abs(residual_values - median)))
        threshold = min(gate_px, max(2.0, median + 3.0 * 1.4826 * mad))
        retained = {cell for cell, error in errors if error <= threshold}
        if len(retained) < 6 or len(retained) == len(active):
            break
        active = {cell: value for cell, value in active.items() if cell in retained}

    assert calibration is not None
    return calibration


def _assign_to_calibration(
    points: np.ndarray,
    calibration: BankCalibration,
    gate_px: float,
) -> dict[tuple[int, int], tuple[int, float]]:
    """Assign each candidate to its closest in-range logical grid cell."""
    selected: dict[tuple[int, int], tuple[int, float]] = {}
    for candidate_index, point in enumerate(points):
        column_value, row_value = calibration.image_to_grid(
            float(point[0]), float(point[1])
        )
        column = int(round(column_value))
        row_index = int(round(row_value))
        if not 1 <= column <= calibration.columns or not 0 <= row_index < calibration.rows:
            continue
        predicted_x, predicted_y = calibration.grid_to_image(column, row_index)
        error = float(np.hypot(point[0] - predicted_x, point[1] - predicted_y))
        if error > gate_px:
            continue
        cell = (row_index, column - 1)
        previous = selected.get(cell)
        if previous is None or error < previous[1]:
            selected[cell] = (candidate_index, error)
    return selected


def _fit_bank(
    candidates: Sequence[HoleCandidate],
    candidate_indices: Sequence[int],
    bank_name: str,
    row_labels: Sequence[str],
    columns: int,
    max_iterations: int,
) -> BankGridFit:
    points = np.asarray(
        [[candidates[index].x, candidates[index].y] for index in candidate_indices],
        dtype=np.float64,
    )
    if points.shape[0] < max(30, columns // 2):
        raise ValueError(
            f"Only {points.shape[0]} candidates in {bank_name}; too few to fit its grid."
        )

    centre, column_axis, row_axis, eigenvalues = _principal_axes(points)
    if eigenvalues[-1] / max(eigenvalues[0], 1e-12) < 2.0:
        raise ValueError(f"Candidate layout in {bank_name} does not resemble a terminal grid.")

    centered = points - centre
    projected_columns = centered @ column_axis
    projected_rows = centered @ row_axis
    row_labels_index, row_centres = _cluster_rows(projected_rows, len(row_labels))
    row_cluster_diagnostics = _validate_row_clusters(
        bank_name,
        row_centres,
        row_labels_index,
        columns,
    )

    # Estimate the column lattice across all five rows first. This pools the
    # repeated column positions and prevents a sparse/noisy individual row
    # from choosing a phase that is one complete hole off.
    global_pitch, global_phase = _periodic_fit(projected_columns, columns)
    row_origins: list[float] = []
    row_pitches: list[float] = []
    for row_index in range(len(row_labels)):
        row_values = projected_columns[row_labels_index == row_index]
        pitch, phase = _periodic_fit(
            row_values,
            columns,
            spacing_hint=global_pitch,
            phase_hint=global_phase,
        )
        origin = _choose_grid_origin(row_values, pitch, phase, columns)
        row_origins.append(origin)
        row_pitches.append(pitch)

    column_pitch = float(np.median(row_pitches))
    # A row missing a first/last hole can make its best-scoring 63-slot
    # window slide by one pitch. Resolve those whole-column phase slips using
    # the smooth row-to-row geometry shared by the bank.
    row_origins = _unwrap_row_origins(row_origins, column_pitch).tolist()
    row_index_values = np.arange(len(row_labels), dtype=np.float64)
    origin_u_slope, origin_u_intercept = np.polyfit(row_index_values, row_origins, 1)
    row_v_slope, row_v_intercept = np.polyfit(row_index_values, row_centres, 1)
    row_pitch = float(abs(row_v_slope))
    if row_pitch <= 0:
        raise ValueError(f"Could not estimate row spacing in {bank_name}.")

    # Construct a first affine lattice in image space. Column 1 is at the
    # rightmost end; row index increases from top to bottom.
    u_origin = float(origin_u_intercept)
    v_origin = float(row_v_intercept)
    row_u_step = float(origin_u_slope)
    row_v_step = float(row_v_slope)
    gate_px = min(column_pitch, row_pitch) * 0.42

    initial: dict[tuple[int, int], tuple[int, float]] = {}
    for local_index, point in enumerate(points):
        row_index = int(row_labels_index[local_index])
        u_value = float(projected_columns[local_index])
        v_value = float(projected_rows[local_index])
        row_u = u_origin + row_index * row_u_step
        row_v = v_origin + row_index * row_v_step
        column_index = int(round((row_u - u_value) / column_pitch))
        if not 0 <= column_index < columns:
            continue
        predicted_u = row_u - column_index * column_pitch
        predicted_v = row_v
        error = float(np.hypot(u_value - predicted_u, v_value - predicted_v))
        if error > gate_px:
            continue
        cell = (row_index, column_index)
        previous = initial.get(cell)
        if previous is None or error < previous[1]:
            initial[cell] = (local_index, error)

    if len(initial) < 6:
        raise ValueError(
            f"Could not establish a stable initial grid in {bank_name}; "
            "inspect the candidate detections and terminal-bank ROIs."
        )

    calibration = _fit_robust_calibration(
        bank_name, points, initial, columns, len(row_labels), gate_px
    )
    assignments = initial
    for _ in range(max_iterations):
        updated = _assign_to_calibration(points, calibration, gate_px)
        if len(updated) < 6:
            break
        signature_old = {cell: index for cell, (index, _) in assignments.items()}
        signature_new = {cell: index for cell, (index, _) in updated.items()}
        assignments = updated
        calibration = _fit_robust_calibration(
            bank_name, points, assignments, columns, len(row_labels), gate_px
        )
        if signature_new == signature_old:
            break

    # Re-evaluate final assignments against the final fitted transform.
    assignments = _assign_to_calibration(points, calibration, gate_px)
    used_local_indices = {candidate_index for candidate_index, _ in assignments.values()}
    all_expected = {
        (row_index, column_index)
        for row_index in range(len(row_labels))
        for column_index in range(columns)
    }
    missing = tuple(sorted(all_expected - set(assignments)))

    fitted_assignments: list[GridAssignment] = []
    for (row_index, column_index), (local_index, _) in sorted(assignments.items()):
        global_index = candidate_indices[local_index]
        candidate = candidates[global_index]
        predicted_x, predicted_y = calibration.grid_to_image(column_index + 1, row_index)
        error = float(np.hypot(candidate.x - predicted_x, candidate.y - predicted_y))
        fitted_assignments.append(
            GridAssignment(
                candidate_index=global_index,
                bank=bank_name,
                row_index=row_index,
                row_label=str(row_labels[row_index]),
                column=column_index + 1,
                detected_x=float(candidate.x),
                detected_y=float(candidate.y),
                predicted_x=float(predicted_x),
                predicted_y=float(predicted_y),
                error_px=error,
            )
        )

    unmatched = tuple(
        index
        for local_index, index in enumerate(candidate_indices)
        if local_index not in used_local_indices
    )
    column_pitch_fitted = float(
        np.hypot(
            calibration.grid_to_image(2, 0)[0] - calibration.grid_to_image(1, 0)[0],
            calibration.grid_to_image(2, 0)[1] - calibration.grid_to_image(1, 0)[1],
        )
    )
    row_pitch_fitted = float(
        np.median(
            [
                np.hypot(
                    calibration.grid_to_image(1, row + 1)[0]
                    - calibration.grid_to_image(1, row)[0],
                    calibration.grid_to_image(1, row + 1)[1]
                    - calibration.grid_to_image(1, row)[1],
                )
                for row in range(len(row_labels) - 1)
            ]
        )
    )

    return BankGridFit(
        name=bank_name,
        calibration=calibration,
        assignments=tuple(fitted_assignments),
        missing_cells=missing,
        unmatched_candidate_indices=unmatched,
        column_pitch_px=column_pitch_fitted,
        row_pitch_px=row_pitch_fitted,
        row_cluster_diagnostics=row_cluster_diagnostics,
    )


def fit_board_grid(
    candidates: Sequence[HoleCandidate],
    profile: BoardProfile = STANDARD_830,
    *,
    max_iterations: int = 6,
) -> BoardGridFit:
    """Automatically fit both terminal-bank grids from detected candidates.

    The detector must label candidates as upper or lower through its search
    regions. No BoardCalibration or expected pixel coordinates are used as
    input to this function.
    """
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")

    banks: list[BankGridFit] = []
    for bank in profile.terminal_banks:
        indices = [
            index for index, candidate in enumerate(candidates)
            if candidate.bank == bank.key
        ]
        banks.append(
            _fit_bank(
                candidates,
                indices,
                bank.key,
                bank.rows,
                profile.columns,
                max_iterations,
            )
        )

    bank_by_name = {bank.name: bank.calibration for bank in banks}
    calibration = BoardCalibration(
        upper=bank_by_name["upper"],
        lower=bank_by_name["lower"],
    )
    return BoardGridFit(
        calibration=calibration,
        banks=tuple(banks),
        candidate_count=len(candidates),
    )
