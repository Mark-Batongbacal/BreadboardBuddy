"""Image-to-grid calibration for a fixed, top-down breadboard image.

This module deliberately does not detect a board or its holes. It fits an
affine image-to-grid transform from manually identified hole-centre anchors.
The upper and lower terminal banks are calibrated independently because the
centre channel creates a large physical gap between rows E and F.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class GridAnchor:
    """A manually identified hole centre and its logical grid position.

    column is 1-based (1–63 on the standard board); row_index is 0-based
    within one terminal bank (A/F = 0 through E/J = 4).
    """

    image_x: float
    image_y: float
    column: float
    row_index: float

    def __post_init__(self) -> None:
        values = (self.image_x, self.image_y, self.column, self.row_index)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Grid anchor values must all be finite.")


def _solve_3x3(matrix: list[list[float]], vector: list[float]) -> tuple[float, float, float]:
    """Solve a 3x3 linear system using pivoted Gauss-Jordan elimination."""
    augmented = [row[:] + [value] for row, value in zip(matrix, vector)]
    for pivot_index in range(3):
        pivot_row = max(
            range(pivot_index, 3),
            key=lambda row_index: abs(augmented[row_index][pivot_index]),
        )
        if abs(augmented[pivot_row][pivot_index]) < 1e-12:
            raise ValueError("Calibration anchors are degenerate; use non-collinear points.")
        augmented[pivot_index], augmented[pivot_row] = (
            augmented[pivot_row], augmented[pivot_index]
        )
        pivot = augmented[pivot_index][pivot_index]
        augmented[pivot_index] = [value / pivot for value in augmented[pivot_index]]
        for row_index in range(3):
            if row_index == pivot_index:
                continue
            factor = augmented[row_index][pivot_index]
            augmented[row_index] = [
                current - factor * pivot_value
                for current, pivot_value in zip(augmented[row_index], augmented[pivot_index])
            ]
    return tuple(augmented[index][3] for index in range(3))  # type: ignore[return-value]


def _fit_affine(
    anchors: Sequence[GridAnchor], target_attribute: str
) -> tuple[float, float, float]:
    """Least-squares fit of target = a*x + b*y + c."""
    if len(anchors) < 3:
        raise ValueError("At least three anchors are required for affine calibration.")

    rows = [(anchor.image_x, anchor.image_y, 1.0) for anchor in anchors]
    targets = [float(getattr(anchor, target_attribute)) for anchor in anchors]
    normal_matrix = [
        [sum(row[i] * row[j] for row in rows) for j in range(3)]
        for i in range(3)
    ]
    normal_vector = [
        sum(row[i] * target for row, target in zip(rows, targets))
        for i in range(3)
    ]
    return _solve_3x3(normal_matrix, normal_vector)


@dataclass(frozen=True)
class BankCalibration:
    """Affine map from image pixels to one terminal bank's logical grid."""

    name: str
    columns: int
    rows: int
    column_coefficients: tuple[float, float, float]
    row_coefficients: tuple[float, float, float]

    @classmethod
    def fit(
        cls,
        name: str,
        anchors: Sequence[GridAnchor],
        columns: int = 63,
        rows: int = 5,
    ) -> "BankCalibration":
        if columns < 1 or rows < 1:
            raise ValueError("Calibration grid dimensions must be positive.")
        for anchor in anchors:
            if not 1 <= anchor.column <= columns:
                raise ValueError(f"Anchor column must be between 1 and {columns}.")
            if not 0 <= anchor.row_index <= rows - 1:
                raise ValueError(f"Anchor row index must be between 0 and {rows - 1}.")
        return cls(
            name=name,
            columns=columns,
            rows=rows,
            column_coefficients=_fit_affine(anchors, "column"),
            row_coefficients=_fit_affine(anchors, "row_index"),
        )

    def image_to_grid(self, image_x: float, image_y: float) -> tuple[float, float]:
        """Convert a pixel coordinate to fractional (column, row-index)."""
        a, b, c = self.column_coefficients
        d, e, f = self.row_coefficients
        return (a * image_x + b * image_y + c, d * image_x + e * image_y + f)

    def grid_to_image(self, column: float, row_index: float) -> tuple[float, float]:
        """Convert a fractional grid position to an image pixel coordinate."""
        a, b, c = self.column_coefficients
        d, e, f = self.row_coefficients
        determinant = a * e - b * d
        if abs(determinant) < 1e-12:
            raise ValueError("Calibration transform cannot be inverted.")
        target_column = column - c
        target_row = row_index - f
        image_x = (target_column * e - b * target_row) / determinant
        image_y = (a * target_row - target_column * d) / determinant
        return image_x, image_y


@dataclass(frozen=True)
class BoardCalibration:
    """Independent affine calibrations for upper and lower terminal banks."""

    upper: BankCalibration
    lower: BankCalibration

    def __post_init__(self) -> None:
        if self.upper.columns != self.lower.columns:
            raise ValueError("Upper and lower calibrations must use the same column count.")
        if self.upper.rows != self.lower.rows:
            raise ValueError("Upper and lower calibrations must use the same row count.")

    @property
    def columns(self) -> int:
        return self.upper.columns

    @property
    def rows_per_bank(self) -> int:
        return self.upper.rows

    @classmethod
    def from_anchors(
        cls,
        upper_anchors: Sequence[GridAnchor],
        lower_anchors: Sequence[GridAnchor],
        columns: int = 63,
        rows_per_bank: int = 5,
    ) -> "BoardCalibration":
        """Fit both terminal banks from manually measured hole centres."""
        return cls(
            upper=BankCalibration.fit("upper", upper_anchors, columns, rows_per_bank),
            lower=BankCalibration.fit("lower", lower_anchors, columns, rows_per_bank),
        )

    @classmethod
    def reference_topdown_830(cls) -> "BoardCalibration":
        """Return a first-pass calibration for the top-down reference JPEG.

        The anchor coordinates are approximate manual measurements of the
        four outer terminal-grid hole centres in the 1280x853 reference image.
        Re-measure/refit these anchors before treating pixel coordinates as
        production-accurate. This preset is not an automatic detector.
        """
        upper = (
            GridAnchor(82.0, 310.0, 1, 0),
            GridAnchor(1218.0, 310.0, 63, 0),
            GridAnchor(82.0, 390.0, 1, 4),
            GridAnchor(1218.0, 390.0, 63, 4),
        )
        lower = (
            GridAnchor(82.0, 430.0, 1, 0),
            GridAnchor(1218.0, 430.0, 63, 0),
            GridAnchor(82.0, 510.0, 1, 4),
            GridAnchor(1218.0, 510.0, 63, 4),
        )
        return cls.from_anchors(upper, lower, columns=63, rows_per_bank=5)
