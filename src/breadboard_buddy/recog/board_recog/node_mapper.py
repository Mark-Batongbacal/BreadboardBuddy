"""Map detected image points to breadboard holes and electrical nodes."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .board_calibration import BoardCalibration
from .board_profile import BoardProfile, STANDARD_830


@dataclass(frozen=True)
class HoleLocation:
    """The nearest valid logical hole for an image point."""

    bank: str
    column: int
    row_label: str
    row_index: int


class NodeMapper:
    """Convert image pixel coordinates into electrical terminal node IDs.

    The mapper currently handles the two terminal banks. Power-rail topology
    is represented in BoardProfile, but rail image calibration is intentionally
    deferred until the rail geometry and electrical splits of the physical
    reference board have been verified.
    """

    def __init__(
        self,
        calibration: BoardCalibration,
        profile: BoardProfile = STANDARD_830,
        max_grid_error: float = 0.35,
    ) -> None:
        if calibration.columns != profile.columns:
            raise ValueError("Calibration and board profile column counts do not match.")
        if not 0 < max_grid_error < 0.5:
            raise ValueError("max_grid_error must be greater than 0 and less than 0.5.")
        if calibration.rows_per_bank != len(profile.bank("upper").rows):
            raise ValueError("Upper calibration row count does not match the board profile.")
        if calibration.rows_per_bank != len(profile.bank("lower").rows):
            raise ValueError("Lower calibration row count does not match the board profile.")
        self.profile = profile
        self.calibration = calibration
        self.max_grid_error = max_grid_error

    @classmethod
    def for_reference_board(cls, profile: BoardProfile = STANDARD_830) -> "NodeMapper":
        """Create a mapper using the first-pass top-down reference calibration."""
        return cls(BoardCalibration.reference_topdown_830(), profile=profile)

    def locate_hole(self, x: float, y: float) -> HoleLocation | None:
        """Return a hole only when the point is sufficiently close to its centre.

        Points between holes, in the centre channel, or outside the terminal
        field return None rather than being silently snapped to a node.
        """
        if not math.isfinite(x) or not math.isfinite(y):
            return None

        candidates: list[tuple[float, HoleLocation]] = []
        for bank_key in ("upper", "lower"):
            bank = self.profile.bank(bank_key)
            calibration = getattr(self.calibration, bank_key)
            column_value, row_value = calibration.image_to_grid(x, y)
            column = round(column_value)
            row_index = round(row_value)
            column_error = abs(column_value - column)
            row_error = abs(row_value - row_index)

            if not 1 <= column <= self.profile.columns:
                continue
            if not 0 <= row_index < len(bank.rows):
                continue
            if column_error > self.max_grid_error or row_error > self.max_grid_error:
                continue

            location = HoleLocation(
                bank=bank.key,
                column=column,
                row_label=bank.rows[row_index],
                row_index=row_index,
            )
            candidates.append((column_error**2 + row_error**2, location))

        if not candidates:
            return None
        return min(candidates, key=lambda candidate: candidate[0])[1]

    def get_node(self, x: float, y: float) -> str | None:
        """Return the terminal electrical node at pixel (x, y) or None."""
        hole = self.locate_hole(x, y)
        if hole is None:
            return None
        return self.profile.node_for_terminal(hole.bank, hole.column)

    def hole_center(self, bank: str, column: int, row: str | int) -> tuple[float, float]:
        """Return the calibrated pixel centre for a logical terminal hole.

        row may be a row label (A–E/F–J) or a zero-based index within the
        selected bank. This helper is useful for tests and calibration overlays.
        """
        selected_bank = self.profile.bank(bank)
        if not 1 <= column <= self.profile.columns:
            raise ValueError(f"Column must be between 1 and {self.profile.columns}.")
        if isinstance(row, str):
            try:
                row_index = selected_bank.rows.index(row.upper())
            except ValueError as error:
                raise ValueError(f"Row {row!r} does not belong to bank {bank!r}.") from error
        else:
            row_index = row
        if not 0 <= row_index < len(selected_bank.rows):
            raise ValueError(f"Row index must be between 0 and {len(selected_bank.rows) - 1}.")
        calibration = getattr(self.calibration, selected_bank.key)
        return calibration.grid_to_image(column, row_index)
