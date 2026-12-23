"""OpenCV-based validation tools for breadboard geometry."""

from .calibration_metrics import CalibrationMetrics, calculate_metrics
from .coordinate_matcher import MatchReport, match_hole_candidates
from .grid_fitter import (
    BankGridFit,
    BoardGridFit,
    GridAssignment,
    RowClusterDiagnostics,
    RowClusterQualityError,
    fit_board_grid,
)
from .hole_detector import HoleCandidate, detect_hole_candidates

__all__ = [
    "BankGridFit",
    "BoardGridFit",
    "CalibrationMetrics",
    "GridAssignment",
    "HoleCandidate",
    "MatchReport",
    "RowClusterDiagnostics",
    "RowClusterQualityError",
    "calculate_metrics",
    "detect_hole_candidates",
    "fit_board_grid",
    "match_hole_candidates",
]
