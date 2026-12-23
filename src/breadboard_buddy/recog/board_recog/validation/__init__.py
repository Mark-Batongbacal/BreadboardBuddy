"""OpenCV-based validation tools for breadboard geometry."""

from .calibration_metrics import CalibrationMetrics, calculate_metrics
from .coordinate_matcher import MatchReport, match_hole_candidates
from .hole_detector import HoleCandidate, detect_hole_candidates

__all__ = [
    "CalibrationMetrics",
    "HoleCandidate",
    "MatchReport",
    "calculate_metrics",
    "detect_hole_candidates",
    "match_hole_candidates",
]
