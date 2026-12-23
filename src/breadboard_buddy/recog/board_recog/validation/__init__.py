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
from .ground_truth_audit import (
    AuditMatch,
    AuditReport,
    GroundTruthDataset,
    GroundTruthHole,
    GroundTruthValidationError,
    audit_candidates_against_ground_truth,
    create_empty_ground_truth_template,
    draw_annotation_guide_overlay,
    draw_audit_overlay,
    ground_truth_completeness,
    load_ground_truth,
    optimal_one_to_one_assignment,
    save_ground_truth,
    validate_ground_truth_dataset,
)
from .hole_detector import HoleCandidate, detect_hole_candidates

__all__ = [
    "AuditMatch",
    "AuditReport",
    "BankGridFit",
    "BoardGridFit",
    "CalibrationMetrics",
    "GridAssignment",
    "GroundTruthDataset",
    "GroundTruthHole",
    "GroundTruthValidationError",
    "HoleCandidate",
    "MatchReport",
    "RowClusterDiagnostics",
    "RowClusterQualityError",
    "audit_candidates_against_ground_truth",
    "calculate_metrics",
    "create_empty_ground_truth_template",
    "detect_hole_candidates",
    "draw_annotation_guide_overlay",
    "draw_audit_overlay",
    "fit_board_grid",
    "ground_truth_completeness",
    "load_ground_truth",
    "match_hole_candidates",
    "optimal_one_to_one_assignment",
    "save_ground_truth",
    "validate_ground_truth_dataset",
]
