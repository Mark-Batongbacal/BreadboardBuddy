"""Summary metrics for OpenCV hole-detection calibration checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .coordinate_matcher import MatchReport


@dataclass(frozen=True)
class CalibrationMetrics:
    expected_count: int
    candidate_count: int
    matched_count: int
    missed_count: int
    extra_count: int
    detection_rate: float
    mean_error_px: float | None
    median_error_px: float | None
    p95_error_px: float | None
    max_error_px: float | None


def calculate_metrics(report: MatchReport, candidate_count: int) -> CalibrationMetrics:
    errors = np.asarray([match.error_px for match in report.matches], dtype=np.float64)
    if errors.size:
        mean_error = float(np.mean(errors))
        median_error = float(np.median(errors))
        p95_error = float(np.percentile(errors, 95))
        max_error = float(np.max(errors))
    else:
        mean_error = median_error = p95_error = max_error = None

    expected_count = len(report.expected)
    matched_count = len(report.matches)
    return CalibrationMetrics(
        expected_count=expected_count,
        candidate_count=candidate_count,
        matched_count=matched_count,
        missed_count=len(report.missed),
        extra_count=len(report.extra),
        detection_rate=matched_count / expected_count if expected_count else 0.0,
        mean_error_px=mean_error,
        median_error_px=median_error,
        p95_error_px=p95_error,
        max_error_px=max_error,
    )
