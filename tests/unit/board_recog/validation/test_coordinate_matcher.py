import unittest

import cv2
import numpy as np

from breadboard_buddy.recog.board_recog import NodeMapper
from breadboard_buddy.recog.board_recog.validation.calibration_metrics import calculate_metrics
from breadboard_buddy.recog.board_recog.validation.coordinate_matcher import match_hole_candidates
from breadboard_buddy.recog.board_recog.validation.hole_detector import detect_hole_candidates


class CoordinateMatcherTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mapper = NodeMapper.for_reference_board()

    def test_synthetic_image_detection_matches_all_630_expected_holes(self) -> None:
        image = np.full((853, 1280, 3), 245, dtype=np.uint8)
        regions = {
            "upper": (70, 295, 1230, 405),
            "lower": (70, 415, 1230, 525),
        }
        for bank in ("upper", "lower"):
            row_labels = self.mapper.profile.bank(bank).rows
            for row_index, _ in enumerate(row_labels):
                for column in range(1, self.mapper.profile.columns + 1):
                    x, y = self.mapper.hole_center(bank, column, row_index)
                    cv2.circle(image, (round(x), round(y)), 4, (20, 20, 20), -1, cv2.LINE_AA)

        candidates = detect_hole_candidates(image, regions)
        report = match_hole_candidates(self.mapper, candidates, max_distance_px=8.0)
        metrics = calculate_metrics(report, candidate_count=len(candidates))

        self.assertEqual(metrics.expected_count, 630)
        self.assertEqual(metrics.candidate_count, 630)
        self.assertEqual(metrics.matched_count, 630)
        self.assertEqual(metrics.missed_count, 0)
        self.assertEqual(metrics.extra_count, 0)
        self.assertGreaterEqual(metrics.detection_rate, 0.99)
        self.assertLess(metrics.mean_error_px or 0.0, 1.0)

    def test_matcher_never_assigns_one_detection_twice(self) -> None:
        from breadboard_buddy.recog.board_recog.validation.hole_detector import HoleCandidate

        x, y = self.mapper.hole_center("upper", 12, "A")
        one_candidate = HoleCandidate(
            x=x,
            y=y,
            radius=4.0,
            area=45.0,
            circularity=0.9,
            contrast=100.0,
            bank="upper",
        )
        report = match_hole_candidates(self.mapper, [one_candidate])
        self.assertEqual(len(report.matches), 1)
        self.assertEqual(len(report.missed), 629)
        self.assertEqual(len(report.extra), 0)

    def test_metrics_are_empty_when_no_candidates_match(self) -> None:
        report = match_hole_candidates(self.mapper, [])
        metrics = calculate_metrics(report, candidate_count=0)
        self.assertEqual(metrics.matched_count, 0)
        self.assertEqual(metrics.detection_rate, 0.0)
        self.assertIsNone(metrics.mean_error_px)


if __name__ == "__main__":
    unittest.main()
