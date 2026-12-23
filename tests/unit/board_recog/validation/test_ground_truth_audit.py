import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from breadboard_buddy.recog.board_recog.validation.ground_truth_audit import (
    EXPECTED_HOLE_COUNT,
    GroundTruthDataset,
    GroundTruthHole,
    GroundTruthValidationError,
    audit_candidates_against_ground_truth,
    create_empty_ground_truth_template,
    draw_audit_overlay,
    ground_truth_completeness,
    load_ground_truth,
    save_ground_truth,
    validate_ground_truth_dataset,
)
from breadboard_buddy.recog.board_recog.validation.hole_detector import HoleCandidate


def _gt(bank: str, row: str, col: int, x: float, y: float, status: str = "verified") -> GroundTruthHole:
    return GroundTruthHole(bank=bank, row=row, column=col, x=x, y=y, verification_status=status)


def _cand(bank: str, x: float, y: float) -> HoleCandidate:
    return HoleCandidate(x=x, y=y, radius=4.0, area=40.0, circularity=0.85, contrast=50.0, bank=bank)


class GroundTruthAuditTests(unittest.TestCase):
    def test_exact_matches_and_zero_localization_error(self) -> None:
        gt = [_gt("upper", "A", 1, 100.0, 200.0), _gt("lower", "F", 1, 100.0, 400.0)]
        cands = [_cand("upper", 100.0, 200.0), _cand("lower", 100.0, 400.0)]
        report = audit_candidates_against_ground_truth(gt, cands, max_distance_px=8.0)

        det = report.metrics["overall"]["detection"]
        loc = report.metrics["overall"]["localization"]
        self.assertEqual(det["true_positives"], 2)
        self.assertEqual(det["false_positives"], 0)
        self.assertEqual(det["false_negatives"], 0)
        self.assertAlmostEqual(det["precision"], 1.0)
        self.assertAlmostEqual(det["recall"], 1.0)
        self.assertAlmostEqual(det["f1_score"], 1.0)
        self.assertAlmostEqual(loc["mean_error_px"], 0.0)
        self.assertAlmostEqual(loc["median_error_px"], 0.0)
        self.assertAlmostEqual(loc["p95_error_px"], 0.0)

    def test_small_localization_offsets_preserve_perfect_detection_and_report_errors(self) -> None:
        gt = [
            _gt("upper", "A", 1, 100.0, 200.0),
            _gt("upper", "A", 2, 120.0, 200.0),
            _gt("upper", "B", 1, 100.0, 220.0),
        ]
        cands = [
            _cand("upper", 101.0, 200.0),  # 1.0 px
            _cand("upper", 120.0, 203.0),  # 3.0 px
            _cand("upper", 100.0, 222.0),  # 2.0 px
        ]
        report = audit_candidates_against_ground_truth(gt, cands, max_distance_px=8.0)

        det = report.metrics["overall"]["detection"]
        loc = report.metrics["overall"]["localization"]
        self.assertEqual(det["precision"], 1.0)
        self.assertEqual(det["recall"], 1.0)
        self.assertAlmostEqual(loc["mean_error_px"], 2.0)
        self.assertAlmostEqual(loc["median_error_px"], 2.0)
        self.assertGreater(loc["p95_error_px"], 2.0)
        self.assertEqual(report.metrics["per_row"]["A"]["detection"]["true_positives"], 2)
        self.assertEqual(report.metrics["per_row"]["B"]["detection"]["true_positives"], 1)

    def test_false_positives_and_false_negatives(self) -> None:
        gt = [_gt("upper", "A", 1, 100.0, 200.0), _gt("upper", "A", 2, 120.0, 200.0)]
        cands = [_cand("upper", 100.5, 200.0), _cand("upper", 300.0, 200.0)]
        report = audit_candidates_against_ground_truth(gt, cands, max_distance_px=5.0)

        det = report.metrics["overall"]["detection"]
        self.assertEqual(det["true_positives"], 1)
        self.assertEqual(det["false_positives"], 1)
        self.assertEqual(det["false_negatives"], 1)
        self.assertAlmostEqual(det["precision"], 0.5)
        self.assertAlmostEqual(det["recall"], 0.5)
        self.assertAlmostEqual(det["f1_score"], 0.5)
        self.assertEqual(report.unmatched_ground_truth[0].hole_id, "upper:A2")
        self.assertEqual(report.unmatched_candidates[0][0], 1)

    def test_duplicate_detections_near_one_ground_truth_hole(self) -> None:
        gt = [_gt("upper", "A", 1, 100.0, 200.0)]
        cands = [_cand("upper", 100.5, 200.0), _cand("upper", 101.2, 200.0)]
        report = audit_candidates_against_ground_truth(gt, cands, max_distance_px=5.0)

        self.assertEqual(len(report.matches), 1)
        self.assertEqual(report.matches[0].candidate_index, 0)
        self.assertTrue(report.matches[0].is_ambiguous)
        self.assertEqual(report.matches[0].competing_candidate_count, 2)
        self.assertEqual(len(report.unmatched_candidates), 1)
        self.assertEqual(report.unmatched_candidates[0][0], 1)

    def test_two_ground_truth_holes_competing_uses_optimal_one_to_one_assignment(self) -> None:
        # Greedy nearest-neighbor would match GT2->C1 (dist 1.0), stranding GT1 and C2 (dist 9.0 > 6.0).
        # Optimal bipartite matching matches GT1->C1 (4.0) and GT2->C2 (4.0) for 2 true positives.
        gt = [_gt("upper", "A", 1, 0.0, 0.0), _gt("upper", "A", 2, 5.0, 0.0)]
        cands = [_cand("upper", 4.0, 0.0), _cand("upper", 9.0, 0.0)]
        report = audit_candidates_against_ground_truth(gt, cands, max_distance_px=6.0)

        self.assertEqual(len(report.matches), 2)
        matched_pairs = {(m.ground_truth.hole_id, m.candidate_index) for m in report.matches}
        self.assertEqual(matched_pairs, {("upper:A1", 0), ("upper:A2", 1)})
        self.assertEqual(len(report.unmatched_ground_truth), 0)
        self.assertEqual(len(report.unmatched_candidates), 0)

    def test_matching_distance_boundaries_and_borderline_flag(self) -> None:
        gt = [_gt("upper", "A", 1, 100.0, 200.0), _gt("upper", "A", 2, 120.0, 200.0)]
        cands = [
            _cand("upper", 105.0, 200.0),    # exact boundary 5.0 <= 5.0 (borderline >= 3.75)
            _cand("upper", 125.01, 200.0),   # just outside 5.01 > 5.0
        ]
        report = audit_candidates_against_ground_truth(gt, cands, max_distance_px=5.0)

        self.assertEqual(len(report.matches), 1)
        self.assertEqual(report.matches[0].ground_truth.hole_id, "upper:A1")
        self.assertTrue(report.matches[0].is_borderline)
        self.assertEqual(len(report.borderline_matches), 1)
        self.assertEqual(report.unmatched_ground_truth[0].hole_id, "upper:A2")
        self.assertEqual(report.unmatched_candidates[0][0], 1)

    def test_matching_prefers_cardinality_over_shorter_single_match(self) -> None:
        # A single exact match (GT2->C1) would strand GT1 and C2 even though two
        # valid boundary-distance matches exist. Optimal assignment must take both.
        gt = [_gt("upper", "A", 1, 0.0, 0.0), _gt("upper", "A", 2, 8.0, 0.0)]
        cands = [_cand("upper", 8.0, 0.0), _cand("upper", 16.0, 0.0)]
        report = audit_candidates_against_ground_truth(gt, cands, max_distance_px=8.0)

        self.assertEqual(len(report.matches), 2)
        self.assertEqual(len(report.unmatched_ground_truth), 0)
        self.assertEqual(len(report.unmatched_candidates), 0)

    def test_empty_ground_truth_and_empty_candidates(self) -> None:
        empty_report = audit_candidates_against_ground_truth([], [])
        self.assertEqual(empty_report.ground_truth_count, 0)
        self.assertEqual(empty_report.candidate_count, 0)
        self.assertIsNone(empty_report.metrics["overall"]["detection"]["precision"])
        self.assertIsNone(empty_report.metrics["overall"]["localization"]["mean_error_px"])

        gt_only = audit_candidates_against_ground_truth([_gt("upper", "A", 1, 10.0, 10.0)], [])
        self.assertEqual(gt_only.metrics["overall"]["detection"]["false_negatives"], 1)
        self.assertEqual(gt_only.metrics["overall"]["detection"]["recall"], 0.0)

        cand_only = audit_candidates_against_ground_truth([], [_cand("upper", 10.0, 10.0)])
        self.assertEqual(cand_only.metrics["overall"]["detection"]["false_positives"], 1)
        self.assertEqual(cand_only.metrics["overall"]["detection"]["precision"], 0.0)

    def test_one_to_one_assignment_guarantees_across_banks(self) -> None:
        gt = [_gt("upper", "A", i, float(i * 10), 100.0) for i in range(1, 6)]
        cands = [_cand("upper", float(i * 10) + 0.5, 100.0) for i in range(1, 6)]
        cands.append(_cand("lower", 10.5, 100.0))  # same x,y but wrong bank
        report = audit_candidates_against_ground_truth(gt, cands, max_distance_px=5.0)

        gt_ids = [m.ground_truth.hole_id for m in report.matches]
        cand_ids = [m.candidate_index for m in report.matches]
        self.assertEqual(len(gt_ids), len(set(gt_ids)))
        self.assertEqual(len(cand_ids), len(set(cand_ids)))
        self.assertEqual(len(report.matches), 5)
        self.assertEqual(len(report.unmatched_candidates), 1)
        self.assertEqual(report.unmatched_candidates[0][1].bank, "lower")

    def test_rejects_unverified_ground_truth_and_round_trips_template(self) -> None:
        template = create_empty_ground_truth_template("topdown_830.jpg")
        self.assertEqual(len(template.holes), 630)
        self.assertEqual(len(template.verified_holes), 0)

        with self.assertRaises(ValueError):
            audit_candidates_against_ground_truth(template.holes, [_cand("upper", 10.0, 10.0)])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gt.json"
            save_ground_truth(template, path)
            loaded = load_ground_truth(path)
            self.assertEqual(len(loaded.holes), 630)
            self.assertEqual(len(loaded.unverified_holes), 630)

    def test_draw_audit_overlay_returns_same_shape_image(self) -> None:
        gt = [_gt("upper", "A", 1, 50.0, 50.0), _gt("upper", "A", 2, 70.0, 50.0)]
        cands = [_cand("upper", 51.0, 50.0), _cand("upper", 120.0, 50.0)]
        report = audit_candidates_against_ground_truth(gt, cands, max_distance_px=5.0)
        image = np.zeros((100, 150, 3), dtype=np.uint8)
        overlay = draw_audit_overlay(image, report)
        self.assertEqual(overlay.shape, image.shape)

    def _verified_template(self, verified_count: int) -> tuple[GroundTruthHole, ...]:
        template = create_empty_ground_truth_template("topdown_830.jpg")
        holes = []
        for index, hole in enumerate(template.holes):
            if index < verified_count:
                holes.append(
                    GroundTruthHole(
                        bank=hole.bank,
                        row=hole.row,
                        column=hole.column,
                        x=100.0 + index,
                        y=200.0,
                        verification_status="verified",
                    )
                )
            else:
                holes.append(hole)
        return tuple(holes)

    def test_partial_annotation_with_one_hole_keeps_global_metrics_null(self) -> None:
        holes = self._verified_template(1)
        completeness = ground_truth_completeness(
            GroundTruthDataset("topdown_830.jpg", "frame", holes)
        )
        self.assertFalse(completeness["is_complete"])
        self.assertEqual(completeness["verified_count"], 1)
        self.assertEqual(completeness["unverified_count"], EXPECTED_HOLE_COUNT - 1)
        with self.assertRaises(ValueError):
            audit_candidates_against_ground_truth(
                holes, [_cand("upper", 100.0, 200.0)], require_complete=True
            )

    def test_partial_annotation_with_629_holes_keeps_global_metrics_null(self) -> None:
        holes = self._verified_template(EXPECTED_HOLE_COUNT - 1)
        completeness = ground_truth_completeness(
            GroundTruthDataset("topdown_830.jpg", "frame", holes)
        )
        self.assertFalse(completeness["is_complete"])
        self.assertEqual(completeness["verified_count"], 629)
        with self.assertRaises(ValueError):
            audit_candidates_against_ground_truth(
                holes, [_cand("upper", 100.0, 200.0)], require_complete=True
            )

    def test_complete_630_hole_annotation_allows_audit(self) -> None:
        holes = self._verified_template(EXPECTED_HOLE_COUNT)
        dataset = GroundTruthDataset("topdown_830.jpg", "frame", holes)
        validate_ground_truth_dataset(dataset)
        self.assertTrue(ground_truth_completeness(dataset)["is_complete"])
        report = audit_candidates_against_ground_truth(
            holes, [_cand("upper", 100.0, 200.0)], require_complete=True
        )
        self.assertEqual(report.metrics["overall"]["detection"]["true_positives"], 1)

    def test_duplicate_hole_ids_are_rejected(self) -> None:
        holes = list(self._verified_template(EXPECTED_HOLE_COUNT))
        holes.append(holes[0])
        with self.assertRaises(GroundTruthValidationError):
            validate_ground_truth_dataset(
                GroundTruthDataset("topdown_830.jpg", "frame", tuple(holes))
            )

    def test_invalid_row_bank_combination_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            GroundTruthHole(bank="upper", row="F", column=1, x=None, y=None)
        with self.assertRaises(ValueError):
            GroundTruthHole(bank="lower", row="A", column=1, x=None, y=None)

    def test_missing_expected_hole_is_rejected(self) -> None:
        holes = list(self._verified_template(EXPECTED_HOLE_COUNT))
        holes.pop(0)
        with self.assertRaises(GroundTruthValidationError):
            validate_ground_truth_dataset(
                GroundTruthDataset("topdown_830.jpg", "frame", tuple(holes))
            )

    def test_verified_hole_requires_finite_coordinates(self) -> None:
        with self.assertRaises(ValueError):
            GroundTruthHole("upper", "A", 1, float("nan"), 10.0, "verified")
        with self.assertRaises(ValueError):
            GroundTruthHole("upper", "A", 1, None, None, "verified")

    def test_gui_fallback_uses_bank_roi_not_image_center(self) -> None:
        script_path = Path(__file__).resolve().parents[4] / "scripts" / "audit_hole_ground_truth.py"
        spec = importlib.util.spec_from_file_location("audit_hole_ground_truth", script_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        hole = GroundTruthHole("upper", "A", 1, None, None, "unverified")
        regions = {
            "upper": (41, 680, 2007, 785),
            "lower": (41, 825, 2007, 930),
        }
        x, y, has_hint = module._initial_view_center(hole, {}, regions, (1536, 2048, 3))
        self.assertFalse(has_hint)
        self.assertEqual((x, y), (1024.0, 732.5))
        self.assertNotEqual((x, y), (2048 / 2.0, 1536 / 2.0))

        hint = {"upper:A1": (1620.0, 617.0)}
        hx, hy, has_hint = module._initial_view_center(hole, hint, regions, (1536, 2048, 3))
        self.assertTrue(has_hint)
        self.assertEqual((hx, hy), (1620.0, 617.0))


if __name__ == "__main__":
    unittest.main()
