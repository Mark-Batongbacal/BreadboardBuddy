import unittest

import numpy as np

from breadboard_buddy.recog.board_recog.validation.grid_fitter import (
    RowClusterQualityError,
    fit_board_grid,
)
from breadboard_buddy.recog.board_recog.validation.hole_detector import HoleCandidate


class GridFitterTests(unittest.TestCase):
    def _synthetic_candidates(self):
        rng = np.random.default_rng(42)
        candidates = []
        transforms = {
            "upper": (
                np.array([1218.0, 310.0]),
                np.array([-18.32, 0.20]),
                np.array([0.65, 20.0]),
            ),
            "lower": (
                np.array([1218.0, 430.0]),
                np.array([-18.32, 0.20]),
                np.array([0.65, 20.0]),
            ),
        }
        omitted = {(0, 1), (2, 23), (4, 63)}

        for bank, (origin, column_vector, row_vector) in transforms.items():
            for row_index in range(5):
                for column in range(1, 64):
                    point = (
                        origin
                        + (column - 1) * column_vector
                        + row_index * row_vector
                        + rng.normal(0.0, 0.45, 2)
                    )
                    if (row_index, column) in omitted:
                        continue
                    candidates.append(
                        HoleCandidate(
                            x=float(point[0]),
                            y=float(point[1]),
                            radius=4.0,
                            area=45.0,
                            circularity=0.9,
                            contrast=80.0,
                            bank=bank,
                        )
                    )

            # A few unrelated blobs should remain unmatched rather than
            # distorting the 63 x 5 affine lattice.
            for _ in range(8):
                x = rng.uniform(70.0, 1230.0)
                y = rng.uniform(285.0, 400.0) if bank == "upper" else rng.uniform(415.0, 530.0)
                candidates.append(
                    HoleCandidate(x, y, 4.0, 45.0, 0.9, 80.0, bank)
                )

        return candidates, transforms

    def test_fits_both_banks_without_reference_calibration(self):
        candidates, transforms = self._synthetic_candidates()

        result = fit_board_grid(candidates)

        self.assertEqual(result.candidate_count, len(candidates))
        self.assertEqual(len(result.banks), 2)
        self.assertGreaterEqual(result.matched_count, 620)
        self.assertLessEqual(result.missing_count, 10)

        for bank_fit in result.banks:
            origin, column_vector, row_vector = transforms[bank_fit.name]
            calibration = bank_fit.calibration
            fitted_points = (
                calibration.grid_to_image(1, 0),
                calibration.grid_to_image(63, 0),
                calibration.grid_to_image(1, 4),
            )
            expected_points = (
                origin,
                origin + 62 * column_vector,
                origin + 4 * row_vector,
            )
            for fitted, expected in zip(fitted_points, expected_points):
                self.assertLess(np.linalg.norm(np.asarray(fitted) - expected), 2.0)

            self.assertGreaterEqual(bank_fit.coverage, 0.98)
            self.assertLess(bank_fit.p95_residual_px or 0.0, 2.0)
            diagnostics = bank_fit.row_cluster_diagnostics
            self.assertEqual(len(diagnostics.projected_centres_px), 5)
            self.assertEqual(len(diagnostics.candidate_counts), 5)
            self.assertTrue(
                all(count >= diagnostics.min_required_candidate_count
                    for count in diagnostics.candidate_counts)
            )
            self.assertEqual(len(diagnostics.spacing_px), 4)

    def _row_pattern_candidates(self, lower_row_positions, lower_last_row_columns=range(1, 64)):
        candidates = []
        for bank in ("upper", "lower"):
            row_positions = (
                [310.0 + row * 20.0 for row in range(5)]
                if bank == "upper"
                else list(lower_row_positions)
            )
            for row_index, y in enumerate(row_positions):
                columns = (
                    lower_last_row_columns
                    if bank == "lower" and row_index == 4
                    else range(1, 64)
                )
                for column in columns:
                    candidates.append(
                        HoleCandidate(
                            x=1218.0 - (column - 1) * 18.32,
                            y=float(y),
                            radius=4.0,
                            area=45.0,
                            circularity=0.9,
                            contrast=80.0,
                            bank=bank,
                        )
                    )
        return candidates

    def test_rejects_row_cluster_with_insufficient_candidate_support(self):
        for sparse_row_idx in range(5):
            row_positions = [430.0 + r * 20.0 for r in range(5)]
            candidates = self._row_pattern_candidates(
                row_positions,
                lower_last_row_columns=(1, 12, 23, 34, 45, 63) if sparse_row_idx == 4 else range(1, 64),
            )
            # If sparse row is at a different index, construct custom candidates
            if sparse_row_idx != 4:
                candidates = []
                for bank in ("upper", "lower"):
                    r_pos = [310.0 + r * 20.0 for r in range(5)] if bank == "upper" else row_positions
                    for r_i, y in enumerate(r_pos):
                        cols = (1, 12, 23, 34, 45, 63) if bank == "lower" and r_i == sparse_row_idx else range(1, 64)
                        for col in cols:
                            candidates.append(
                                HoleCandidate(
                                    x=1218.0 - (col - 1) * 18.32,
                                    y=float(y),
                                    radius=4.0,
                                    area=45.0,
                                    circularity=0.9,
                                    contrast=80.0,
                                    bank=bank,
                                )
                            )

            with self.assertRaises(RowClusterQualityError) as context:
                fit_board_grid(candidates)

            error = context.exception
            self.assertEqual(error.bank_name, "lower")
            self.assertLess(error.diagnostics.min_candidate_count, 21)
            self.assertIn("insufficient support", str(error))

    def test_sparse_row_at_arbitrary_positions(self):
        for sparse_row_idx in range(5):
            row_positions = [430.0 + r * 20.0 for r in range(5)]
            candidates = []
            for bank in ("upper", "lower"):
                r_pos = [310.0 + r * 20.0 for r in range(5)] if bank == "upper" else row_positions
                for r_i, y in enumerate(r_pos):
                    cols = (1, 12, 23, 34, 45, 63) if bank == "lower" and r_i == sparse_row_idx else range(1, 64)
                    for col in cols:
                        candidates.append(
                            HoleCandidate(
                                x=1218.0 - (col - 1) * 18.32,
                                y=float(y),
                                radius=4.0,
                                area=45.0,
                                circularity=0.9,
                                contrast=80.0,
                                bank=bank,
                            )
                        )
            with self.assertRaises(RowClusterQualityError):
                fit_board_grid(candidates)

    def test_rejects_inconsistent_row_spacing(self):
        candidates = self._row_pattern_candidates(
            [430.0, 450.0, 470.0, 490.0, 540.0],
        )

        with self.assertRaises(RowClusterQualityError) as context:
            fit_board_grid(candidates)

        error = context.exception
        self.assertEqual(error.bank_name, "lower")
        self.assertTrue(
            any("spacing is inconsistent" in reason for reason in error.reasons)
        )
        self.assertGreater(max(error.diagnostics.spacing_ratios), 1.35)

    def test_requires_candidates_for_both_banks(self):
        candidates, _ = self._synthetic_candidates()
        upper_only = [candidate for candidate in candidates if candidate.bank == "upper"]

        with self.assertRaises(ValueError):
            fit_board_grid(upper_only)

    def test_rejects_invalid_iteration_count(self):
        with self.assertRaises(ValueError):
            fit_board_grid([], max_iterations=0)


if __name__ == "__main__":
    unittest.main()
