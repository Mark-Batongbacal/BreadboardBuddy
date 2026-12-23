import unittest

from breadboard_buddy.recog.board_recog.board_calibration import (
    BankCalibration,
    BoardCalibration,
    GridAnchor,
)


class BoardCalibrationTests(unittest.TestCase):
    @staticmethod
    def image_point(column: float, row: float) -> tuple[float, float]:
        return (
            120.0 + 9.0 * (column - 1) + 0.4 * row,
            80.0 + 0.05 * (column - 1) + 18.0 * row,
        )

    def test_affine_fit_recovers_known_grid_position(self) -> None:
        positions = ((1, 0), (63, 0), (1, 4), (63, 4), (32, 2))
        anchors = tuple(
            GridAnchor(*self.image_point(column, row), column, row)
            for column, row in positions
        )
        calibration = BankCalibration.fit("upper", anchors)
        pixel = self.image_point(31, 3)
        column, row = calibration.image_to_grid(*pixel)
        self.assertAlmostEqual(column, 31, places=5)
        self.assertAlmostEqual(row, 3, places=5)

    def test_grid_to_image_is_inverse(self) -> None:
        positions = ((1, 0), (63, 0), (1, 4), (63, 4))
        anchors = tuple(
            GridAnchor(*self.image_point(column, row), column, row)
            for column, row in positions
        )
        calibration = BankCalibration.fit("upper", anchors)
        pixel = calibration.grid_to_image(12, 2)
        result = calibration.image_to_grid(*pixel)
        self.assertAlmostEqual(result[0], 12, places=5)
        self.assertAlmostEqual(result[1], 2, places=5)

    def test_two_terminal_banks_can_be_calibrated_separately(self) -> None:
        anchors = tuple(
            GridAnchor(*self.image_point(column, row), column, row)
            for column, row in ((1, 0), (63, 0), (1, 4), (63, 4))
        )
        calibration = BoardCalibration.from_anchors(anchors, anchors)
        self.assertEqual(calibration.columns, 63)
        self.assertEqual(calibration.rows_per_bank, 5)


if __name__ == "__main__":
    unittest.main()
