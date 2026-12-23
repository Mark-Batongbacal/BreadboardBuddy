import unittest

from breadboard_buddy.recog.board_recog.board_calibration import (
    BankCalibration,
    BoardCalibration,
    GridAnchor,
)


class BoardCalibrationTests(unittest.TestCase):
    @staticmethod
    def image_point(column: float, row: float) -> tuple[float, float]:
        # A synthetic affine image with mild rotation and skew.
        return (120.0 + 9.0 * (column - 1) + 0.4 * row,
                80.0 + 0.05 * (column - 1) + 18.0 * row)

    def test_affine_fit_recovers_known_grid_positions(self) -> None:
        positions = ((1, 0), (63, 0), (1, 4), (63, 4), (32, 2))
        anchors = tuple(
            GridAnchor(*self.image_point(column, row), column, row)
            for column, row in positions
        )
        calibration = BankCalibration.fit("upper", anchors)
        image_x, image_y = self.image_point(31, 3)
        column, row = calibration.image_to_grid(image_x, image_y)
        self.assertAlmostEqual(column, 31, places=6)
        self.assertAlmostEqual(row, 3, places=6)

    def test_grid_to_image_is_inverse_of_image_to_grid(self) -> None:
        positions = ((1, 0), (63, 0), (1, 4), (63, 4))
        anchors = tuple(
            GridAnchor(*self.image_point(column, row), column, row)
            for column, row in positions
        )
        calibration = BankCalibration.fit("upper", anchors)
        image_point = calibration.grid_to_image(12, 2)
        self.assertAlmostEqual(calibration.image_to_grid(*image_point)[0], 12, places=6)
        self.assertAlmostEqual(calibration.image_to_grid(*image_point)[1], 2, places=6)

    def test_collinear_anchors_are_rejected(self) -> None:
        anchors = (
            GridAnchor(10, 10, 1, 0),
            GridAnchor(20, 20, 2, 1),
            GridAnchor(30, 30, 3, 2),
        )
        with self.assertRaises(ValueError):
            BankCalibration.fit("upper", anchors)

    def test_both_banks_are_required(self) -> None:
        anchors = tuple(
            GridAnchor(*self.image_point(column, row), column, row)
            for column, row in ((1, 0), (63, 0), (1, 4), (63, 4))
        )
        with self.assertRaises(ValueError):
            BoardCalibration.from_anchors(anchors[:2], anchors[2:])


if __name__ == "__main__":
    unittest.main()
