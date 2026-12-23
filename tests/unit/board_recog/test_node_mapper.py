import unittest

from breadboard_buddy.recog.board_recog.node_mapper import NodeMapper


class NodeMapperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mapper = NodeMapper.for_reference_board()

    def test_measured_reference_pixel_for_column_one(self) -> None:
        # Independently specified from the reference JPEG: numbering starts
        # at the right edge, not the left edge.
        self.assertEqual(self.mapper.get_node(1218.0, 310.0), "TERMINAL_UPPER_1")

    def test_measured_reference_pixel_for_column_sixty_three(self) -> None:
        self.assertEqual(self.mapper.get_node(82.0, 310.0), "TERMINAL_UPPER_63")

    def test_upper_and_lower_banks_are_electrically_isolated(self) -> None:
        self.assertEqual(self.mapper.get_node(1218.0, 310.0), "TERMINAL_UPPER_1")
        self.assertEqual(self.mapper.get_node(1218.0, 430.0), "TERMINAL_LOWER_1")

    def test_rows_in_same_terminal_column_share_one_node(self) -> None:
        self.assertEqual(self.mapper.get_node(1218.0, 310.0), "TERMINAL_UPPER_1")
        self.assertEqual(self.mapper.get_node(1218.0, 390.0), "TERMINAL_UPPER_1")

    def test_hole_location_preserves_physical_row_label(self) -> None:
        hole = self.mapper.locate_hole(1218.0, 350.0)
        self.assertIsNotNone(hole)
        assert hole is not None
        self.assertEqual((hole.bank, hole.column, hole.row_label), ("upper", 1, "C"))

    def test_centre_channel_is_rejected(self) -> None:
        self.assertIsNone(self.mapper.get_node(1218.0, 410.0))

    def test_halfway_between_columns_is_rejected(self) -> None:
        # The midpoint between column 1 and column 2 must not snap to either.
        x_midpoint = 1218.0 - (1136.0 / 62.0) / 2.0
        self.assertIsNone(self.mapper.get_node(x_midpoint, 310.0))

    def test_coordinates_outside_terminal_field_are_rejected(self) -> None:
        self.assertIsNone(self.mapper.get_node(10.0, 10.0))

    def test_non_finite_coordinates_are_rejected(self) -> None:
        self.assertIsNone(self.mapper.get_node(float("nan"), 100.0))
        self.assertIsNone(self.mapper.get_node(100.0, float("inf")))


if __name__ == "__main__":
    unittest.main()
