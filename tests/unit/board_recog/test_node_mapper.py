import unittest

from breadboard_buddy.recog.board_recog.node_mapper import NodeMapper


class NodeMapperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mapper = NodeMapper.for_reference_board()

    def test_holes_in_same_terminal_column_share_node(self) -> None:
        a12 = self.mapper.hole_center("upper", 12, "A")
        e12 = self.mapper.hole_center("upper", 12, "E")
        self.assertEqual(self.mapper.get_node(*a12), "TERMINAL_UPPER_12")
        self.assertEqual(self.mapper.get_node(*e12), "TERMINAL_UPPER_12")

    def test_opposite_banks_are_isolated(self) -> None:
        a12 = self.mapper.hole_center("upper", 12, "A")
        f12 = self.mapper.hole_center("lower", 12, "F")
        self.assertEqual(self.mapper.get_node(*a12), "TERMINAL_UPPER_12")
        self.assertEqual(self.mapper.get_node(*f12), "TERMINAL_LOWER_12")

    def test_neighboring_columns_are_isolated(self) -> None:
        a12 = self.mapper.hole_center("upper", 12, "A")
        a13 = self.mapper.hole_center("upper", 13, "A")
        self.assertNotEqual(self.mapper.get_node(*a12), self.mapper.get_node(*a13))

    def test_hole_location_preserves_row_label(self) -> None:
        d20 = self.mapper.hole_center("upper", 20, "D")
        hole = self.mapper.locate_hole(*d20)
        self.assertIsNotNone(hole)
        assert hole is not None
        self.assertEqual((hole.bank, hole.column, hole.row_label), ("upper", 20, "D"))

    def test_points_between_holes_and_in_centre_channel_are_rejected(self) -> None:
        upper_e = self.mapper.hole_center("upper", 12, "E")
        lower_f = self.mapper.hole_center("lower", 12, "F")
        centre_y = (upper_e[1] + lower_f[1]) / 2
        self.assertIsNone(self.mapper.get_node(upper_e[0], centre_y))
        self.assertIsNone(self.mapper.get_node(10, 10))

    def test_small_offset_is_accepted_but_half_pitch_is_not(self) -> None:
        first = self.mapper.hole_center("upper", 12, "A")
        second = self.mapper.hole_center("upper", 13, "A")
        pitch = second[0] - first[0]
        self.assertEqual(
            self.mapper.get_node(first[0] + pitch * 0.2, first[1]),
            "TERMINAL_UPPER_12",
        )
        self.assertIsNone(self.mapper.get_node(first[0] + pitch * 0.5, first[1]))

    def test_non_finite_coordinates_are_rejected(self) -> None:
        self.assertIsNone(self.mapper.get_node(float("nan"), 100))
        self.assertIsNone(self.mapper.get_node(100, float("inf")))


if __name__ == "__main__":
    unittest.main()
