import unittest

from breadboard_buddy.recog.board_recog import BoardProfile, STANDARD_830


class BoardProfileTests(unittest.TestCase):
    def test_standard_board_has_830_points(self) -> None:
        profile = BoardProfile.standard_830()
        self.assertEqual(profile.terminal_point_count, 630)
        self.assertEqual(profile.power_point_count, 200)
        self.assertEqual(profile.point_count, 830)

    def test_terminal_rows_in_one_column_share_a_node(self) -> None:
        profile = STANDARD_830
        self.assertEqual(profile.node_for_terminal("upper", 12), "TERMINAL_UPPER_12")
        self.assertEqual(profile.node_for_terminal("lower", 12), "TERMINAL_LOWER_12")
        self.assertNotEqual(
            profile.node_for_terminal("upper", 12),
            profile.node_for_terminal("lower", 12),
        )

    def test_power_rail_breaks_are_configurable(self) -> None:
        profile = BoardProfile.standard_830(rail_breaks=(25,))
        self.assertEqual(
            profile.node_for_power_rail("top", "positive", 25),
            "POWER_TOP_POSITIVE_SEGMENT_1",
        )
        self.assertEqual(
            profile.node_for_power_rail("top", "positive", 26),
            "POWER_TOP_POSITIVE_SEGMENT_2",
        )


if __name__ == "__main__":
    unittest.main()
