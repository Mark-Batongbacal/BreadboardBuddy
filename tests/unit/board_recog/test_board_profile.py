import unittest

from breadboard_buddy.recog.board_recog.board_profile import BoardProfile


class BoardProfileTests(unittest.TestCase):
    def test_standard_830_point_count(self) -> None:
        profile = BoardProfile.standard_830()
        self.assertEqual(profile.terminal_point_count, 630)
        self.assertEqual(profile.power_point_count, 200)
        self.assertEqual(profile.point_count, 830)

    def test_terminal_rows_share_one_node_per_column(self) -> None:
        profile = BoardProfile.standard_830()
        self.assertEqual(profile.node_for_terminal("upper", 12), "TERMINAL_UPPER_12")
        self.assertEqual(profile.node_for_terminal("lower", 12), "TERMINAL_LOWER_12")
        self.assertNotEqual(
            profile.node_for_terminal("upper", 12),
            profile.node_for_terminal("lower", 12),
        )
        self.assertNotEqual(
            profile.node_for_terminal("upper", 12),
            profile.node_for_terminal("upper", 13),
        )

    def test_power_rail_splits_are_configurable(self) -> None:
        continuous = BoardProfile.standard_830()
        self.assertEqual(
            continuous.node_for_power_rail("top", "positive", 1),
            continuous.node_for_power_rail("top", "positive", 50),
        )

        split = BoardProfile.standard_830(rail_breaks=(25,))
        self.assertEqual(
            split.node_for_power_rail("top", "positive", 25),
            "POWER_TOP_POSITIVE_SEGMENT_1",
        )
        self.assertEqual(
            split.node_for_power_rail("top", "positive", 26),
            "POWER_TOP_POSITIVE_SEGMENT_2",
        )

    def test_invalid_column_is_rejected(self) -> None:
        profile = BoardProfile.standard_830()
        with self.assertRaises(ValueError):
            profile.node_for_terminal("upper", 64)


if __name__ == "__main__":
    unittest.main()
