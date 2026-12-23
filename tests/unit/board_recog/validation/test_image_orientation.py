import unittest

import numpy as np

from breadboard_buddy.recog.board_recog.validation.image_orientation import (
    normalize_board_orientation,
    rotate_region_180,
)


class ImageOrientationTests(unittest.TestCase):
    def test_rotates_image_and_swaps_terminal_bank_regions(self) -> None:
        image = np.arange(100 * 200, dtype=np.uint32).reshape(100, 200)
        source_regions = {
            "upper": (10, 10, 90, 40),
            "lower": (20, 60, 180, 95),
        }

        normalized, regions = normalize_board_orientation(
            image,
            source_regions,
            rotate_180=True,
        )

        self.assertEqual(normalized.shape, image.shape)
        self.assertEqual(normalized[99, 199], image[0, 0])
        self.assertEqual(
            regions["upper"],
            rotate_region_180(source_regions["lower"], 200, 100),
        )
        self.assertEqual(
            regions["lower"],
            rotate_region_180(source_regions["upper"], 200, 100),
        )
        self.assertEqual(regions["upper"], (20, 5, 180, 40))
        self.assertEqual(regions["lower"], (110, 60, 190, 90))

    def test_preserves_image_and_regions_without_rotation(self) -> None:
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        regions = {
            "upper": (0, 10, 200, 40),
            "lower": (0, 60, 200, 90),
        }

        normalized, normalized_regions = normalize_board_orientation(
            image,
            regions,
        )

        self.assertIs(normalized, image)
        self.assertEqual(normalized_regions, regions)

    def test_rejects_region_outside_image(self) -> None:
        with self.assertRaises(ValueError):
            rotate_region_180((-1, 0, 10, 10), 200, 100)


if __name__ == "__main__":
    unittest.main()
