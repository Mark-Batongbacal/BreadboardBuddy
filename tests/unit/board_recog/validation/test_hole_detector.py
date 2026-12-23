import unittest

import cv2
import numpy as np

from breadboard_buddy.recog.board_recog.validation.hole_detector import (
    detect_hole_candidates,
)


class HoleDetectorTests(unittest.TestCase):
    def test_detects_synthetic_terminal_holes_in_both_banks(self) -> None:
        image = np.full((853, 1280, 3), 245, dtype=np.uint8)
        regions = {
            "upper": (70, 300, 1230, 400),
            "lower": (70, 420, 1230, 520),
        }
        diagnostics = {}
        debug_images = {}

        for bank, first_row_y in (("upper", 310), ("lower", 430)):
            for row in range(5):
                for column_index in range(63):
                    x = 1218 - column_index * (1136 / 62)
                    y = first_row_y + row * 20
                    cv2.circle(
                        image,
                        (round(x), round(y)),
                        4,
                        (20, 20, 20),
                        -1,
                        cv2.LINE_AA,
                    )

        candidates = detect_hole_candidates(
            image,
            regions,
            diagnostics=diagnostics,
            debug_images=debug_images,
        )
        self.assertEqual(len(candidates), 630)
        self.assertEqual(sum(item.bank == "upper" for item in candidates), 315)
        self.assertEqual(sum(item.bank == "lower" for item in candidates), 315)

        for bank in ("upper", "lower"):
            report = diagnostics[bank]
            self.assertEqual(report["accepted_after_deduplication"], 315)
            self.assertGreaterEqual(report["contour_count"], 315)
            self.assertIn("otsu_threshold", report)
            self.assertIn("filter_rejections", report)
            self.assertIn("contours", report)
            self.assertEqual(
                debug_images[bank]["blackhat"].shape,
                debug_images[bank]["mask"].shape,
            )

    def test_ignores_long_horizontal_line_and_keeps_round_hole(self) -> None:
        image = np.full((150, 400, 3), 245, dtype=np.uint8)
        cv2.line(image, (20, 70), (380, 70), (20, 20, 20), 2)
        cv2.circle(image, (100, 100), 4, (20, 20, 20), -1)
        candidates = detect_hole_candidates(image, {"upper": (0, 0, 400, 150)})
        self.assertEqual(len(candidates), 1)
        self.assertAlmostEqual(candidates[0].x, 100, delta=1)
        self.assertAlmostEqual(candidates[0].y, 100, delta=1)

    def test_accepts_bright_center_inside_dark_terminal_rim(self) -> None:
        image = np.full((150, 200, 3), 245, dtype=np.uint8)
        center = (100, 100)

        # A reflective contact can make the centre brighter than its dark rim.
        cv2.circle(image, center, 4, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(image, center, 2, (230, 230, 230), -1, cv2.LINE_AA)

        diagnostics = {}
        candidates = detect_hole_candidates(
            image,
            {"upper": (0, 0, 200, 150)},
            diagnostics=diagnostics,
        )

        self.assertEqual(len(candidates), 1)
        self.assertAlmostEqual(candidates[0].x, 100, delta=1)
        self.assertAlmostEqual(candidates[0].y, 100, delta=1)
        self.assertLess(candidates[0].contrast, -3.0)
        self.assertEqual(diagnostics["upper"]["filter_rejections"]["contrast"], 0)

    def test_accepts_elongated_terminal_contacts_in_both_directions(self) -> None:
        image = np.full((150, 240, 3), 245, dtype=np.uint8)
        cv2.ellipse(
            image, (75, 75), (2, 5), 0, 0, 360,
            (20, 20, 20), -1, cv2.LINE_AA,
        )
        cv2.ellipse(
            image, (165, 75), (2, 5), 90, 0, 360,
            (20, 20, 20), -1, cv2.LINE_AA,
        )

        diagnostics = {}
        candidates = detect_hole_candidates(
            image,
            {"upper": (0, 0, 240, 150)},
            diagnostics=diagnostics,
        )

        self.assertEqual(len(candidates), 2)
        self.assertEqual(diagnostics["upper"]["filter_rejections"]["aspect_ratio"], 0)
        self.assertEqual(
            diagnostics["upper"]["max_elongation"],
            3.0,
        )
        candidate_centres = sorted((round(item.x), round(item.y)) for item in candidates)
        self.assertEqual(candidate_centres, [(75, 75), (165, 75)])

    def test_accepts_broken_ring_hole_from_metallic_contact(self) -> None:
        image = np.full((60, 60, 3), 135, dtype=np.uint8)
        # Draw a dark square/round aperture with a bright metallic contact
        # breaking the bottom rim (C/U-shape), like H25/I25 in real photos.
        cv2.rectangle(image, (26, 26), (33, 34), (10, 10, 10), -1)
        cv2.rectangle(image, (28, 29), (31, 34), (210, 210, 210), -1)

        diagnostics = {}
        candidates = detect_hole_candidates(
            image,
            {"upper": (0, 0, 60, 60)},
            diagnostics=diagnostics,
        )

        self.assertEqual(len(candidates), 1)
        self.assertEqual(diagnostics["upper"]["filter_rejections"]["circularity"], 0)

    def test_accepts_hole_when_bright_center_cancels_center_ring_mean(self) -> None:
        image = np.full((60, 60, 3), 120, dtype=np.uint8)
        # Dark aperture (1) with a bright metallic contact (240) in the centre
        # whose mean with the dark rim matches the 120 background.
        cv2.rectangle(image, (26, 26), (33, 33), (1, 1, 1), -1)
        cv2.rectangle(image, (28, 28), (31, 31), (240, 240, 240), -1)

        diagnostics = {}
        candidates = detect_hole_candidates(
            image,
            {"upper": (0, 0, 60, 60)},
            diagnostics=diagnostics,
        )

        self.assertEqual(len(candidates), 1)
        self.assertEqual(diagnostics["upper"]["filter_rejections"]["contrast"], 0)

    def test_rejects_thin_jagged_l_shape_noise(self) -> None:
        image = np.full((60, 60, 3), 240, dtype=np.uint8)
        # Thin 2px L-shape within max_diameter has low raw circularity and low solidity.
        image[20:32, 20:22] = (20, 20, 20)
        image[30:32, 20:32] = (20, 20, 20)

        diagnostics = {}
        candidates = detect_hole_candidates(
            image,
            {"upper": (0, 0, 60, 60)},
            diagnostics=diagnostics,
        )

        self.assertEqual(len(candidates), 0)
        self.assertGreaterEqual(
            diagnostics["upper"]["filter_rejections"]["circularity"], 1
        )

    def test_rejects_invalid_max_elongation(self) -> None:
        image = np.full((30, 30), 255, dtype=np.uint8)
        with self.assertRaises(ValueError):
            detect_hole_candidates(
                image,
                {"upper": (0, 0, 30, 30)},
                max_elongation=0.9,
            )

    def test_rejects_invalid_even_kernel_size(self) -> None:
        image = np.full((30, 30), 255, dtype=np.uint8)
        with self.assertRaises(ValueError):
            detect_hole_candidates(
                image,
                {"upper": (0, 0, 30, 30)},
                blackhat_kernel=4,
            )


if __name__ == "__main__":
    unittest.main()
