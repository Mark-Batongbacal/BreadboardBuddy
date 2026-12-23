"""Normalize a 180-degree-rotated breadboard image to logical board orientation."""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np

Region = tuple[int, int, int, int]


def rotate_region_180(
    region: Region,
    image_width: int,
    image_height: int,
) -> Region:
    """Transform an image rectangle through a 180-degree image rotation."""
    x0, y0, x1, y1 = map(int, region)
    if not (0 <= x0 <= x1 <= image_width and 0 <= y0 <= y1 <= image_height):
        raise ValueError("Region must be a valid rectangle inside the source image.")
    return (
        image_width - x1,
        image_height - y1,
        image_width - x0,
        image_height - y0,
    )


def normalize_board_orientation(
    image: np.ndarray,
    regions: Mapping[str, Region],
    *,
    rotate_180: bool = False,
) -> tuple[np.ndarray, dict[str, Region]]:
    """Return an image and bank ROIs in the canonical board orientation.

    A 180-degree rotation swaps the physical upper/lower terminal banks as
    well as reversing their row and column directions. The ROI names are
    therefore swapped while each rectangle is transformed into the rotated
    image coordinate frame.
    """
    if image is None or image.size == 0 or image.ndim < 2:
        raise ValueError("Input image must be a non-empty image array.")
    if not {"upper", "lower"}.issubset(regions):
        raise ValueError("Both 'upper' and 'lower' terminal-bank regions are required.")

    if not rotate_180:
        return image, {
            "upper": tuple(map(int, regions["upper"])),
            "lower": tuple(map(int, regions["lower"])),
        }

    height, width = image.shape[:2]
    normalized_regions = {
        "upper": rotate_region_180(regions["lower"], width, height),
        "lower": rotate_region_180(regions["upper"], width, height),
    }
    return cv2.rotate(image, cv2.ROTATE_180), normalized_regions
