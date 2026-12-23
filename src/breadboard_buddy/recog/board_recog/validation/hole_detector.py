"""OpenCV detector for dark, approximately circular breadboard terminal holes.

This is a traditional image-processing baseline, not a trained model. It
searches broad terminal-bank regions for dark blobs and filters by geometry
and local contrast. Candidate-to-grid association happens in coordinate_matcher.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import cv2
import numpy as np


@dataclass(frozen=True)
class HoleCandidate:
    """An image-derived candidate that may correspond to a terminal hole."""

    x: float
    y: float
    radius: float
    area: float
    circularity: float
    contrast: float
    bank: str


def _dark_center_contrast(gray: np.ndarray, x: float, y: float, radius: float) -> float:
    """Return surrounding-ring brightness minus centre brightness."""
    inner_radius = max(1.5, radius * 0.45)
    outer_radius = max(inner_radius + 1.0, radius * 1.35)
    x0 = max(0, int(np.floor(x - outer_radius - 1)))
    x1 = min(gray.shape[1], int(np.ceil(x + outer_radius + 2)))
    y0 = max(0, int(np.floor(y - outer_radius - 1)))
    y1 = min(gray.shape[0], int(np.ceil(y + outer_radius + 2)))

    patch = gray[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    distance_squared = (xx - x) ** 2 + (yy - y) ** 2
    inner = patch[distance_squared <= inner_radius**2]
    ring = patch[
        (distance_squared >= (radius * 0.8) ** 2)
        & (distance_squared <= outer_radius**2)
    ]
    if inner.size == 0 or ring.size == 0:
        return 0.0
    return float(np.mean(ring) - np.mean(inner))


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")
    if image.ndim == 2:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError("Expected a grayscale, BGR, or BGRA image.")


def detect_hole_candidates(
    image: np.ndarray,
    regions: Mapping[str, tuple[int, int, int, int]],
    *,
    min_diameter: float = 3.0,
    max_diameter: float = 14.0,
    min_circularity: float = 0.30,
    min_contrast: float = 3.0,
    blackhat_kernel: int = 13,
) -> list[HoleCandidate]:
    """Detect dark circular candidates inside supplied terminal-bank ROIs.

    regions maps bank names to image rectangles (x0, y0, x1, y1).
    Image processing does not use predicted per-hole centres; the ROIs only
    constrain the search to the terminal strips and exclude unrelated board
    markings elsewhere in the image.
    """
    gray = _to_gray(image)
    if blackhat_kernel < 3 or blackhat_kernel % 2 == 0:
        raise ValueError("blackhat_kernel must be an odd integer of at least 3.")
    if min_diameter <= 0 or max_diameter <= min_diameter:
        raise ValueError("Hole diameter limits are invalid.")
    if not 0 <= min_circularity <= 1:
        raise ValueError("min_circularity must be between 0 and 1.")

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (blackhat_kernel, blackhat_kernel)
    )
    detected: list[HoleCandidate] = []

    for bank, region in regions.items():
        x0, y0, x1, y1 = map(int, region)
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(gray.shape[1], x1)
        y1 = min(gray.shape[0], y1)
        if x1 <= x0 or y1 <= y0:
            continue

        roi = gray[y0:y1, x0:x1]
        # Black-hat morphology highlights small dark features on a brighter board.
        blackhat = cv2.morphologyEx(roi, cv2.MORPH_BLACKHAT, kernel)
        otsu_threshold, _ = cv2.threshold(
            blackhat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )
        threshold = max(8.0, float(otsu_threshold))
        _, mask = cv2.threshold(blackhat, threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < 5.0 or area > 180.0:
                continue
            _, _, width, height = cv2.boundingRect(contour)
            if (
                width < min_diameter
                or height < min_diameter
                or width > max_diameter
                or height > max_diameter
            ):
                continue
            aspect_ratio = width / max(height, 1)
            if not 0.55 <= aspect_ratio <= 1.8:
                continue

            perimeter = float(cv2.arcLength(contour, True))
            if perimeter <= 0:
                continue
            circularity = float(4.0 * np.pi * area / (perimeter * perimeter))
            if circularity < min_circularity:
                continue

            moments = cv2.moments(contour)
            if moments["m00"] == 0:
                continue
            center_x = x0 + moments["m10"] / moments["m00"]
            center_y = y0 + moments["m01"] / moments["m00"]
            radius = 0.25 * (width + height)
            contrast = _dark_center_contrast(gray, center_x, center_y, radius)
            if contrast < min_contrast:
                continue

            detected.append(
                HoleCandidate(
                    x=float(center_x),
                    y=float(center_y),
                    radius=float(radius),
                    area=area,
                    circularity=circularity,
                    contrast=contrast,
                    bank=bank,
                )
            )

    # Suppress duplicate contours created around the same dark feature.
    deduplicated: list[HoleCandidate] = []
    ranked = sorted(
        detected,
        key=lambda item: (item.circularity, item.contrast, item.area),
        reverse=True,
    )
    for candidate in ranked:
        duplicate = any(
            candidate.bank == kept.bank
            and np.hypot(candidate.x - kept.x, candidate.y - kept.y) <= 2.5
            for kept in deduplicated
        )
        if not duplicate:
            deduplicated.append(candidate)

    return sorted(deduplicated, key=lambda item: (item.bank, item.y, item.x))
