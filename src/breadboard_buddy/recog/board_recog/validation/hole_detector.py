"""OpenCV detector for high-contrast breadboard terminal apertures.

This is a traditional image-processing baseline, not a trained model. It
searches broad terminal-bank regions for dark features and filters them by
size, elongation, contour compactness, and local contrast. Optional
diagnostics explain why each contour was rejected and retain intermediate
images for focused debugging.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import MutableMapping, Any, Mapping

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


def _center_ring_contrast(gray: np.ndarray, x: float, y: float, radius: float) -> float:
    """Return ring brightness minus centre brightness, preserving its polarity.

    Positive values indicate a darker centre; negative values indicate a
    brighter centre inside a darker ring.
    """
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


def _contour_ring_contrast(
    gray: np.ndarray,
    roi: np.ndarray,
    contour: np.ndarray,
    bx: int,
    by: int,
    width: int,
    height: int,
    center_x: float,
    center_y: float,
    radius: float,
) -> float:
    """Return ring brightness minus foreground-contour brightness.

    Used as a fallback when a bright metallic contact in the hole centre
    cancels out the dark rim inside the inner disc of _center_ring_contrast.
    """
    contour_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(contour_mask, [contour - [bx, by]], -1, 1, -1)
    fg_pixels = roi[by : by + height, bx : bx + width][contour_mask == 1]
    if fg_pixels.size == 0:
        return 0.0

    outer_radius = max(max(1.5, radius * 0.45) + 1.0, radius * 1.35)
    x0 = max(0, int(np.floor(center_x - outer_radius - 1)))
    x1 = min(gray.shape[1], int(np.ceil(center_x + outer_radius + 2)))
    y0 = max(0, int(np.floor(center_y - outer_radius - 1)))
    y1 = min(gray.shape[0], int(np.ceil(center_y + outer_radius + 2)))
    yy, xx = np.ogrid[y0:y1, x0:x1]
    distance_squared = (xx - center_x) ** 2 + (yy - center_y) ** 2
    ring = gray[y0:y1, x0:x1][
        (distance_squared >= (radius * 0.8) ** 2)
        & (distance_squared <= outer_radius**2)
    ]
    if ring.size == 0:
        return 0.0
    return float(np.mean(ring) - np.mean(fg_pixels))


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
    max_elongation: float = 3.0,
    min_contrast: float = 3.0,
    blackhat_kernel: int = 13,
    diagnostics: MutableMapping[str, Any] | None = None,
    debug_images: MutableMapping[str, dict[str, np.ndarray]] | None = None,
) -> list[HoleCandidate]:
    """Detect compact, high-contrast terminal candidates inside supplied ROIs.

    regions maps bank names to image rectangles (x0, y0, x1, y1). The
    max_elongation limit accepts narrow rectangular contacts while excluding
    very line-like contours. Image processing does not use predicted per-hole
    centres; the ROIs only constrain the search to the terminal strips.

    When diagnostics is supplied, it is populated with threshold values,
    contour counts, rejection counts, and contour bounding boxes/metrics.
    When debug_images is supplied, the grayscale ROI, black-hat image and
    binary threshold mask are retained for inspection. Both are optional and
    do not change the normal candidate-return API.
    """
    gray = _to_gray(image)
    if blackhat_kernel < 3 or blackhat_kernel % 2 == 0:
        raise ValueError("blackhat_kernel must be an odd integer of at least 3.")
    if min_diameter <= 0 or max_diameter <= min_diameter:
        raise ValueError("Hole diameter limits are invalid.")
    if not 0 <= min_circularity <= 1:
        raise ValueError("min_circularity must be between 0 and 1.")
    if max_elongation < 1.0:
        raise ValueError("max_elongation must be at least 1.0.")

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

        bank_report: dict[str, Any] = {
            "roi": [x0, y0, x1, y1],
            "otsu_threshold": None,
            "threshold_used": None,
            "max_elongation": float(max_elongation),
            "contour_count": 0,
            "filter_rejections": {
                "area": 0,
                "dimensions": 0,
                "aspect_ratio": 0,
                "perimeter": 0,
                "circularity": 0,
                "zero_moments": 0,
                "contrast": 0,
                "duplicates": 0,
            },
            "accepted_before_deduplication": 0,
            "accepted_after_deduplication": 0,
            "contours": [],
        }

        if x1 <= x0 or y1 <= y0:
            bank_report["skipped"] = "ROI is empty after clipping to image bounds."
            if diagnostics is not None:
                diagnostics[bank] = bank_report
            continue

        roi = gray[y0:y1, x0:x1]
        # Black-hat morphology highlights small dark features/rims on a brighter board.
        blackhat = cv2.morphologyEx(roi, cv2.MORPH_BLACKHAT, kernel)
        otsu_threshold, _ = cv2.threshold(
            blackhat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )
        threshold = max(8.0, float(otsu_threshold))
        _, mask = cv2.threshold(blackhat, threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        bank_report["otsu_threshold"] = float(otsu_threshold)
        bank_report["threshold_used"] = float(threshold)
        bank_report["contour_count"] = len(contours)
        if debug_images is not None:
            debug_images[bank] = {
                "gray": roi.copy(),
                "blackhat": blackhat.copy(),
                "mask": mask.copy(),
            }

        bank_candidates: list[tuple[HoleCandidate, dict[str, Any]]] = []
        for contour_index, contour in enumerate(contours):
            area = float(cv2.contourArea(contour))
            bx, by, width, height = cv2.boundingRect(contour)
            absolute_box = [x0 + bx, y0 + by, width, height]
            center_x = x0 + bx + width / 2.0
            center_y = y0 + by + height / 2.0
            perimeter = float(cv2.arcLength(contour, True))
            circularity: float | None = None
            contrast: float | None = None
            radius: float | None = None
            rejection: str | None = None

            if area < 5.0 or area > 180.0:
                rejection = "area"
            elif (
                width < min_diameter
                or height < min_diameter
                or width > max_diameter
                or height > max_diameter
            ):
                rejection = "dimensions"
            else:
                elongation = max(width, height) / min(width, height)
                if elongation > max_elongation:
                    rejection = "aspect_ratio"
                elif perimeter <= 0:
                    rejection = "perimeter"
                else:
                    circularity = float(4.0 * np.pi * area / (perimeter * perimeter))
                    effective_circularity = circularity
                    if circularity < min_circularity:
                        # A bright metallic contact can break a hole's dark rim into
                        # a C/U-shape whose inner+outer boundary halves area and
                        # doubles perimeter. Accept compact convex hulls.
                        hull = cv2.convexHull(contour)
                        hull_area = float(cv2.contourArea(hull))
                        hull_perimeter = float(cv2.arcLength(hull, True))
                        hull_circularity = (
                            float(4.0 * np.pi * hull_area / (hull_perimeter * hull_perimeter))
                            if hull_perimeter > 0
                            else 0.0
                        )
                        solidity = area / hull_area if hull_area > 0 else 0.0
                        if hull_circularity < max(0.55, min_circularity) or solidity < 0.42:
                            rejection = "circularity"
                        else:
                            effective_circularity = hull_circularity

                    if rejection is None:
                        moments = cv2.moments(contour)
                        if moments["m00"] == 0:
                            rejection = "zero_moments"
                        else:
                            center_x = x0 + moments["m10"] / moments["m00"]
                            center_y = y0 + moments["m01"] / moments["m00"]
                            radius = 0.25 * (width + height)
                            contrast = _center_ring_contrast(
                                gray, center_x, center_y, radius
                            )
                            # Breadboard contacts can have either a dark centre or
                            # a reflective centre inside a dark aperture. Keep the
                            # contrast magnitude gate but do not assume one polarity.
                            if abs(contrast) < min_contrast:
                                fallback_contrast = _contour_ring_contrast(
                                    gray, roi, contour, bx, by, width, height,
                                    center_x, center_y, radius,
                                )
                                if abs(fallback_contrast) < min_contrast:
                                    rejection = "contrast"
                                else:
                                    contrast = fallback_contrast

            contour_report: dict[str, Any] = {
                "contour_index": contour_index,
                "bbox": absolute_box,
                "center": [float(center_x), float(center_y)],
                "area": area,
                "perimeter": perimeter,
                "circularity": circularity,
                "contrast": contrast,
                "rejection": rejection,
            }
            bank_report["contours"].append(contour_report)

            if rejection is not None:
                bank_report["filter_rejections"][rejection] += 1
                continue

            assert radius is not None
            assert circularity is not None
            assert contrast is not None
            candidate = HoleCandidate(
                x=float(center_x),
                y=float(center_y),
                radius=float(radius),
                area=area,
                circularity=effective_circularity,
                contrast=contrast,
                bank=bank,
            )
            bank_candidates.append((candidate, contour_report))

        bank_report["accepted_before_deduplication"] = len(bank_candidates)

        # Suppress duplicate contours created around the same dark feature.
        ranked = sorted(
            bank_candidates,
            key=lambda item: (
                item[0].circularity,
                abs(item[0].contrast),
                item[0].area,
            ),
            reverse=True,
        )
        kept: list[HoleCandidate] = []
        for candidate, contour_report in ranked:
            duplicate = any(
                np.hypot(candidate.x - other.x, candidate.y - other.y) <= 2.5
                for other in kept
            )
            if duplicate:
                bank_report["filter_rejections"]["duplicates"] += 1
                contour_report["rejection"] = "duplicates"
            else:
                kept.append(candidate)
                detected.append(candidate)

        bank_report["accepted_after_deduplication"] = len(kept)
        if diagnostics is not None:
            diagnostics[bank] = bank_report

    return sorted(detected, key=lambda item: (item.bank, item.y, item.x))
