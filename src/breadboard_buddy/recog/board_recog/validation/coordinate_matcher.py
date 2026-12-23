"""One-to-one association between image-detected holes and predicted grid cells."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..node_mapper import NodeMapper
from .hole_detector import HoleCandidate


@dataclass(frozen=True)
class ExpectedHole:
    bank: str
    row: str
    column: int
    x: float
    y: float
    node_id: str


@dataclass(frozen=True)
class HoleMatch:
    expected: ExpectedHole
    detected: HoleCandidate
    error_px: float


@dataclass(frozen=True)
class MatchReport:
    expected: tuple[ExpectedHole, ...]
    matches: tuple[HoleMatch, ...]
    missed: tuple[ExpectedHole, ...]
    extra: tuple[HoleCandidate, ...]


def build_expected_holes(mapper: NodeMapper) -> tuple[ExpectedHole, ...]:
    """Create logical terminal-hole locations from the current calibration."""
    expected: list[ExpectedHole] = []
    for bank in ("upper", "lower"):
        row_labels = mapper.profile.bank(bank).rows
        for row_index, row_label in enumerate(row_labels):
            for column in range(1, mapper.profile.columns + 1):
                x, y = mapper.hole_center(bank, column, row_index)
                expected.append(
                    ExpectedHole(
                        bank=bank,
                        row=row_label,
                        column=column,
                        x=x,
                        y=y,
                        node_id=mapper.profile.node_for_terminal(bank, column),
                    )
                )
    return tuple(expected)


def match_hole_candidates(
    mapper: NodeMapper,
    candidates: Sequence[HoleCandidate],
    *,
    max_distance_px: float = 8.0,
) -> MatchReport:
    """Greedily match candidates to expected holes with one-to-one assignment.

    Candidate detection is image-driven. The predicted grid is used only here
    to associate detected blobs with logical rows/columns and calculate error.
    Each detected contour and each expected hole can be used at most once.
    """
    if max_distance_px <= 0:
        raise ValueError("max_distance_px must be positive.")

    expected = build_expected_holes(mapper)
    pair_distances: list[tuple[float, int, int]] = []
    candidates_by_bank: dict[str, list[tuple[int, HoleCandidate]]] = {
        "upper": [],
        "lower": [],
    }
    for candidate_index, candidate in enumerate(candidates):
        if candidate.bank in candidates_by_bank:
            candidates_by_bank[candidate.bank].append((candidate_index, candidate))

    for expected_index, hole in enumerate(expected):
        for candidate_index, candidate in candidates_by_bank.get(hole.bank, []):
            distance = float(np.hypot(hole.x - candidate.x, hole.y - candidate.y))
            if distance <= max_distance_px:
                pair_distances.append((distance, expected_index, candidate_index))

    pair_distances.sort(key=lambda item: item[0])
    used_expected: set[int] = set()
    used_candidates: set[int] = set()
    matches: list[HoleMatch] = []
    for distance, expected_index, candidate_index in pair_distances:
        if expected_index in used_expected or candidate_index in used_candidates:
            continue
        used_expected.add(expected_index)
        used_candidates.add(candidate_index)
        matches.append(
            HoleMatch(expected[expected_index], candidates[candidate_index], distance)
        )

    matches.sort(key=lambda item: (item.expected.bank, item.expected.row, item.expected.column))
    missed = tuple(hole for index, hole in enumerate(expected) if index not in used_expected)
    extra = tuple(
        candidate for index, candidate in enumerate(candidates) if index not in used_candidates
    )
    return MatchReport(expected, tuple(matches), missed, extra)
