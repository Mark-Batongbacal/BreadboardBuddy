"""Logical electrical topology for common solderless breadboards.

The standard 830-point profile models 63 numbered columns, two isolated
five-row terminal banks, and four 50-hole power rails. Power-rail split
points are configurable because some boards split their rails and others do
not. Verify rail continuity on the physical board before relying on it.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TerminalBank:
    """A set of five-hole terminal columns that are connected per column."""

    key: str
    rows: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.key or self.key != self.key.lower():
            raise ValueError("Terminal bank keys must be non-empty lowercase names.")
        if not self.rows or len(set(self.rows)) != len(self.rows):
            raise ValueError("A terminal bank must have unique row labels.")
        if any(len(label) != 1 or not label.isalpha() for label in self.rows):
            raise ValueError("Terminal row labels must be single letters.")


@dataclass(frozen=True)
class PowerRail:
    """One physical power rail, optionally split after selected hole numbers.

    break_after=(25,) means holes 1–25 and 26–50 are electrically separate.
    An empty tuple means the entire rail is treated as continuous.
    """

    side: str
    polarity: str
    hole_count: int = 50
    break_after: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.side not in {"top", "bottom"}:
            raise ValueError("Power rail side must be 'top' or 'bottom'.")
        if self.polarity not in {"positive", "negative"}:
            raise ValueError("Power rail polarity must be 'positive' or 'negative'.")
        if self.hole_count < 1:
            raise ValueError("Power rails must contain at least one hole.")
        if tuple(sorted(set(self.break_after))) != self.break_after:
            raise ValueError("Rail break positions must be unique and sorted.")
        if any(point < 1 or point >= self.hole_count for point in self.break_after):
            raise ValueError("Each rail break must be between hole 1 and the last hole.")

    def node_for_hole(self, hole_number: int) -> str:
        """Return the electrical node for a 1-based hole on this rail."""
        if not 1 <= hole_number <= self.hole_count:
            raise ValueError(f"Power-rail hole must be between 1 and {self.hole_count}.")
        base = f"POWER_{self.side.upper()}_{self.polarity.upper()}"
        if not self.break_after:
            return base
        segment = 1 + sum(hole_number > point for point in self.break_after)
        return f"{base}_SEGMENT_{segment}"


@dataclass(frozen=True)
class BoardProfile:
    """Electrical layout and naming rules for a breadboard."""

    name: str
    columns: int
    terminal_banks: tuple[TerminalBank, ...]
    power_rails: tuple[PowerRail, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Board profile name cannot be empty.")
        if self.columns < 1:
            raise ValueError("Board must have at least one terminal column.")
        bank_keys = [bank.key for bank in self.terminal_banks]
        if len(bank_keys) != len(set(bank_keys)):
            raise ValueError("Terminal bank keys must be unique.")
        rail_keys = [(rail.side, rail.polarity) for rail in self.power_rails]
        if len(rail_keys) != len(set(rail_keys)):
            raise ValueError("Power rail definitions must be unique.")

    @property
    def terminal_point_count(self) -> int:
        return self.columns * sum(len(bank.rows) for bank in self.terminal_banks)

    @property
    def power_point_count(self) -> int:
        return sum(rail.hole_count for rail in self.power_rails)

    @property
    def point_count(self) -> int:
        return self.terminal_point_count + self.power_point_count

    def bank(self, key: str) -> TerminalBank:
        normalized = key.lower()
        for bank in self.terminal_banks:
            if bank.key == normalized:
                return bank
        raise KeyError(f"Unknown terminal bank: {key!r}")

    def node_for_terminal(self, bank: str, column: int) -> str:
        """Return the shared node for a terminal-bank column (1-based)."""
        if not 1 <= column <= self.columns:
            raise ValueError(f"Column must be between 1 and {self.columns}.")
        selected = self.bank(bank)
        return f"TERMINAL_{selected.key.upper()}_{column}"

    def node_for_power_rail(self, side: str, polarity: str, hole_number: int) -> str:
        """Return the node for a configured power-rail hole (1-based)."""
        for rail in self.power_rails:
            if rail.side == side.lower() and rail.polarity == polarity.lower():
                return rail.node_for_hole(hole_number)
        raise KeyError(f"Unknown power rail: {side!r} / {polarity!r}")

    @classmethod
    def standard_830(cls, rail_breaks: tuple[int, ...] = ()) -> "BoardProfile":
        """Create an 830-point profile.

        rail_breaks applies the same optional electrical split to each of the
        four power rails. For example, (25,) splits each rail in half. The
        default is continuous rails; check the physical board with a
        continuity meter and pass the appropriate break configuration.
        """
        rails = tuple(
            PowerRail(side, polarity, hole_count=50, break_after=rail_breaks)
            for side in ("top", "bottom")
            for polarity in ("positive", "negative")
        )
        return cls(
            name="standard_830",
            columns=63,
            terminal_banks=(
                TerminalBank("upper", tuple("ABCDE")),
                TerminalBank("lower", tuple("FGHIJ")),
            ),
            power_rails=rails,
        )


STANDARD_830 = BoardProfile.standard_830()
