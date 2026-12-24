"""Deterministic assignment of Parquet row groups ("units") to validation and training."""
from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class Unit:
    """One Parquet row group: the smallest piece of a source we read."""

    path: str
    row_group: int


def list_units(row_groups: Mapping[str, int]) -> list[Unit]:
    return [Unit(path, index) for path in sorted(row_groups) for index in range(row_groups[path])]


def shuffled(units: Sequence[Unit], seed: int) -> list[Unit]:
    order = list(units)
    random.Random(seed).shuffle(order)
    return order


def split_units(units: Sequence[Unit], val_units: int, seed: int) -> tuple[list[Unit], list[Unit]]:
    """Shuffle with ``seed``; the first ``val_units`` become validation, the rest training."""
    if val_units < 0:
        raise ValueError("val_units must not be negative")
    if val_units >= len(units):
        raise ValueError(f"need more than {val_units} row groups for validation, found {len(units)}")
    order = shuffled(units, seed)
    return order[:val_units], order[val_units:]


def select_parity(units: Sequence[Unit], parity: int | None) -> list[Unit]:
    """All units (None), or every other unit starting at index ``parity`` (0 or 1)."""
    if parity is None:
        return list(units)
    if parity not in (0, 1):
        raise ValueError(f"parity must be 0, 1 or None, got {parity!r}")
    return list(units[parity::2])
