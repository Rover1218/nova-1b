"""In-memory stand-ins for Hugging Face Parquet sources, shared by the test suite."""
from __future__ import annotations

from collections.abc import Callable, Sequence

from llmdata.units import Unit

# Two distinctive HumanEval lines (each at least 40 characters once stripped).
BENCH_TEXT = (
    "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
    '    """ Check if in given list of numbers, are any two numbers closer to each other than\n'
)


class FakeSource:
    """Rows held in memory, split into row groups of ``group_size`` rows per file."""

    def __init__(self, files: dict[str, list[dict]], group_size: int = 2) -> None:
        self._groups = {
            path: [rows[i:i + group_size] for i in range(0, len(rows), group_size)]
            for path, rows in files.items()
        }
        self.reads: list[Unit] = []

    def row_groups(self) -> dict[str, int]:
        return {path: len(groups) for path, groups in self._groups.items()}

    def read(self, unit: Unit, columns: Sequence[str]) -> dict[str, list]:
        self.reads.append(unit)
        group = self._groups[unit.path][unit.row_group]
        return {column: [row.get(column) for row in group] for column in columns}


def factory_for(sources: dict) -> Callable[[str, str, tuple[str, ...]], FakeSource]:
    """Factory that looks a source up by ``(repo, patterns)`` first, then by ``repo`` alone."""

    def factory(repo: str, revision: str, patterns: tuple[str, ...]) -> FakeSource:
        return sources.get((repo, patterns)) or sources[repo]

    return factory


def generic_rows(n: int = 40) -> list[dict]:
    """Rows that satisfy every column any pipeline stage asks for; all lines stay under 40 characters."""
    return [
        {
            "text": (
                f"doc {i}: def f{i}(x): return x + {i}\n"
                "hello world from the sample text\n"
                "the quick brown fox jumps over\n"
            ),
            "license_type": "permissive",
            "messages": [
                {"role": "user", "content": f"Question {i}?"},
                {"role": "assistant", "content": f"Answer {i}."},
            ],
            "input": f"Task {i}",
            "output": f"Solution {i}",
            "instruction": f"Do {i}",
            "average_test_score": 1.0,
            "prompt": "short prompt",
            "canonical_solution": "short",
            "code": "short",
        }
        for i in range(n)
    ]


def generic_factory(repo: str, revision: str, patterns: tuple[str, ...]) -> FakeSource:
    """Any repo: one file of 40 generic rows (20 row groups), enough for every val_units setting."""
    return FakeSource({"part-0.parquet": generic_rows()})
