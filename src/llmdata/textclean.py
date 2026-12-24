"""Benchmark decontamination: drop documents that reproduce HumanEval or MBPP lines."""
from __future__ import annotations

from collections.abc import Iterable

from llmdata.config import BENCHMARKS, BenchmarkSpec
from llmdata.sources import SourceFactory
from llmdata.units import list_units

MIN_LINE_CHARS = 40
MIN_MATCHED_LINES = 2


def benchmark_lines(texts: Iterable[str]) -> frozenset[str]:
    """Distinctive benchmark lines: every line of at least 40 characters after stripping."""
    return frozenset(
        stripped
        for text in texts
        for stripped in (line.strip() for line in text.splitlines())
        if len(stripped) >= MIN_LINE_CHARS
    )


def is_contaminated(text: str, lines: frozenset[str]) -> bool:
    """True when ``text`` contains at least two distinct benchmark lines."""
    if not lines:
        return False
    matched: set[str] = set()
    for line in text.splitlines():
        stripped = line.strip()
        if len(stripped) >= MIN_LINE_CHARS and stripped in lines:
            matched.add(stripped)
            if len(matched) >= MIN_MATCHED_LINES:
                return True
    return False


def load_benchmark_lines(factory: SourceFactory,
                         benchmarks: tuple[BenchmarkSpec, ...] = BENCHMARKS) -> frozenset[str]:
    """Download the benchmark problems (a few hundred KB) and build the match set."""
    texts: list[str] = []
    for bench in benchmarks:
        source = factory(bench.repo, bench.revision, bench.patterns)
        for unit in list_units(source.row_groups()):
            rows = source.read(unit, bench.columns)
            for column in bench.columns:
                texts.extend(value for value in rows[column] if value)
    return benchmark_lines(texts)
