from __future__ import annotations

from llmdata.config import BenchmarkSpec
from llmdata.textclean import benchmark_lines, is_contaminated, load_benchmark_lines
from tests.fakes import BENCH_TEXT, FakeSource, factory_for

SIGNATURE = "def has_close_elements(numbers: List[float], threshold: float) -> bool:"


def test_benchmark_lines_keep_only_long_stripped_lines():
    lines = benchmark_lines([BENCH_TEXT + "    for idx, elem in enumerate(numbers):\n"])
    assert SIGNATURE in lines
    assert all(len(line) >= 40 and line == line.strip() for line in lines)
    assert "for idx, elem in enumerate(numbers):" not in lines


def test_copied_solution_is_contaminated_even_with_tabs():
    lines = benchmark_lines([BENCH_TEXT])
    doc = "# my utils\nfrom typing import List\n\n" + BENCH_TEXT.replace("    ", "\t") + "\treturn False\n"
    assert is_contaminated(doc, lines)


def test_single_shared_line_is_not_enough():
    lines = benchmark_lines([BENCH_TEXT])
    assert not is_contaminated(f"{SIGNATURE}\n    return False\n", lines)


def test_repeating_one_line_does_not_count_twice():
    lines = benchmark_lines([BENCH_TEXT])
    assert not is_contaminated(f"{SIGNATURE}\n{SIGNATURE}\n", lines)


def test_empty_benchmark_set_never_flags():
    assert not is_contaminated(BENCH_TEXT, frozenset())


def test_load_benchmark_lines_reads_every_configured_column():
    bench = (BenchmarkSpec("bench/one", "rev", ("x/*.parquet",), ("prompt", "solution")),)
    source = FakeSource({"x/a.parquet": [
        {"prompt": "p" * 45, "solution": "s" * 50},
        {"prompt": None, "solution": "short"},
    ]})
    assert load_benchmark_lines(factory_for({"bench/one": source}), bench) == frozenset({"p" * 45, "s" * 50})
