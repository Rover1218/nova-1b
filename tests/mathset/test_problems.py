from __future__ import annotations

import json
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from llmdata.cli import main
from llmdata.mathset.problems import (GSM8K_TEST_FILE, PROBLEM_FILES, Problem, gsm8k_problems, gsm8k_reference,
                                      load_problem_sets, read_problems, write_problems)
from llmdata.mathset.stage2 import STAGE2_MODULES, stage2_problems
from llmdata.sources import local_source_factory


def test_gsm8k_reference_is_the_number_after_the_hashes():
    assert gsm8k_reference("She pays 500 + 500 = <<500+500=1000>>1000.\n#### 1,000") == "1000"
    assert gsm8k_reference("x\n#### -3 ") == "-3"


def test_gsm8k_problems_are_numbered_by_split():
    rows = [{"question": "Q one?", "answer": "a\n#### 5"}, {"question": "Q two?", "answer": "b\n#### 7"}]
    assert gsm8k_problems(rows, "train") == [Problem("gsm8k-train-00000", "gsm8k", "Q one?", "5"),
                                            Problem("gsm8k-train-00001", "gsm8k", "Q two?", "7")]


def test_problems_round_trip_through_jsonl(tmp_path):
    problems = [Problem("dm-numbers__gcd-00000", "deepmind", "Calculate the gcd of 4 and 6.", "2")]
    write_problems(tmp_path / "p.jsonl", problems)
    assert read_problems(tmp_path / "p.jsonl") == problems


def test_load_problem_sets_needs_gsm8k_and_takes_deepmind_if_present(tmp_path):
    with pytest.raises(FileNotFoundError, match="gsm8k-train.jsonl"):
        load_problem_sets(tmp_path)
    write_problems(tmp_path / PROBLEM_FILES["gsm8k"], [Problem("gsm8k-train-00000", "gsm8k", "Q?", "1")])
    assert set(load_problem_sets(tmp_path)) == {"gsm8k"}
    write_problems(tmp_path / PROBLEM_FILES["deepmind"], [Problem("dm-x-00000", "deepmind", "Q2?", "2")])
    assert set(load_problem_sets(tmp_path)) == {"gsm8k", "deepmind"}


def test_stage2_takes_every_module_in_turn_and_skips_lists_and_repeats():
    calls: dict[str, int] = {}

    def make(module):
        calls[module] = calls.get(module, 0) + 1
        n = calls[module]
        if module == "numbers__lcm" and n == 1:
            return "Sort 3, 1, 2.", "1, 2, 3"  # a list answer: not a single number
        if module == "numbers__gcd":
            return f"What is gcd(4, 6) #{1 if n == 2 else n}?", "2"  # the second call repeats the first question
        return f"{module} q{n}?", str(n)

    problems = stage2_problems(make, count=18)
    assert len(problems) == 18 and len({p.question for p in problems}) == 18
    assert [p.id for p in problems[:2]] == ["dm-algebra__linear_1d-00000", "dm-algebra__linear_2d-00000"]
    assert {p.source for p in problems} == {"deepmind"}
    assert all("Sort" not in p.question for p in problems)
    assert sorted({p.id.rsplit("-", 1)[0][3:] for p in problems}) == sorted(STAGE2_MODULES)


def test_stage2_gives_up_on_a_module_that_never_makes_a_number():
    with pytest.raises(RuntimeError, match="algebra__linear_1d"):
        stage2_problems(lambda module: ("Sort 1, 2.", "1, 2"), count=9)


def test_stage2_imports_the_generator_only_when_used():
    code = "import sys, llmdata.mathset.stage2; print('mathematics_dataset' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "False"


def test_math_problems_writes_gsm8k_files_and_the_dataset_metadata(tmp_path):
    hub = tmp_path / "hub"
    (hub / "main").mkdir(parents=True)
    for split, rows in (("train", [("Q1?", "a\n#### 1,200")]), ("test", [("T1?", "b\n#### 3")])):
        pq.write_table(pa.table({"question": [q for q, _ in rows], "answer": [a for _, a in rows]}),
                       hub / "main" / f"{split}-00000-of-00001.parquet")
    out = tmp_path / "out"
    assert main(["math-problems", "--out", str(out), "--username", "someone"], local_source_factory(hub)) == 0
    assert read_problems(out / PROBLEM_FILES["gsm8k"]) == [Problem("gsm8k-train-00000", "gsm8k", "Q1?", "1200")]
    assert [json.loads(line)["question"] for line in (out / GSM8K_TEST_FILE).read_text().splitlines()] == ["T1?"]
    meta = json.loads((out / "dataset-metadata.json").read_text())
    assert meta["id"] == "someone/llm-math-problems" and meta["licenses"] == [{"name": "other"}]


def test_a_question_with_a_unicode_line_separator_survives_the_round_trip(tmp_path):
    problems = [Problem("gsm8k-train-00000", "gsm8k", "First part second part?", "3")]
    write_problems(tmp_path / "p.jsonl", problems)
    assert read_problems(tmp_path / "p.jsonl") == problems
