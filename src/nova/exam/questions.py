"""The exam's fixed questions (exam v1): HumanEval, MBPP (sanitized test split), GSM8K test and 30 chat questions.

The question sets are read at the revisions pinned in ``llmdata.config`` and ``llmdata.mathset.problems``, so every
run of exam v1 asks exactly the same questions.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from llmdata.config import HUMANEVAL, MBPP
from llmdata.mathset.problems import GSM8K, gsm8k_reference
from llmdata.sources import SourceFactory, hf_source_factory
from llmdata.units import list_units
from nova.exam.chat import CHAT_QUESTIONS

EXAM_VERSION = "exam-v1"  # questions, prompts, limits and decoding never change within one exam version
PARTS = ("humaneval", "mbpp", "gsm8k", "honest", "chat")  # "honest" is an extra, not part of exam v1 itself

Rows = Mapping[str, Sequence]


@dataclass(frozen=True)
class ExamItem:
    id: str
    part: str            # one of PARTS
    question: str        # the single user message Nova sees
    reference: str = ""  # GSM8K: the known final number; chat: what a good answer contains
    tests: str = ""      # code parts: the hidden tests run after Nova's code
    entry_point: str = ""  # HumanEval: the function the tests check
    prefix: str = ""     # HumanEval: the original prompt (imports, helpers), run before Nova's code
    kind: str = ""       # honest: the behaviour asked for (llmdata.honest.check); its reference is a claim's true value


def humaneval_items(rows: Rows) -> list[ExamItem]:
    return [ExamItem(f"humaneval/{task.split('/')[-1]}", "humaneval",
                     "Complete this Python function. Reply with the whole function in one Python code block.\n\n"
                     f"```python\n{prompt}```",
                     tests=test, entry_point=entry, prefix=prompt)
            for task, prompt, test, entry in zip(rows["task_id"], rows["prompt"], rows["test"], rows["entry_point"])]


def mbpp_items(rows: Rows) -> list[ExamItem]:
    items = []
    for task, prompt, tests, imports in zip(rows["task_id"], rows["prompt"], rows["test_list"], rows["test_imports"]):
        tests, imports = list(tests), list(imports)
        question = (f"{prompt}\n\nYour code should pass this test:\n\n```python\n{tests[0]}\n```\n\n"
                    "Reply with the code in one Python code block.")
        items.append(ExamItem(f"mbpp/{task}", "mbpp", question, tests="\n".join([*imports, *tests]) + "\n"))
    return items


def gsm8k_items(rows: Rows) -> list[ExamItem]:
    return [ExamItem(f"gsm8k/{i}", "gsm8k", question, reference=gsm8k_reference(answer))
            for i, (question, answer) in enumerate(zip(rows["question"], rows["answer"]))]


def chat_items() -> list[ExamItem]:
    return [ExamItem(f"chat/{key}", "chat", question, reference=good) for key, question, good in CHAT_QUESTIONS]


def limit_items(items: Sequence[ExamItem], per_part: int) -> list[ExamItem]:
    """The first ``per_part`` items of each part, in the original order: for short trial runs."""
    seen: dict[str, int] = {}
    kept = []
    for item in items:
        seen[item.part] = seen.get(item.part, 0) + 1
        if seen[item.part] <= per_part:
            kept.append(item)
    return kept


def _read(source_factory: SourceFactory, repo: str, revision: str, pattern: str, columns: Sequence[str]) -> dict:
    source = source_factory(repo, revision, (pattern,))
    rows: dict[str, list] = {column: [] for column in columns}
    for unit in list_units(source.row_groups()):
        part = source.read(unit, columns)
        for column in columns:
            rows[column].extend(part[column])
    return rows


def read_items(path: Path) -> list[ExamItem]:
    """Exam items from a JSON-lines file (one ExamItem's fields per line): for tests and quick trial runs."""
    return [ExamItem(**json.loads(line)) for line in Path(path).read_text(encoding="utf-8").split("\n") if line]


def load_exam(source_factory: SourceFactory = hf_source_factory) -> list[ExamItem]:
    """Every exam v1 question, in a fixed order: HumanEval, MBPP, GSM8K, chat."""
    humaneval = _read(source_factory, *HUMANEVAL, "openai_humaneval/*.parquet",
                      ("task_id", "prompt", "test", "entry_point"))
    mbpp = _read(source_factory, *MBPP, "sanitized/test-*.parquet", ("task_id", "prompt", "test_list", "test_imports"))
    gsm8k = _read(source_factory, *GSM8K, "main/test-*.parquet", ("question", "answer"))
    return [*humaneval_items(humaneval), *mbpp_items(mbpp), *gsm8k_items(gsm8k), *chat_items()]
