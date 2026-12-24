"""Problem files: GSM8K (stage 1) and DeepMind-generator problems (stage 2), one JSON object per line.

The notebook and llm-sft-math read them from the private Kaggle dataset llm-math-problems.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

GSM8K = ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866")  # MIT; questions written by people
PROBLEM_FILES = {"gsm8k": "gsm8k-train.jsonl", "deepmind": "deepmind.jsonl"}  # stage order
GSM8K_TEST_FILE = "gsm8k-test.jsonl"  # questions only: what llm-sft-math must keep out of the training data
PROBLEMS_DATASET = "llm-math-problems"


@dataclass(frozen=True)
class Problem:
    id: str
    source: str
    question: str
    answer: str


def gsm8k_reference(answer_text: str) -> str:
    """GSM8K's final answer: the text after the last ``####``, without thousands commas."""
    return answer_text.rpartition("####")[2].strip().replace(",", "")


def gsm8k_problems(rows: Iterable[dict], split: str) -> list[Problem]:
    return [Problem(f"gsm8k-{split}-{i:05d}", "gsm8k", row["question"], gsm8k_reference(row["answer"]))
            for i, row in enumerate(rows)]


def write_problems(path: Path, problems: Sequence[Problem]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(asdict(p), ensure_ascii=False) + "\n" for p in problems),
                          encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    """One JSON object per line. Splits on newlines only: GSM8K questions contain U+2028, which ``splitlines``
    also treats as a line break (found 2026-11-02 in the real train file)."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def read_problems(path: Path) -> list[Problem]:
    return [Problem(**row) for row in read_jsonl(path)]


def load_problem_sets(folder: Path) -> dict[str, list[Problem]]:
    """Each stage's problems, in stage order; GSM8K is required, the stage-2 file only when it exists."""
    folder = Path(folder)
    if not (folder / PROBLEM_FILES["gsm8k"]).is_file():
        raise FileNotFoundError(f"{folder / PROBLEM_FILES['gsm8k']} is missing; make it with `math-problems`")
    return {key: read_problems(folder / name) for key, name in PROBLEM_FILES.items() if (folder / name).is_file()}


def dataset_metadata(username: str, slug: str, title: str) -> dict:
    """``dataset-metadata.json`` for a private Kaggle dataset of the math set."""
    return {"title": title, "id": f"{username}/{slug}", "licenses": [{"name": "other"}]}
