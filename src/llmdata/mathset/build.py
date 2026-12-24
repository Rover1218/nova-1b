"""The Kaggle job llm-sft-math: check every attempt again, keep the good solutions, write the chat dataset sft-math.

Checking again here means a bug in the Colab notebook cannot let a wrong answer into Nova's training data.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from tokenizers import Tokenizer

from llmdata.config import MATH_DISTILL
from llmdata.mathset.check import drop_reason, final_solution, split_output
from llmdata.mathset.problems import GSM8K_TEST_FILE, read_jsonl
from llmdata.tok import encode_plain

MAX_SOLUTION_TOKENS = 800  # Nova tokens: a worked solution, not an essay
NEAR_DUPLICATE_SOLUTION = 0.7  # word-3-gram Jaccard against a kept solution of the same problem
CONTAMINATION_WORDS = 13  # a question sharing this many consecutive words with a GSM8K test question is dropped
NO_CHAR_LIMIT = 10**9  # the token limit replaces the notebook's character stand-in
_WORDS = re.compile(r"[a-z0-9]+")


def read_attempts(raw_dir: Path) -> list[dict]:
    """Every attempt in the complete shards (``*.jsonl``); half-written ``*.partial`` files are ignored."""
    return [row for path in sorted(Path(raw_dir).glob("*.jsonl")) for row in read_jsonl(path)]


def _windows(text: str, n: int) -> set[tuple[str, ...]]:
    words = _WORDS.findall(text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def _select(attempts: Sequence[dict], tokenizer: Tokenizer,
            test_questions: Sequence[str]) -> tuple[list[tuple[dict, dict]], Counter]:
    """(attempt, chat row) for each kept solution, and the drop counts per reason."""
    test_windows = set().union(*(_windows(q, CONTAMINATION_WORDS) for q in test_questions))
    kept_grams: dict[str, list[set]] = {}
    kept, dropped = [], Counter()
    for a in attempts:
        reason = drop_reason(a["output"], a["reference"], max_chars=NO_CHAR_LIMIT,
                             finish_reason=a.get("finish_reason", ""))
        if reason is None:
            solution = final_solution(split_output(a["output"])[1], a["reference"])
            grams = _windows(solution, 3)
            if len(encode_plain(tokenizer, [solution])[0]) > MAX_SOLUTION_TOKENS:
                reason = "too_many_tokens"
            elif _windows(a["question"], CONTAMINATION_WORDS) & test_windows:
                reason = "contaminated"
            elif any(_jaccard(grams, other) >= NEAR_DUPLICATE_SOLUTION
                     for other in kept_grams.get(a["problem_id"], [])):
                reason = "near_duplicate"
        if reason is not None:
            dropped[reason] += 1
            continue
        kept_grams.setdefault(a["problem_id"], []).append(grams)
        kept.append((a, {"messages": [{"role": "user", "content": a["question"]},
                                      {"role": "assistant", "content": solution}]}))
    return kept, dropped


def select_solutions(attempts: Sequence[dict], tokenizer: Tokenizer,
                     test_questions: Sequence[str]) -> tuple[list[dict], Counter]:
    """The kept solutions as chat rows (the question as the user turn), and the drop counts per reason."""
    kept, dropped = _select(attempts, tokenizer, test_questions)
    return [row for _, row in kept], dropped


def build_math(raw_dir: Path, problems_dir: Path, out_dir: Path, tokenizer: Tokenizer,
               contamination: frozenset[str]) -> dict:
    """Write ``out_dir`` (the chat dataset sft-math), plus ``math-verified/`` and ``math-report.json`` next to it."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from llmdata.sft import SftContext, build_sft
    from llmdata.sources import local_source_factory

    out_dir = Path(out_dir)
    test_file = Path(problems_dir) / GSM8K_TEST_FILE
    if not test_file.is_file():  # without it, GSM8K test questions could slip into training unnoticed
        raise FileNotFoundError(f"{test_file} is missing; it is part of the dataset llm-math-problems")
    attempts = read_attempts(raw_dir)
    kept, dropped = _select(attempts, tokenizer, [row["question"] for row in read_jsonl(test_file)])
    attempts_by, kept_by = Counter(a["source"] for a in attempts), Counter(a["source"] for a, _ in kept)
    report = {"attempts": len(attempts), "kept": len(kept), "dropped": dict(dropped),
              "by_source": {s: {"attempts": attempts_by[s], "kept": kept_by[s]} for s in sorted(attempts_by)}}
    report_path = out_dir.parent / "math-report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if not kept:
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise ValueError(f"no solution was kept out of {len(attempts)} attempts; {report_path} shows why")
    verified = out_dir.parent / "math-verified"
    if verified.exists() and any(verified.iterdir()):
        raise FileExistsError(f"{verified} is not empty; use a fresh output folder")
    verified.mkdir(parents=True, exist_ok=True)
    rows = [{**row, "problem_id": a["problem_id"]} for a, row in kept]  # MATH_DISTILL splits by problem
    pq.write_table(pa.Table.from_pylist(rows), verified / "verified-00000.parquet")
    ctx = SftContext(tokenizer=tokenizer, contamination=contamination, source_factory=local_source_factory(verified))
    stats = build_sft((MATH_DISTILL,), ctx, out_dir, "", "", include_identity=False)
    report.update(train_conversations=stats["train_conversations"], val_conversations=stats["val_conversations"])
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    return report
