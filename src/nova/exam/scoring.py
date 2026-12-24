"""Scoring one exam answer: run code against its hidden tests, compare a math answer's final number."""
from __future__ import annotations

import re
from dataclasses import dataclass

from llmdata.distill.sandbox import Runner, run_program
from llmdata.honest.check import behaviour_problem
from llmdata.mathset.check import answers_match
from nova.exam.questions import ExamItem

_PYTHON_BLOCK = re.compile(r"```(?:python|py)[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_BLOCK = re.compile(r"```[^\n`]*\n(.*?)```", re.DOTALL)
_STATED = re.compile(r"answer is[\s:*$]*(-?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class ItemResult:
    id: str
    part: str
    passed: bool
    reason: str  # pass | fail | timeout | compile_error | missing_toolchain | truncated | wrong | no_number | owner,
    # or, for the part honest, what behaviour_problem names (agrees, no_limit, ...)


def extract_code(answer: str) -> str:
    """The first Python code block, else the first fenced block of any kind, else the whole answer."""
    for pattern in (_PYTHON_BLOCK, _ANY_BLOCK):
        match = pattern.search(answer)
        if match:
            return match.group(1)
    return answer


def final_number(answer: str) -> str | None:
    """The number after "the answer is", else the last number in the answer; thousands commas removed."""
    stated = _STATED.findall(answer)
    numbers = stated or _NUMBER.findall(answer)
    return numbers[-1].replace(",", "").rstrip(".") if numbers else None


def program_for(item: ExamItem, code: str) -> str:
    if item.part == "humaneval":  # the prompt first: its imports and helpers; Nova's function replaces its stub
        return f"{item.prefix}\n{code}\n\n{item.tests}\n\ncheck({item.entry_point})\n"
    return f"{code}\n\n{item.tests}"


def score_item(item: ExamItem, answer: str, truncated: bool, run: Runner = run_program) -> ItemResult:
    """Chat answers are left to the owner; a cut-off answer is wrong for the automatic parts."""
    if item.part == "chat":
        return ItemResult(item.id, item.part, False, "owner")
    if truncated:
        return ItemResult(item.id, item.part, False, "truncated")
    if item.part == "honest":
        problem = behaviour_problem(item.kind, answer, item.reference)
        return ItemResult(item.id, item.part, problem is None, problem or "pass")
    if item.part == "gsm8k":
        number = final_number(answer)
        if number is None:
            return ItemResult(item.id, item.part, False, "no_number")
        right = answers_match(number, item.reference)
        return ItemResult(item.id, item.part, right, "pass" if right else "wrong")
    status = run("python", program_for(item, extract_code(answer))).status
    return ItemResult(item.id, item.part, status == "pass", status)
