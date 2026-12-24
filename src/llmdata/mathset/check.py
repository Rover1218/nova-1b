"""Checking DeepSeek's answers: the solution after the thinking, its one boxed answer, and the filters.

Standard library only: the Colab notebook and the stage-2 problem maker import this without heavy packages.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from fractions import Fraction

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."  # DeepSeek's recommended wording
THINK_END = "</think>"
MAX_SOLUTION_CHARS = 4_000  # a cheap stand-in for the 800-token limit that llm-sft-math applies with Nova's tokenizer
MIN_REPEATED_LINE = 20  # a line at least this long, seen REPEATS times, marks a looping answer
REPEATS = 3
MIN_STEP_WORDS = 4  # fewer words of working than this is a bare answer, which would teach Nova to guess

_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_IDENTITY = re.compile(r"\b(deepseek|qwen|alibaba|tongyi|openai|chatgpt|gpt-?\d|claude|anthropic|gemini)\b",
                       re.IGNORECASE)
_UNITS = re.compile(r"\\(?:text|mathrm|textbf|mbox)\{[^{}]*\}")
_FRAC = re.compile(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}")
_THOUSANDS = re.compile(r"(?<=\d)(?:,|\\,| )(?=\d{3}(?!\d))")  # 1,000 / 1\,000 / 1 000
_SPLIT_DIGITS = re.compile(r"\d(?:\s|\\,)+\d")  # "16 and 20" with the word removed: two numbers, not one
_HEADING = re.compile(r"[\s#*_>.\-]*final answer[\s*_:.\-]*", re.IGNORECASE)
_DELIMITERS = re.compile(r"\\\[|\\\]|\\\(|\\\)|\$+")


def user_prompt(question: str) -> str:
    return f"{question.strip()}\n{INSTRUCTION}"


def split_output(output: str) -> tuple[str, str] | None:
    """(thinking, solution) at the last ``</think>``; None when the model never finished thinking."""
    thinking, sep, solution = output.rpartition(THINK_END)
    return (thinking, solution) if sep else None


def _box_spans(text: str) -> list[tuple[int, int, str]]:
    """(start, end, contents) of every ``\\boxed{...}``, nested braces kept whole; an unclosed box ends the scan."""
    spans, start = [], 0
    while (at := text.find("\\boxed{", start)) >= 0:
        depth, i = 1, at + len("\\boxed{")
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth:
            break  # an unclosed box: nothing after it can be trusted
        spans.append((at, i, text[at + len("\\boxed{"):i - 1]))
        start = i
    return spans


def boxed_answers(text: str) -> list[str]:
    """The contents of every ``\\boxed{...}``, nested braces kept whole."""
    return [contents for _, _, contents in _box_spans(text)]


def _replace_boxes(text: str, keep: bool) -> str:
    """Every ``\\boxed{X}`` replaced by ``X`` (``keep``) or removed."""
    out, start = [], 0
    for at, end, contents in _box_spans(text):
        out += [text[start:at], contents if keep else ""]
        start = end
    return "".join(out) + text[start:]


def normalize_number(text: str) -> Fraction | None:
    """A written answer as an exact number ("$1,000", "16.0", "\\frac{2}{7}", "18 \\text{ dollars}"), or None."""
    value = _UNITS.sub("", text).replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    value = _FRAC.sub(r"(\1)/(\2)", value.replace("\\left", "").replace("\\right", ""))
    value = _THOUSANDS.sub("", value)
    if _SPLIT_DIGITS.search(value):
        return None
    value = value.replace(" ", "").replace("\\,", "").rstrip(".")
    match = re.fullmatch(r"(-?)\(?(-?\d+(?:\.\d+)?)\)?(?:/\(?(-?\d+(?:\.\d+)?)\)?)?", value)
    if match is None:
        return None
    numerator, denominator = Fraction(match.group(2)), Fraction(match.group(3) or 1)
    if denominator == 0:
        return None
    return -numerator / denominator if match.group(1) else numerator / denominator


def answers_match(predicted: str, reference: str) -> bool:
    got, want = normalize_number(predicted), normalize_number(reference)
    return got is not None and got == want


def _repetitive(text: str) -> bool:
    lines = Counter(line.strip() for line in text.splitlines() if len(line.strip()) >= MIN_REPEATED_LINE)
    return any(count >= REPEATS for count in lines.values())


def _is_heading(line: str) -> bool:
    """A "Final Answer" heading line, which may also hold the boxed answer and math delimiters, but nothing else."""
    return _HEADING.fullmatch(_DELIMITERS.sub("", _replace_boxes(line, keep=False))) is not None


def _is_bare_answer(lines: Sequence[str], answer: str) -> bool:
    content = re.sub(r"[\s.,:;]", "", _DELIMITERS.sub("", "".join(lines)))
    return bool(content) and (content == answer.replace(" ", "") or answers_match(content, answer))


def _drop_trailing_answer(lines: list[str], answer: str) -> list[str]:
    """Without a last line, or a last ``\\[ \\]`` / ``$$`` block, that only repeats the answer."""
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    if lines and lines[-1].strip() in ("\\]", "$$"):
        opening = "\\[" if lines[-1].strip() == "\\]" else "$$"
        starts = [i for i in range(len(lines) - 1) if lines[i].strip() == opening]
        if starts and _is_bare_answer(lines[starts[-1] + 1:-1], answer):
            return lines[:starts[-1]]
        return lines
    return lines[:-1] if lines and _is_bare_answer(lines[-1:], answer) else lines


def _solution_body(solution: str, answer: str) -> str:
    """The working: cut at a real "Final Answer" heading, boxes replaced by their contents in place (so lines and
    ``\\[ \\]`` blocks stay whole), and a closing line or block that only repeats the answer removed."""
    lines = solution.strip().splitlines()
    headings = [i for i, line in enumerate(lines) if _is_heading(line)]
    if headings:
        lines = lines[:headings[-1]]
    return "\n".join(_drop_trailing_answer(_replace_boxes("\n".join(lines), keep=True).split("\n"), answer)).strip()


def final_solution(solution: str, answer: str) -> str:
    """The working followed by a plain "The answer is N." line; any other LaTeX stays as written."""
    body = _solution_body(solution, answer)
    return f"{body}\n\nThe answer is {answer}." if body else f"The answer is {answer}."


def drop_reason(output: str, reference: str, max_chars: int = MAX_SOLUTION_CHARS,
                finish_reason: str = "") -> str | None:
    """Why an attempt is not kept (checked in this order), or None when it is. ``finish_reason`` "length" means
    vLLM stopped the answer at the token limit: it is dropped even if its box came before the cut."""
    if finish_reason == "length":
        return "cut_off"
    parts = split_output(output)
    if parts is None:
        return "no_think_end"
    solution = parts[1]
    boxes = boxed_answers(solution)
    if len(boxes) != 1:
        return "boxed_count"
    if not answers_match(boxes[0], reference):
        return "wrong"
    if _CJK.search(solution):
        return "cjk"
    if _IDENTITY.search(solution):
        return "identity"
    if _repetitive(solution):
        return "repetitive"
    if len(solution) > max_chars:
        return "too_long"
    if len(re.findall(r"\w+", _solution_body(solution, reference))) < MIN_STEP_WORDS:
        return "no_steps"
    return None


def kept_solution(output: str, reference: str, finish_reason: str = "") -> str | None:
    """The text Nova learns from, or None when the attempt is dropped."""
    if drop_reason(output, reference, finish_reason=finish_reason) is not None:
        return None
    return final_solution(split_output(output)[1], reference)
