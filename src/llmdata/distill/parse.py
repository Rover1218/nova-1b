"""Pull the tagged parts and code blocks out of teacher output, and compare code across texts."""
from __future__ import annotations

import re
import textwrap
from collections.abc import Sequence

_FENCE = re.compile(r"^```[^\n`]*\n(.*?)^```[ \t]*$", re.DOTALL | re.MULTILINE)
_FENCE_LINE = re.compile(r"^\s*```[\w+#.-]*\s*$")
THINKING = ("<think>", "</think>")


def extract_tags(text: str, required: Sequence[str], optional: Sequence[str] = ()) -> dict[str, str] | None:
    """Each required tag opened exactly once and non-empty, each optional tag at most once; None otherwise.

    A section ends at its closing tag or, when the teacher forgot that, at the next opening tag of the answer's
    own tags (other tags, such as HTML ``<code>`` in a Markdown document, are just text).
    """
    if any(marker in text for marker in THINKING):
        return None
    tags = (*required, *optional)
    opened = {tag: [match.end() for match in re.finditer(f"<{re.escape(tag)}>", text)] for tag in tags}
    if any(len(starts) > 1 for starts in opened.values()):
        return None
    boundaries = sorted(start - len(tag) - 2 for tag in tags for start in opened[tag])
    found: dict[str, str] = {}
    for tag in tags:
        if not opened[tag]:
            continue
        start = opened[tag][0]
        close = text.find(f"</{tag}>", start)
        later = [boundary for boundary in boundaries if boundary >= start]
        ends = [end for end in (close, later[0] if later else -1) if end >= 0]
        found[tag] = text[start:min(ends, default=len(text))].strip()
    if any(not found.get(tag) for tag in required):
        return None
    return found


def code_blocks(text: str) -> list[str]:
    return [block.rstrip("\n") for block in _FENCE.findall(text)]


def single_code_block(text: str) -> str | None:
    blocks = code_blocks(text)
    return blocks[0] if len(blocks) == 1 else None


def as_code(text: str) -> str:
    """The code inside a single fenced block, or otherwise the text without stray fence lines (dedented)."""
    block = single_code_block(text)
    if block is not None:
        return block
    unfenced = "\n".join(line for line in text.splitlines() if not _FENCE_LINE.match(line))
    return textwrap.dedent(unfenced.strip("\n")).rstrip()


def has_unclosed_fence(text: str) -> bool:
    return sum(1 for line in text.splitlines() if line.lstrip().startswith("```")) % 2 == 1


def close_fence(text: str) -> str:
    """``text`` with a final unclosed code fence closed (the teacher often drops it along with a closing tag)."""
    return f"{text.rstrip()}\n```" if has_unclosed_fence(text) else text


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _shape(lines: Sequence[str]) -> list[tuple[int, str]]:
    """(indentation relative to the least-indented line, trimmed text) for each line."""
    base = min(_indent(line) for line in lines)
    return [(_indent(line) - base, line.strip()) for line in lines]


def _find_block(program: str, code: str) -> tuple[int, int, str] | None:
    """(first line, last line, indentation) of the contiguous non-blank lines of ``program`` that have the same
    text and relative indentation as the non-blank lines of ``code``; None if there are none."""
    wanted_lines = [line for line in code.splitlines() if line.strip()]
    if not wanted_lines:
        return None
    wanted = _shape(wanted_lines)
    numbered = [(i, line) for i, line in enumerate(program.splitlines()) if line.strip()]
    for start in range(len(numbered) - len(wanted) + 1):
        window = numbered[start:start + len(wanted)]
        if _shape([line for _, line in window]) == wanted:
            prefix_line = min((line for _, line in window), key=_indent)
            return window[0][0], window[-1][0], prefix_line[:_indent(prefix_line)]
    return None


def contains_code(program: str, code: str) -> bool:
    """True when ``code`` appears in ``program`` as one contiguous block of the same shape (blank lines and a
    uniform extra indentation are allowed; inserted, removed or re-indented lines are not)."""
    return _find_block(program, code) is not None
