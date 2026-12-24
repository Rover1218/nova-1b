from __future__ import annotations

from llmdata.distill.parse import (as_code, code_blocks, contains_code, extract_tags, has_unclosed_fence,
                                   single_code_block)

FENCE = "`" * 3


def test_extract_tags_requires_each_tag_once_and_non_empty():
    text = "<task>Do it</task>\n<solution>Done</solution>"
    assert extract_tags(text, ("task", "solution")) == {"task": "Do it", "solution": "Done"}
    assert extract_tags(text, ("task", "tests")) is None
    assert extract_tags("<task>a</task><task>b</task><solution>x</solution>", ("task", "solution")) is None
    assert extract_tags("<task>  </task><solution>x</solution>", ("task", "solution")) is None
    assert extract_tags("<task>a</task>", ("task",), optional=("note",)) == {"task": "a"}


def test_thinking_text_rejects_the_output():
    assert extract_tags("<think>hmm</think><task>a</task>", ("task",)) is None


def test_code_blocks():
    text = f"Intro\n{FENCE}python\nx = 1\n{FENCE}\nmore\n{FENCE}\ny = 2\n{FENCE}"
    assert code_blocks(text) == ["x = 1", "y = 2"]
    assert single_code_block(text) is None
    assert single_code_block(f"{FENCE}go\nfunc f() {{}}\n{FENCE}") == "func f() {}"
    assert as_code(f"{FENCE}c\nint x;\n{FENCE}") == "int x;" and as_code("  int y;\n") == "int y;"


def test_unclosed_fences_are_detected():
    assert has_unclosed_fence(f"{FENCE}python\nx = 1")
    assert not has_unclosed_fence(f"{FENCE}python\nx = 1\n{FENCE}")


def test_contains_code_matches_trimmed_lines_in_order():
    program = "import sys\n\ndef add(a, b):\n    return a + b\n\nassert add(1, 1) == 2\n"
    assert contains_code(program, "def add(a, b):\n    return a + b")
    assert not contains_code(program, "def add(a, b):\n    return a - b")
    assert not contains_code(program, "return a + b\ndef add(a, b):")
    assert not contains_code(program, "   \n")


def test_contains_code_needs_one_contiguous_block_of_the_same_shape():
    code = "def mean(xs):\n    return sum(xs) / len(xs)"
    inserted = "def mean(xs):\n    if not xs:\n        return 0\n    return sum(xs) / len(xs)\n\nassert mean([2, 4]) == 3"
    assert not contains_code(inserted, code)
    assert not contains_code("def mean(xs):\nreturn sum(xs) / len(xs)", code)
    assert contains_code("class Stats:\n    def mean(xs):\n        return sum(xs) / len(xs)", code)


def test_a_missing_closing_tag_ends_at_the_next_tag_of_the_answer():
    # Qwen often skips </solution> and goes straight on to <tests>.
    text = "<task>Add.</task>\n<solution>Use +.\n```python\nx = 1\n```\n<tests>\nassert x == 1\n</tests>"
    tags = extract_tags(text, ("task", "solution", "tests"))
    assert tags == {"task": "Add.", "solution": "Use +.\n```python\nx = 1\n```", "tests": "assert x == 1"}
    assert extract_tags("<task>Add.</task><solution>All of it", ("task", "solution"))["solution"] == "All of it"


def test_only_the_answers_own_tags_end_a_section():
    # A Markdown document may legitimately contain HTML such as <code>.
    text = "<task>Docs.</task><solution>Use <code>x</code> here.</solution>"
    assert extract_tags(text, ("task", "solution"))["solution"] == "Use <code>x</code> here."


def test_a_closing_tag_without_its_opening_tag_still_fails():
    text = "<task>Add.</task><solution>```python\nx = 1\n```\nassert x == 1\n</tests>"
    assert extract_tags(text, ("task", "solution", "tests")) is None


def test_stray_fence_lines_are_not_part_of_the_code():
    # Qwen sometimes ends a <tests> block with a lone ``` or opens one it never closes.
    assert as_code("int main() {}\n```") == "int main() {}"
    assert as_code(f"{FENCE}cpp\nint main() {{}}") == "int main() {}"
    assert as_code(f"{FENCE}cpp\nint main() {{}}\n{FENCE}") == "int main() {}"
