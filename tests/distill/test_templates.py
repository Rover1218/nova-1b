from __future__ import annotations

import pytest

from llmdata.config import CODE_TARGETS
from llmdata.distill.prompts import PromptSpec
from llmdata.distill.templates import (ANSWER_SYSTEM, NAMES, SYSTEM, TEST_CODE, answer_request, code_request,
                                       followup_request, question_request)

TAGS = {
    "implement": ("<task>", "<solution>", "<tests>"),
    "fix-bug": ("<task>", "<buggy>", "<solution>", "<tests>"),
    "write-tests": ("<task>", "<code>", "<tests>"),
    "explain": ("<task>", "<explanation>"),
    "translate": ("<task>", "<solution>", "<tests>"),
}


def test_every_language_has_a_name_and_every_runnable_language_a_test_program():
    assert set(NAMES) == set(CODE_TARGETS)
    assert set(TEST_CODE) == set(CODE_TARGETS) - {"markdown"}


@pytest.mark.parametrize("task_type", sorted(TAGS))
def test_code_requests_show_the_snippet_and_ask_for_the_right_tags(task_type):
    spec = PromptSpec(0, "code", "rust", task_type, "fn main() {}",
                      source_language="python" if task_type == "translate" else None)
    system, user = code_request(spec)
    assert system == {"role": "system", "content": SYSTEM}
    assert user["role"] == "user" and "fn main() {}" in user["content"]
    assert all(tag in user["content"] for tag in TAGS[task_type])
    if "<tests>" in TAGS[task_type]:
        assert TEST_CODE["rust"] in user["content"] and "exit with status 0" in user["content"]
        assert "Close every tag" in user["content"]


def test_translate_names_both_languages():
    spec = PromptSpec(0, "code", "go", "translate", "def f(): pass", source_language="python")
    text = code_request(spec)[1]["content"]
    assert "real Python code snippet" in text and "into Go" in text


def test_markdown_tasks_ask_for_a_document_without_tests():
    text = code_request(PromptSpec(0, "code", "markdown", "implement", "# Title"))[1]["content"]
    assert "documentation" in text and "<tests>" not in text


def test_markdown_tasks_show_a_format_example_that_our_parser_accepts():
    # Without one, Qwen wrote "<task>...</solution>" (no <solution> opened) in 23 of 25 Markdown answers.
    from llmdata.distill.parse import extract_tags

    text = code_request(PromptSpec(0, "code", "markdown", "implement", "# Title"))[1]["content"]
    assert "see the example at the end" in text
    example = text.split("Example of the exact format", 1)[1]
    tags = extract_tags(example, ("task", "solution"))
    assert tags is not None and tags["solution"].lstrip().startswith("#") and "```" in tags["solution"]


def test_chat_requests():
    spec = PromptSpec(3, "chat", "english", "step-by-step", "the water cycle", persona="a curious adult")
    question = question_request(spec)[1]["content"]
    assert "a curious adult" in question and "the water cycle" in question and "walkthrough" in question
    conversation = [{"role": "user", "content": "What is rain?"}, {"role": "assistant", "content": "Water."}]
    assert answer_request(conversation) == [{"role": "system", "content": ANSWER_SYSTEM}, *conversation]
    follow = followup_request(spec, conversation)[1]["content"]
    assert "USER: What is rain?" in follow and "ASSISTANT: Water." in follow


def test_solutions_bring_no_entry_point_and_tests_call_them_directly():
    text = code_request(PromptSpec(0, "code", "go", "implement", "x"))[1]["content"]
    assert "must not contain an entry point" in text
    assert "no test framework" in text and "must not catch" in text and "call the solution directly" in text


def test_csharp_tests_live_in_a_program_class():
    assert "class Program" in TEST_CODE["csharp"] and "static void Main" in TEST_CODE["csharp"]


def test_tests_are_a_separate_block_that_runs_after_the_code():
    text = code_request(PromptSpec(0, "code", "python", "implement", "x"))[1]["content"]
    assert "appended after" in text and "do not import, include or repeat" in text
    assert "exactly one code block" in text and "must not ask for tests" in text


def test_the_prompt_shows_the_exact_format():
    text = code_request(PromptSpec(0, "code", "java", "implement", "x"))[1]["content"]
    example = text[text.index("Example of the exact format"):]
    assert example.index("<task>") < example.index("</task>") < example.index("<solution>")         < example.index("</solution>") < example.index("<tests>") < example.index("</tests>")


def test_sql_tests_read_the_query_from_a_variable():
    assert "SOLUTION_SQL" in TEST_CODE["sql"] and "sqlite3" in TEST_CODE["sql"]


@pytest.mark.parametrize("language", sorted(set(CODE_TARGETS) - {"markdown"}))
def test_the_format_example_is_in_the_tasks_own_language(language):
    # A Python-only example made Qwen write Python asserts in JavaScript, Swift and Bash.
    from llmdata.distill.sandbox import SELF_TESTS

    solution, _ = SELF_TESTS[language]
    text = code_request(PromptSpec(0, "code", language, "implement", "x"))[1]["content"]
    example = text[text.index("Example of the exact format"):]
    assert solution.strip() in example
    assert "require_relative" not in example and "from solution import" not in example and '#include "' not in example
    if language != "python":
        assert "assert add(2, 3) == 5\n" not in example


def test_fix_bug_and_write_tests_examples_use_their_own_tags():
    fix = code_request(PromptSpec(0, "code", "go", "fix-bug", "x"))[1]["content"]
    assert "a - b" in fix[fix.index("Example of the exact format"):]
    tests = code_request(PromptSpec(0, "code", "ruby", "write-tests", "x"))[1]["content"]
    assert "<code>" in tests[tests.index("Example of the exact format"):]


def test_the_prompt_names_the_environment():
    text = code_request(PromptSpec(0, "code", "swift", "implement", "x"))[1]["content"]
    assert "Linux" in text and "standard library" in text and "SwiftUI" in text and "crates" in text
    shell = code_request(PromptSpec(0, "code", "shell", "implement", "x"))[1]["content"]
    assert "functions only" in shell


@pytest.mark.parametrize("task_type", ["implement", "fix-bug", "write-tests", "explain", "translate"])
def test_tags_are_described_as_instructions_not_fill_in_text(task_type):
    spec = PromptSpec(0, "code", "go", task_type, "x", source_language="python" if task_type == "translate" else None)
    text = code_request(spec)[1]["content"]
    rules = text[:text.index("Example of the exact format")] if "Example of" in text else text
    assert "- <task>:" in rules and "<task>The" not in rules and "<task>A " not in rules
