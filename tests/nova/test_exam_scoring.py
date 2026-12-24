from __future__ import annotations

import sys

from llmdata.distill.sandbox import RunResult, Runtime, run_program
from nova.exam.questions import ExamItem
from nova.exam.scoring import extract_code, final_number, program_for, score_item

HUMANEVAL = ExamItem("humaneval/0", "humaneval", "q", tests="def check(c):\n    assert c(1) == 2\n", entry_point="f")
MBPP = ExamItem("mbpp/2", "mbpp", "q", tests="assert g(3) == 9\n")
MATH = ExamItem("gsm8k/0", "gsm8k", "q", reference="1250")


def _python(seconds: float = 10.0):
    runtimes = {"python": Runtime("main.py", (sys.executable, "main.py"), run_timeout=seconds)}
    return lambda language, source: run_program(language, source, runtimes=runtimes)


def test_extract_code_prefers_the_first_python_block():
    answer = "Here:\n```js\nx()\n```\n```python\ndef f(x):\n    return x + 1\n```\n```python\nprint(2)\n```"
    assert extract_code(answer) == "def f(x):\n    return x + 1\n"


def test_extract_code_falls_back_to_any_block_then_the_whole_answer():
    assert extract_code("```\ndef f(x):\n    return x\n```") == "def f(x):\n    return x\n"
    assert extract_code("def f(x):\n    return x") == "def f(x):\n    return x"


def test_final_number_reads_the_stated_answer_with_commas_and_words():
    assert final_number("so 3 + 4 = 7.\nThe answer is 1,250 dollars.") == "1250"
    assert final_number("First 12, then 30, so 42 in total.") == "42"
    assert final_number("no digits here") is None


def test_programs_run_the_hidden_tests():
    assert program_for(HUMANEVAL, "def f(x):\n    return x + 1\n").endswith("check(f)\n")
    assert program_for(MBPP, "def g(x):\n    return x * x\n").endswith("assert g(3) == 9\n")


def test_right_and_wrong_code_in_the_real_sandbox():
    right = score_item(HUMANEVAL, "```python\ndef f(x):\n    return x + 1\n```", False, run=_python())
    wrong = score_item(HUMANEVAL, "```python\ndef f(x):\n    return x\n```", False, run=_python())
    assert (right.passed, right.reason) == (True, "pass")
    assert (wrong.passed, wrong.reason) == (False, "fail")


def test_code_that_never_ends_fails_with_a_timeout():
    result = score_item(MBPP, "```python\ndef g(x):\n    while True:\n        pass\n```", False, run=_python(1.0))
    assert (result.passed, result.reason) == (False, "timeout")


def test_a_cut_off_answer_is_wrong_without_running():
    def never(language, source):
        raise AssertionError("must not run")

    result = score_item(HUMANEVAL, "```python\ndef f(x):\n    return x + 1\n```", True, run=never)
    assert (result.passed, result.reason) == (False, "truncated")


def test_math_answers_compare_the_final_number():
    assert score_item(MATH, "1000 + 250 = 1250.\nThe answer is 1,250.", False).passed
    assert score_item(MATH, "The answer is 1,200.", False).reason == "wrong"
    assert score_item(MATH, "I am not sure.", False).reason == "no_number"


def test_chat_answers_are_left_to_the_owner():
    item = ExamItem("chat/self-who", "chat", "Who are you?", reference="Says it is Nova")
    result = score_item(item, "I'm Nova.", False, run=lambda language, source: RunResult("pass"))
    assert (result.passed, result.reason) == (False, "owner")


def test_humaneval_programs_keep_the_questions_imports_and_helpers():
    prefix = ('from typing import List\n\n\ndef helper(x):\n    return x + 1\n\n\n'
              'def f(xs: List[int]) -> int:\n    """Add one to the first."""\n')
    item = ExamItem("humaneval/10", "humaneval", "q", tests="def check(c):\n    assert c([1]) == 2\n",
                    entry_point="f", prefix=prefix)
    answer = "```python\ndef f(xs: List[int]) -> int:\n    return helper(xs[0])\n```"
    assert score_item(item, answer, False, run=_python()).passed
