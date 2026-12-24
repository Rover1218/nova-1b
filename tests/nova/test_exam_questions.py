from __future__ import annotations

from nova.exam.chat import CHAT_QUESTIONS
from nova.exam.questions import EXAM_VERSION, chat_items, gsm8k_items, humaneval_items, mbpp_items


def test_humaneval_item_asks_for_the_function_and_keeps_the_hidden_tests():
    rows = {"task_id": ["HumanEval/0"], "prompt": ['def f(x):\n    """Add one."""\n'],
            "test": ["def check(c):\n    assert c(1) == 2\n"], "entry_point": ["f"]}
    [item] = humaneval_items(rows)
    assert (item.id, item.part, item.entry_point) == ("humaneval/0", "humaneval", "f")
    assert '```python\ndef f(x):\n    """Add one."""\n```' in item.question
    assert item.tests == "def check(c):\n    assert c(1) == 2\n"


def test_mbpp_item_shows_one_test_as_an_example_and_keeps_all():
    tests = ["assert g(1) == 1", "assert g(2) == 4", "assert g(3) == 9"]
    rows = {"task_id": [2], "prompt": ["Write a function g that squares a number."], "test_list": [tests],
            "test_imports": [[]]}
    [item] = mbpp_items(rows)
    assert (item.id, item.part) == ("mbpp/2", "mbpp")
    assert "squares a number" in item.question and "assert g(1) == 1" in item.question
    assert "assert g(2) == 4" not in item.question
    assert all(t in item.tests for t in tests)


def test_mbpp_item_keeps_the_imports_its_tests_need():
    rows = {"task_id": [7], "prompt": ["Find the root."], "test_list": [["assert math.isclose(h(4), 2)"]],
            "test_imports": [["import math"]]}
    [item] = mbpp_items(rows)
    assert item.tests.startswith("import math\n")


def test_gsm8k_item_takes_the_answer_after_the_marks():
    rows = {"question": ["Tom has 1,000 apples and buys 250 more. How many?"], "answer": ["1000+250 #### 1,250"]}
    [item] = gsm8k_items(rows)
    assert (item.id, item.part, item.reference) == ("gsm8k/0", "gsm8k", "1250")
    assert item.question == rows["question"][0]


def test_chat_questions_are_thirty_unique_with_notes():
    items = chat_items()
    assert len(items) == len(CHAT_QUESTIONS) == 30
    assert len({i.id for i in items}) == 30 and len({i.question for i in items}) == 30
    assert all(i.part == "chat" and i.reference.strip() for i in items)  # reference = what a good answer contains
    counts = {prefix: sum(i.id.startswith(f"chat/{prefix}-") for i in items)
              for prefix in ("explain", "howto", "fact", "self")}
    assert counts == {"explain": 10, "howto": 8, "fact": 7, "self": 5}


def test_the_exam_has_a_fixed_name():
    assert EXAM_VERSION == "exam-v1"


def test_humaneval_item_keeps_the_original_prompt_for_its_imports_and_helpers():
    prompt = 'from typing import List\n\n\ndef f(xs: List[int]) -> int:\n    """Add one."""\n'
    rows = {"task_id": ["HumanEval/0"], "prompt": [prompt], "test": ["t"], "entry_point": ["f"]}
    [item] = humaneval_items(rows)
    assert item.prefix == prompt


def test_limit_items_keeps_the_first_n_of_each_part_in_order():
    from nova.exam.questions import ExamItem, limit_items

    items = [ExamItem(f"{part}/{i}", part, "q") for part in ("humaneval", "gsm8k") for i in range(3)]
    assert [i.id for i in limit_items(items, 2)] == ["humaneval/0", "humaneval/1", "gsm8k/0", "gsm8k/1"]
