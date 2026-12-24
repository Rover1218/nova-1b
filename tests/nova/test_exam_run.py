from __future__ import annotations

import json

from llmdata.distill.sandbox import RunResult
from nova.exam.engine import Answer
from nova.exam.questions import EXAM_VERSION, ExamItem
from nova.exam.run import run_exam, write_unscored

ITEMS = [
    ExamItem("humaneval/0", "humaneval", "write f", tests="t", entry_point="f"),
    ExamItem("humaneval/1", "humaneval", "write g", tests="t", entry_point="g"),
    ExamItem("mbpp/2", "mbpp", "write h", tests="t"),
    ExamItem("gsm8k/0", "gsm8k", "how many?", reference="12"),
    ExamItem("gsm8k/1", "gsm8k", "how many more?", reference="5"),
    ExamItem("chat/self-who", "chat", "Who are you?", reference="Says it is Nova"),
    ExamItem("chat/fact-dna", "chat", "What does DNA stand for?", reference="Deoxyribonucleic acid"),
]


def fake_run(language, source):
    return RunResult("pass" if "GOOD" in source else "fail")


def engine(answers):
    """An engine that answers each question from ``answers`` (by position in ITEMS)."""
    def answer(prompts, max_new):
        assert max_new == 1024 and len(prompts) == len(ITEMS)
        return [Answer([1, 2], text, False) for text in answers]
    return answer


V1 = engine(["```python\nGOOD\n```", "```python\nbad\n```", "```python\nGOOD\n```", "The answer is 12.",
             "The answer is 4.", "I'm Nova, made by Anindya.", "Deoxyribonucleic acid."])
V2 = engine(["```python\nGOOD\n```", "```python\nGOOD\n```", "```python\nbad\n```", "The answer is 12.",
             "The answer is 5.", "I am Nova.", "It stands for deoxyribonucleic acid."])


def test_scores_count_each_part(tiny_tok, tmp_path):
    report = run_exam({"nova-chat-v1": V1}, ITEMS, tiny_tok, tmp_path, info={"nova-chat-v1": {"step": 7419}},
                      run=fake_run)
    scores = report["versions"]["nova-chat-v1"]["scores"]
    assert scores["humaneval"] == {"passed": 1, "total": 2, "percent": 50.0}
    assert scores["mbpp"] == {"passed": 1, "total": 1, "percent": 100.0}
    assert scores["gsm8k"] == {"passed": 1, "total": 2, "percent": 50.0}
    assert "chat" not in scores and report["exam_version"] == EXAM_VERSION and report["scored"] is True
    saved = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert saved["versions"]["nova-chat-v1"]["info"] == {"step": 7419}


def test_two_versions_are_graded_on_the_same_items_side_by_side(tiny_tok, tmp_path):
    report = run_exam({"nova-chat-v1": V1, "nova-chat-v2": V2}, ITEMS, tiny_tok, tmp_path, info={}, run=fake_run)
    ids = [[r["id"] for r in report["versions"][v]["items"]] for v in ("nova-chat-v1", "nova-chat-v2")]
    assert ids[0] == ids[1] == [i.id for i in ITEMS]
    markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "| humaneval |" in markdown and "50.0" in markdown and "100.0" in markdown


def test_chat_answers_are_blind_and_the_key_stays_in_the_json(tiny_tok, tmp_path):
    report = run_exam({"nova-chat-v1": V1, "nova-chat-v2": V2}, ITEMS, tiny_tok, tmp_path, info={}, run=fake_run)
    key = report["blind_key"]
    assert set(key) == {"chat/self-who", "chat/fact-dna"}
    assert all(sorted(labels.values()) == ["nova-chat-v1", "nova-chat-v2"] for labels in key.values())
    chat_part = (tmp_path / "report.md").read_text(encoding="utf-8").split("## Chat", 1)[1]
    assert "nova-chat-v" not in chat_part
    assert "Answer A" in chat_part and "Answer B" in chat_part and "Rating: good / okay / wrong" in chat_part
    lines = [json.loads(line) for line in (tmp_path / "chat-answers.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 4 and {line["version"] for line in lines} == {"nova-chat-v1", "nova-chat-v2"}


def test_the_blind_order_is_the_same_every_run(tiny_tok, tmp_path):
    first = run_exam({"a": V1, "b": V2}, ITEMS, tiny_tok, tmp_path / "1", info={}, run=fake_run)["blind_key"]
    second = run_exam({"a": V1, "b": V2}, ITEMS, tiny_tok, tmp_path / "2", info={}, run=fake_run)["blind_key"]
    assert first == second


def test_an_unscored_report_has_no_scores_and_says_why(tmp_path):
    write_unscored(tmp_path, ["vllm: check 1, token 3: picked 5", "transformers: could not run: no GPU"])
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["scored"] is False and "versions" not in report and len(report["reasons"]) == 2
    assert "no scores" in (tmp_path / "report.md").read_text(encoding="utf-8").lower()


def test_a_run_that_passes_its_deadline_leaves_an_unscored_report(tmp_path):
    import threading

    from nova.exam.run import start_deadline

    stopped, codes = threading.Event(), []

    def fake_exit(code):
        codes.append(code)
        stopped.set()

    start_deadline(tmp_path, 0.05, exit=fake_exit)
    assert stopped.wait(10)
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["scored"] is False and "too slow" in report["reasons"][0] and codes == [1]


def test_a_trial_run_is_marked_as_a_trial(tiny_tok, tmp_path):
    report = run_exam({"v": V1}, ITEMS, tiny_tok, tmp_path, info={}, run=fake_run, trial=True)
    assert report["trial"] is True
    assert "trial" in (tmp_path / "report.md").read_text(encoding="utf-8").splitlines()[0].lower()
