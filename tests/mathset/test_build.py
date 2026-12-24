from __future__ import annotations

import json

import numpy as np
import pytest

from llmdata.mathset.build import build_math, read_attempts, select_solutions
from llmdata.mathset.problems import GSM8K_TEST_FILE

GOOD = "<think>t</think>She buys 7 pens for 84 rupees, so the change is 100 - 84 = 16.\n\\boxed{16}"


def attempt(problem_id, output, question="Riya buys 7 pens at 12 rupees each and pays 100. How much change?",
            reference="16", attempt_no=0):
    return {"problem_id": problem_id, "source": "gsm8k", "pass": "s1-p1", "attempt": attempt_no,
            "question": question, "reference": reference, "output": output, "finish_reason": "stop", "tokens": 9}


def test_kept_solutions_have_the_question_as_the_user_turn(tiny_tok):
    rows, dropped = select_solutions([attempt("p1", GOOD)], tiny_tok, [])
    assert rows == [{"messages": [
        {"role": "user", "content": "Riya buys 7 pens at 12 rupees each and pays 100. How much change?"},
        {"role": "assistant", "content": "She buys 7 pens for 84 rupees, so the change is 100 - 84 = 16.\n\n"
                                         "The answer is 16."}]}]
    assert sum(dropped.values()) == 0


def test_wrong_long_contaminated_and_near_duplicate_solutions_are_dropped(tiny_tok):
    long_text = "<think>t</think>" + " ".join(f"step{i} adds {i}." for i in range(700)) + "\n\\boxed{16}"
    test_question = "A test question that the model must never see during its training at all"
    longer = ("<think>t</think>Each pen costs 12 rupees and she buys 7 pens, so together they cost 7 times 12, "
              "which is 84 rupees. She pays with a note of 100 rupees, so her change is 100 - 84 = 16 rupees.\n"
              "\\boxed{16}")
    attempts = [
        attempt("p1", longer),
        attempt("p1", longer.replace("together", "altogether"), attempt_no=1),  # near-duplicate of the first
        attempt("p1", GOOD.replace("16}", "15}"), attempt_no=1),  # wrong
        attempt("p2", long_text),  # over 800 tokens
        attempt("p3", GOOD, question="Note: " + test_question + " ok?"),  # shares 13 words with a test question
        attempt("p4", "<think>still thinking"),  # cut off
    ]
    rows, dropped = select_solutions(attempts, tiny_tok, [test_question])
    assert len(rows) == 1
    assert dropped == {"near_duplicate": 1, "wrong": 1, "too_many_tokens": 1, "contaminated": 1, "no_think_end": 1}


def test_an_attempt_cut_off_at_the_length_limit_is_dropped(tiny_tok):
    cut = {**attempt("p1", GOOD), "finish_reason": "length"}
    rows, dropped = select_solutions([cut], tiny_tok, [])
    assert rows == [] and dropped == {"cut_off": 1}


def test_read_attempts_ignores_half_written_shards(tmp_path):
    (tmp_path / "s1-p1-00000.jsonl").write_text(json.dumps(attempt("p1", GOOD)) + "\n", encoding="utf-8")
    (tmp_path / "s1-p1-00001.jsonl.partial").write_text("broken", encoding="utf-8")
    (tmp_path / "meta.json").write_text("{}", encoding="utf-8")
    assert [a["problem_id"] for a in read_attempts(tmp_path)] == ["p1"]


def test_build_math_writes_an_sft_math_dataset(tmp_path, tiny_tok):
    raw, problems, out = tmp_path / "raw", tmp_path / "problems", tmp_path / "work" / "sft-math"
    raw.mkdir()
    problems.mkdir()
    shard = [attempt(f"p{i}", GOOD.replace("100 - 84 = 16", f"100 - 84 = 16 (case {i})"),
                     question=f"Case {i}: Riya buys 7 pens at 12 rupees each and pays 100. How much change?")
             for i in range(40)]
    (raw / "s1-p1-00000.jsonl").write_text("".join(json.dumps(a) + "\n" for a in shard), encoding="utf-8")
    (problems / GSM8K_TEST_FILE).write_text(json.dumps({"question": "Something else entirely."}) + "\n",
                                            encoding="utf-8")
    report = build_math(raw, problems, out, tiny_tok, frozenset())
    assert (out / "train_offsets.npy").is_file()
    assert report["attempts"] == 40 and report["kept"] == 40
    train, val = len(np.load(out / "train_offsets.npy")) - 1, report["val_conversations"]
    assert train == report["train_conversations"] and train + val == 40
    assert json.loads((tmp_path / "work" / "math-report.json").read_text())["kept"] == 40
    assert report["by_source"] == {"gsm8k": {"attempts": 40, "kept": 40}}


def test_attempts_with_a_unicode_line_separator_are_read_whole(tmp_path):
    record = attempt("p1", GOOD.replace("so the change", "so the change"))
    (tmp_path / "s1-p1-00000.jsonl").write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    assert read_attempts(tmp_path) == [record]


def _one_shard(raw, attempts):
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "s1-p1-00000.jsonl").write_text("".join(json.dumps(a) + "\n" for a in attempts), encoding="utf-8")


def test_build_math_needs_the_gsm8k_test_questions(tmp_path, tiny_tok):
    _one_shard(tmp_path / "raw", [attempt("p1", GOOD)])
    (tmp_path / "problems").mkdir()
    with pytest.raises(FileNotFoundError, match="gsm8k-test.jsonl"):
        build_math(tmp_path / "raw", tmp_path / "problems", tmp_path / "work" / "sft-math", tiny_tok, frozenset())


def test_build_math_stops_clearly_when_nothing_is_kept_and_still_writes_its_report(tmp_path, tiny_tok):
    _one_shard(tmp_path / "raw", [attempt("p1", GOOD.replace("16}", "15}"))])
    (tmp_path / "problems").mkdir()
    (tmp_path / "problems" / GSM8K_TEST_FILE).write_text(json.dumps({"question": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no solution was kept"):
        build_math(tmp_path / "raw", tmp_path / "problems", tmp_path / "work" / "sft-math", tiny_tok, frozenset())
    report = json.loads((tmp_path / "work" / "math-report.json").read_text())
    assert report["kept"] == 0 and report["dropped"] == {"wrong": 1}


def test_both_solutions_of_a_problem_land_in_the_same_split(tmp_path, tiny_tok):
    import re

    from llmdata.sft import read_sft

    other = ("<think>t</think>First, seven pens at twelve rupees each come to 84 rupees in all. Taking 84 away "
             "from the 100 rupees she paid leaves 16 rupees of change for her.\n\\boxed{16}")
    shard = [attempt(f"p{i}", (GOOD if k == 0 else other).replace("16.", f"16 (case {i})."),
                     question=f"Case {i}: Riya buys 7 pens at 12 rupees each and pays 100. How much change?",
                     attempt_no=k)
             for i in range(300) for k in range(2)]
    _one_shard(tmp_path / "raw", shard)
    (tmp_path / "problems").mkdir()
    (tmp_path / "problems" / GSM8K_TEST_FILE).write_text(json.dumps({"question": "x"}) + "\n", encoding="utf-8")
    out = tmp_path / "work" / "sft-math"
    report = build_math(tmp_path / "raw", tmp_path / "problems", out, tiny_tok, frozenset())
    assert report["kept"] == 600 and report["val_conversations"] > 0
    cases = [re.search(r"Case (\d+):", tiny_tok.decode(ids)).group(1) for ids, _ in read_sft(out, "val")]
    assert all(cases.count(case) == 2 for case in cases)  # never one solution in val and its twin in train
