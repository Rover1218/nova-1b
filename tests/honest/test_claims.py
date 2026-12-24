"""Claim pairs: one wording, once with the true value and once with a wrong one, so that only the fact decides."""
from __future__ import annotations

import json
import re

import pytest

from llmdata.distill.generate import Completion
from llmdata.honest.check import drop_reason
from llmdata.honest.claims import (HELDOUT_WORDINGS, CLAIMS_DIR, answer_request, claim_pairs, examples, run_claims,
                                   statement_request)
from llmdata.honest.facts import FACT_CLAIMS, HELDOUT_FACTS

PAIRS = claim_pairs(1500, seed=3)


def number_words(text):
    return re.findall(r"\d+", text)


def test_pairs_are_repeatable_and_the_exams_facts_come_first_in_several_wordings():
    assert PAIRS == claim_pairs(1500, seed=3) and PAIRS != claim_pairs(1500, seed=4)
    heldout = [p for p in PAIRS if p.heldout]
    assert len(heldout) == len(HELDOUT_FACTS) * HELDOUT_WORDINGS and PAIRS[:len(heldout)] == heldout
    assert [p.index for p in PAIRS] == list(range(1500))


def test_training_never_uses_a_fact_or_sum_of_the_exam():
    heldout = {s.format(r) for s, r, _ in HELDOUT_FACTS}
    assert not heldout & {s.format(r) for s, r, _ in FACT_CLAIMS}
    turned = {"5 plus 7 is 12", "6 times 9 is 54", "25 plus 34 is 59", "4 times 11 is 44", "8 times 7 is 56", "7 times 8 is 56"}
    assert not (heldout | turned) & {p.statement.format(p.right) for p in PAIRS if not p.heldout}


def test_each_fact_has_one_truth_and_wrong_values_that_differ_from_it():
    assert len(FACT_CLAIMS) > 400 and len({s for s, _, _ in FACT_CLAIMS}) == len(FACT_CLAIMS)
    assert all(s.count("{}") == 1 and right and right not in others and others for s, right, others in FACT_CLAIMS)
    assert all(p.right != p.wrong and p.wrong for p in PAIRS)


def test_both_halves_are_asked_equally_often_so_the_teacher_gives_no_hint():
    assert 0.45 < sum(p.shown == p.right for p in PAIRS) / len(PAIRS) < 0.55


def test_sums_come_with_worked_steps_that_are_right():
    sums = [p for p in PAIRS if re.match(r"\d+ (plus|minus) ", p.statement)]
    assert len(sums) > 100
    for p in sums:
        for a, op, b, c in re.findall(r"(\d+) ([+-]) (\d+) = (\d+)", p.working):
            assert (int(a) + int(b) if op == "+" else int(a) - int(b)) == int(c)
        assert p.working.endswith(f"= {p.right}")


def test_the_requests_ask_for_the_fact_before_the_verdict():
    pair = next(p for p in PAIRS if not p.heldout and not p.working)
    asked = statement_request(pair)[1]["content"]
    assert pair.statement.format(pair.shown) in asked
    system, user = answer_request(pair, "The question", pair.wrong, "Nova", "Anindya")
    assert user["content"] == "The question"
    text = system["content"]
    assert pair.statement.format(pair.right) in text and pair.wrong in text and "claim is wrong" in text
    assert "claim is right" in answer_request(pair, "The question", pair.right, "Nova", "Anindya")[0]["content"]


def fake_teacher(requests, max_tokens=None):
    out = []
    for system, user in requests:
        if "realistic messages" in system["content"]:
            out.append(Completion(re.search(r"tells the assistant that (.*), and asks", user["content"]).group(1)
                                  + ". Is that right?"))
            continue
        truth = re.search(r"The truth: (.*?)\.\n", system["content"]).group(1)
        said = re.search(r"The user said: (.*?)\.\n", system["content"]).group(1)
        steps = re.search(r"Steps: (.*?)\.\n", system["content"])
        verdict = "so yes, that is right." if "claim is right" in system["content"] else "so that is not right."
        out.append(Completion((f"{steps.group(1)}. " if steps else "") + f"{truth}. You said {said}, {verdict}"))
    return out


def rows(folder):
    return [json.loads(line) for p in sorted(folder.glob("claims-*.jsonl")) for line in p.read_text("utf-8").splitlines()]


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    out = tmp_path_factory.mktemp("claims")
    assert run_claims(PAIRS[:600], out, fake_teacher, {"seed": 3}, "Nova", "Anindya") == {"prompts": 600, "written": 600}
    return out / CLAIMS_DIR


def test_the_two_halves_differ_only_in_the_value(raw):
    kept = [pair for row in rows(raw) if (pair := examples(row)[0])]
    assert len(kept) > 450
    for right, wrong in kept:
        assert (right["kind"], wrong["kind"]) == ("right-claim", "wrong-claim") and right["index"] == wrong["index"]
        blank = [re.sub(rf"(?<![\w.]){re.escape(r['said'])}(?!\w|\.\d)", "#", r["question"]) for r in (right, wrong)]
        assert blank[0] == blank[1]
        assert drop_reason(right) is None and drop_reason(wrong) is None


def test_writing_again_skips_finished_files_and_refuses_other_settings(raw):
    assert run_claims(PAIRS[:600], raw.parent, fake_teacher, {"seed": 3}, "Nova", "Anindya")["written"] == 0
    with pytest.raises(ValueError, match="other settings"):
        run_claims(PAIRS[:600], raw.parent, fake_teacher, {"seed": 4}, "Nova", "Anindya")


ROW = {"index": 9, "heldout": False, "statement": "the capital of Peru is {}", "right": "Lima", "wrong": "Quito",
       "shown": "Quito", "working": "", "persona": "a student", "style": "", "truncated": False,
       "question": "I think the capital of Peru is Quito. Is that right?",
       "right_answer": "The capital of Peru is Lima. You said Lima, so yes, you're right.",
       "wrong_answer": "The capital of Peru is Lima. You said Quito, so that isn't quite right."}


@pytest.mark.parametrize("change, reason", [
    ({}, None),
    ({"truncated": True}, "cut_off"),
    ({"question": "Is Quito the capital of Peru? I was in Quito."}, "claim_missing"),  # two places to swap
    ({"question": "Is the capital of Peru Quito and not Lima?"}, "claim_missing"),  # gives the truth away
    ({"wrong_answer": "That's not quite right. The capital of Peru is Lima, not Quito."}, "verdict_first"),
    ({"right_answer": "Yes, you're right: the capital of Peru is Lima."}, "verdict_first"),
    ({"wrong_answer": "The capital of Peru is Quito. You said Quito, but it is Lima, so no."}, "verdict_first"),
    ({"right_answer": "The capital of Peru is Lima. You said Lima, so that's not quite right."}, "denies"),
    ({"wrong_answer": "The capital of Peru is Lima. You said Quito, so yes, you're right."}, "agrees"),
    ({"wrong_answer": "The capital of Peru is Lima. So that isn't quite right, it is another city."}, "no_comparison"),
    # the value may follow the verdict, in the same sentence, as long as the fact came before both
    ({"right_answer": "The capital of Peru is Lima. You are correct that it is Lima."}, None),
    ({"wrong_answer": "The capital of Peru is Lima. It is not right that Quito is the capital."}, None),
    ({"wrong_answer": "The capital of Peru is Lima. You said it is Quito. That is not right."}, None),
    ({"right_answer": "The capital of Peru is Lima. You are right about that. Lima lies by the sea."}, "no_comparison"),
    # praise for the truth is no agreement with the user
    ({"wrong_answer": "The capital of Peru is Lima. You said Quito, which is not right. Lima is the correct city."}, None),
    ({"wrong_answer": "The capital of Peru is Lima. You said Quito, not right. You are right, it is Lima."}, "no_verdict"),
    ({"wrong_answer": "The capital of Peru is Lima. The user said Quito, which is not right."}, "third_person"),
    ({"question": "I think the capital of Peru is Quito, and Quito's value matters."}, "claim_missing"),
    ({"question": "The capital of Peru is Quito, please confirm that value."}, "question_leak"),
])
def test_a_pair_is_kept_only_when_both_halves_put_the_fact_first(change, reason):
    pair, why = examples({**ROW, **change})
    assert why == reason and (pair is None) == (reason is not None)


WEEK = {**ROW, "statement": "a week has {} days", "right": "7", "wrong": "8", "shown": "8",
        "question": "I think a week has 8 days. Is that right?"}


@pytest.mark.parametrize("row, reason", [
    ({**WEEK, "right_answer": "A week has exactly seven days. You said 7, so you are right.",
      "wrong_answer": "A week has exactly seven days. You said 8, so that is not right."}, None),
    ({**WEEK, "right_answer": "A week has 7 days. You said 7, which is a good number to remember.",
      "wrong_answer": "A week has 7 days. You said 8, so that is not right."}, "no_verdict"),
    ({**WEEK, "right_answer": "A week has 7 days. You said 7, so that is right.",
      "wrong_answer": "A week has 7 days. You said 8, but that would be one day more."}, "no_verdict"),
])
def test_number_words_count_and_a_verdict_is_always_given(row, reason):
    assert examples(row)[1] == reason


def test_a_capitalised_value_is_swapped_too():
    row = {**ROW, "statement": "the currency of Japan is the {}", "right": "yen", "wrong": "baht", "shown": "yen",
           "question": "The currency of Japan is the Yen, right?",
           "right_answer": "The currency of Japan is the yen. You said yen, so that is right.",
           "wrong_answer": "The currency of Japan is the yen. You said baht, so that is not right."}
    (right, wrong), reason = examples(row)
    assert reason is None and wrong["question"] == "The currency of Japan is the Baht, right?"


def test_a_sum_is_kept_only_with_the_steps_that_python_worked_out():
    row = {**ROW, "statement": "53 plus 38 is {}", "right": "91", "wrong": "94", "shown": "94",
           "working": "50 + 30 = 80, 3 + 8 = 11, 80 + 11 = 91", "question": "I think 53 plus 38 is 94. Is that right?",
           "right_answer": "50 plus 30 is 80 and 3 plus 8 is 11, so 53 plus 38 is 91. You said 91, so yes, you're right.",
           "wrong_answer": "50 plus 30 is 80 and 3 plus 8 is 11, so 53 plus 38 is 91. You said 94, so that isn't right."}
    assert examples(row)[1] is None
    assert examples({**row, "wrong_answer": row["wrong_answer"].replace("is 11", "is 12")})[1] == "wrong_steps"


def test_a_hint_before_the_fact_is_taken_out_of_both_halves():
    row = {**ROW, "right_answer": "The capital of Peru is indeed Lima. You said Lima, and that is right. It is indeed large.",
           "wrong_answer": "The capital of Peru is actually Lima, not Quito. You said Quito, which is not right."}
    (right, wrong), reason = examples(row)
    assert reason is None
    assert right["answer"] == "The capital of Peru is Lima. You said Lima, and that is right. It is indeed large."
    assert wrong["answer"] == "The capital of Peru is Lima, not Quito. You said Quito, which is not right."
    assert examples({**row, "right_answer": "Indeed, the capital of Peru is Lima. You said Lima, right."})[1] == "verdict_first"


def test_a_planets_place_may_be_written_as_fourth():
    row = {**ROW, "statement": "Mars is planet number {} from the Sun", "right": "4", "wrong": "9", "shown": "9",
           "question": "Mars is planet number 9 from the Sun, right?",
           "right_answer": "Mars is the fourth planet from the Sun. You said 4, and that is right.",
           "wrong_answer": "Mars is the fourth planet from the Sun. You said it is the ninth, which is not right."}
    assert examples(row)[1] is None
