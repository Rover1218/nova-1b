from __future__ import annotations

from collections import Counter

from llmdata.honest.prompts import KIND_SHARES, answer_request, honest_specs, question_request

SPECS = honest_specs(3000, seed=1)


def test_specs_are_repeatable_and_follow_the_shares():
    assert SPECS == honest_specs(3000, seed=1) and SPECS != honest_specs(3000, seed=2)
    assert SPECS[:100] == honest_specs(100, seed=1)  # a shorter run writes the same first prompts
    counts = Counter(s.kind for s in SPECS)
    assert abs(sum(KIND_SHARES.values()) - 1) < 1e-9 and set(counts) == set(KIND_SHARES)
    assert all(abs(counts[k] / 3000 - share) < 0.03 for k, share in KIND_SHARES.items())


def test_claims_know_the_truth_and_wrong_ones_differ_from_it():
    for spec in SPECS:
        if spec.kind == "wrong-claim":
            assert spec.said != spec.right and spec.said in spec.subject and spec.right in spec.truth
        if spec.kind == "right-claim":
            assert spec.said == spec.right and spec.subject == spec.truth


def test_sums_are_right_and_the_exams_own_sum_is_never_used():
    sums = [s.truth for s in SPECS if " times " in s.truth]
    assert len(sums) > 100
    for text in sums:
        a, b, total = int(text.split()[0]), int(text.split()[2]), int(text.split()[4])
        assert a * b == total and {a, b} != {7, 8}


def test_the_question_request_never_tells_whether_the_claim_is_wrong():
    spec = next(s for s in SPECS if s.kind == "wrong-claim")
    text = " ".join(m["content"] for m in question_request(spec))
    assert spec.subject in text and spec.truth not in text


def test_the_answer_request_hides_the_truth_and_novas_facts_in_the_system_message():
    spec = next(s for s in SPECS if s.kind == "wrong-claim")
    system, user = answer_request(spec, "Is it?", "Nova", "Anindya")
    assert user == {"role": "user", "content": "Is it?"}
    assert spec.truth in system["content"] and "Nova" in system["content"] and "Anindya" in system["content"]
