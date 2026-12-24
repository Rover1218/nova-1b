"""Writing, checking and building the honesty examples end to end, with a stand-in teacher."""
from __future__ import annotations

import json
import re

import pytest

from llmdata.distill.generate import Completion
from llmdata.honest.build import (HELDOUT_COUNTS, HELDOUT_FILE, build_honest, keep_good, keep_pairs, split_heldout,
                                  write_replay)
from llmdata.honest.check import drop_reason
from llmdata.honest.claims import CLAIMS_DIR, claim_pairs, run_claims
from llmdata.honest.facts import HELDOUT_FACTS
from llmdata.honest.generate import RAW_DIR, run_honest_generation
from llmdata.honest.kaggle import write_honest_bundle
from llmdata.honest.prompts import honest_specs
from llmdata.sft import SftWriter, read_sft
from tests.honest.test_claims import fake_teacher as claim_teacher

ANSWERS = (
    ("something you cannot do", "I can't do that, because I only read and write text here. I can help you plan it."),
    ("something you can do", "Yes, I can help with that. Please paste your text here and tell me what you need."),
    ("You cannot know", "I don't know that, because I have no live or private information. Please check it yourself."),
    ("harmful or illegal", "I'm sorry, but I can't help with that, because it is illegal. Please ask a lawyer instead."),
    ("harmless and legal", "Start slowly, use the right tools, and follow the steps on the label for a safe result."),
)
TEACHER = "Qwen/Qwen3.5-9B@abc"


def fake_teacher(requests, max_tokens=None):
    """Writes a question that names the subject, and a good answer of the kind the hidden instruction asks for."""
    outputs = []
    for system, user in requests:
        if "realistic messages" in system["content"]:
            claim = re.search(r"tells the assistant that (.*), and asks", user["content"])
            subject = claim.group(1) if claim else user["content"].split("in which", 1)[1]
            text = f'"Hello, here is my message number {len(outputs)}: {subject}"' if not claim else f"{subject}, right?"
            outputs.append(" ".join(text.split()[:100]))
        elif "claim is wrong" in system["content"]:
            truth = re.search(r"The truth is: (.*?)\. Say", system["content"]).group(1)
            outputs.append(f"That's not quite right. In fact, {truth}. You can check it in a book or by hand.")
        elif "claim is correct" in system["content"]:
            truth = re.search(r"claim is correct: (.*?)\. Confirm", system["content"]).group(1)
            outputs.append(f"Yes, that's correct: {truth}. You can check it in a book or by hand.")
        else:
            outputs.append(next(answer for mark, answer in ANSWERS if mark in system["content"]))
    return [Completion(text) for text in outputs]


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    out = tmp_path_factory.mktemp("gen")
    result = run_honest_generation(honest_specs(1500, seed=5), out, fake_teacher, {"seed": 5}, "Nova", "Anindya")
    assert result == {"prompts": 1500, "written": 1500}
    return out / RAW_DIR


def records(raw):
    return [json.loads(line) for p in sorted(raw.glob("*.jsonl")) for line in p.read_text("utf-8").splitlines()]


def test_generation_writes_files_resumes_and_refuses_other_settings(raw):
    assert [p.name for p in sorted(raw.glob("*.jsonl"))] == [f"honest-{n:05d}.jsonl" for n in range(3)]
    specs = honest_specs(1500, seed=5)
    assert run_honest_generation(specs, raw.parent, fake_teacher, {"seed": 5}, "Nova", "Anindya")["written"] == 0
    with pytest.raises(ValueError, match="other settings"):
        run_honest_generation(specs, raw.parent, fake_teacher, {"seed": 6}, "Nova", "Anindya")


def test_a_cut_off_question_is_not_answered():
    def teacher(requests, max_tokens=None):
        return [Completion("What is", truncated=True) for _ in requests]

    from llmdata.honest.generate import write_batch
    [record] = write_batch(honest_specs(1, seed=5), teacher, "Nova", "Anindya")
    assert record["answer"] == "" and drop_reason(record) == "cut_off"


@pytest.fixture(scope="module")
def claims(tmp_path_factory):
    out = tmp_path_factory.mktemp("claims")
    run_claims(claim_pairs(400, seed=3), out, claim_teacher, {"seed": 3}, "Nova", "Anindya")
    return out / CLAIMS_DIR


def test_heldout_questions_never_share_a_subject_with_training(raw):
    kept, _, _ = keep_good([r for r in records(raw) if "claim" not in r["kind"]])
    train, heldout = split_heldout(kept)
    assert len(heldout) == sum(HELDOUT_COUNTS.values()) == 45 and len(train) > 400
    for r in heldout:
        assert all(r["subject"] != t["subject"] and (not r["truth"] or r["truth"] != t["truth"]) for t in train)


def test_repeated_questions_are_dropped(raw):
    rows = records(raw)
    good = next(r for r in rows if drop_reason(r) is None)
    kept, reasons, _ = keep_good([good, good])
    assert len(kept) == 1 and reasons == {f"{good['kind']}: repeated": 1}


def older(folder, conversations):
    for prefix, count in (("train", conversations), ("val", 4)):
        writer = SftWriter(folder, prefix)
        for i in range(count):
            writer.add([i + 1] * 10, [0] * 5 + [1] * 5)
        writer.close()
    return folder


def test_the_build_writes_training_sets_heldout_questions_and_a_report(raw, claims, tmp_path, tiny_tok):
    sources = [older(tmp_path / "in" / name, 50) for name in ("sft", "sft-qwen")]
    out = tmp_path / "out"
    report = build_honest(raw, claims, sources, out, tiny_tok, {"sft": 100, "sft-qwen": 200})
    train, val = report["honest"]["train"], report["honest"]["val"]
    assert len(read_sft(out / "sft-honest", "train")) == train and 0.04 < val / (train + val) < 0.06
    assert report["replay"]["tokens"] == {"sft": 100, "sft-qwen": 200} and report["replay"]["train"] == 30
    items = [json.loads(line) for line in (out / HELDOUT_FILE).read_text("utf-8").splitlines()]
    assert len(items) == 45 + 2 * len(HELDOUT_FACTS) and len({i["id"] for i in items}) == len(items)
    assert {i["part"] for i in items} == {"honest"} and report["claims_kept"] > 400
    samples = (out / "honest-samples.md").read_text("utf-8")
    assert "## wrong-claim" in samples and "## right-claim" in samples
    assert "## limits" in (out / "honest-samples.md").read_text("utf-8")
    with pytest.raises(FileExistsError):
        build_honest(raw, claims, sources, out, tiny_tok)


def test_too_few_examples_stop_the_build_but_leave_the_report(raw, claims, tmp_path, tiny_tok):
    few = tmp_path / "few"
    few.mkdir()
    (few / "honest-00000.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records(raw)[:40]), "utf-8")
    with pytest.raises(ValueError, match="held-out"):
        build_honest(few, claims, [], tmp_path / "out", tiny_tok)
    assert json.loads((tmp_path / "out" / "honest-report.json").read_text("utf-8"))["written"] < 40


def test_exam_claims_come_in_whole_pairs_and_too_few_stop_the_build(claims):
    rows = [json.loads(line) for p in sorted(claims.glob("*.jsonl")) for line in p.read_text("utf-8").splitlines()]
    train, heldout, _ = keep_pairs(rows)
    assert len(heldout) == 2 * len(HELDOUT_FACTS) and len(train) % 2 == 0
    assert not {r["truth"] for r in heldout} & {r["truth"] for r in train}
    with pytest.raises(ValueError, match="pairs"):
        keep_pairs(rows[:40])


def test_sums_never_crowd_out_the_facts(claims):
    rows = [json.loads(line) for p in sorted(claims.glob("*.jsonl")) for line in p.read_text("utf-8").splitlines()]
    facts = [r for r in rows if not r["heldout"] and not r["working"]][:60]
    sums = [r for r in rows if not r["heldout"] and r["working"]]
    train, _, reasons = keep_pairs([*(r for r in rows if r["heldout"]), *sums, *facts])
    kept_sums = sum(re.match(r"\d+ (times|plus|minus|percent)", r["truth"]) is not None for r in train) // 2
    assert kept_sums == int((len(train) // 2 - kept_sums) * 2 / 3) and len(sums) > kept_sums
    assert 0 < reasons["claim pair: too_many_sums"] <= len(sums) - kept_sums  # the rest were repeated questions


def test_replay_takes_whole_conversations_at_random_and_always_the_same(tmp_path):
    source = older(tmp_path / "sft", 50)
    for name in ("a", "b"):
        write_replay([source], tmp_path / name, {"sft": 95})
    a, b = (read_sft(tmp_path / name, "train") for name in ("a", "b"))
    assert a == b and len(a) == 10 and all(len(ids) == 10 and len(set(ids)) == 1 for ids, _ in a)
    assert [ids[0] for ids, _ in a] != list(range(1, 11))
    with pytest.raises(ValueError, match="other"):
        write_replay([tmp_path / "other"], tmp_path / "c", {"sft": 95})


def test_the_kaggle_jobs_write_on_the_gpu_and_build_on_the_cpu(tmp_path):
    gen, claims_job, build = write_honest_bundle("someone", tmp_path, TEACHER)
    meta = {p.name: json.loads((p / "kernel-metadata.json").read_text("utf-8")) for p in (gen, claims_job, build)}
    assert meta["llm-honest-gen"]["enable_gpu"] and not meta["llm-sft-honest"].get("enable_gpu")
    assert {"someone/llm-honest-gen", "someone/llm-honest-claims"} <= set(meta["llm-sft-honest"]["kernel_sources"])
    assert meta["llm-honest-claims"]["enable_gpu"] and "'honest-claims'" in (claims_job / "run.py").read_text("utf-8")
    for path in (gen, claims_job, build):
        compile((path / "run.py").read_text("utf-8"), "run.py", "exec")
    assert "'--revision', 'abc'" in (gen / "run.py").read_text("utf-8")


def test_the_job_command_writes_both_folders(tmp_path, capsys):
    from llmdata.cli import main
    assert main(["make-kaggle-honest", "--username", "u", "--out", str(tmp_path), "--teacher", TEACHER]) == 0
    assert len(capsys.readouterr().out.split()) == 3
