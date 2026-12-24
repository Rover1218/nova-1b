from __future__ import annotations

import itertools
import json

import pytest

from llmdata.distill.generate import TeacherInfo, generate_records, run_generation, shard_name
from llmdata.distill.prompts import PromptSpec
from tests.distill.fake_teacher import FakeTeacher

INFO = TeacherInfo("Qwen/Qwen3.5-9B", "abc123")
RUN = {"teacher": "Qwen/Qwen3.5-9B", "revision": "abc123", "seed": 1}


def specs(start: int, stop: int) -> list[PromptSpec]:
    """Even indexes are coding prompts, odd ones chat; index 3 is a three-turn chat."""
    return [PromptSpec(i, "code", "python", "implement", "x = 1") if i % 2 == 0 else
            PromptSpec(i, "chat", "english", "short-fact", "gravity", persona="a student", turns=3 if i == 3 else 1)
            for i in range(start, stop)]


def test_records_keep_their_prompt_teacher_and_output_in_index_order():
    records = generate_records(specs(0, 4), FakeTeacher(), INFO)
    assert [r["index"] for r in records] == [0, 1, 2, 3]
    code, chat = records[0], records[1]
    assert code["kind"] == "code" and "<solution>" in code["output"] and code["teacher"] == "Qwen/Qwen3.5-9B"
    assert chat["conversation"] == [{"role": "user", "content": "What is gravity?"},
                                    {"role": "assistant",
                                     "content": "Gravity is the force that pulls masses toward each other."}]
    assert chat["revision"] == "abc123"


def test_follow_up_turns_alternate_user_and_assistant():
    conversation = generate_records(specs(3, 4), FakeTeacher(), INFO)[0]["conversation"]
    assert [m["role"] for m in conversation] == ["user", "assistant"] * 3
    assert conversation[2]["content"] == "Can you give an example?"


def test_the_teacher_is_called_in_batches_not_per_prompt():
    teacher = FakeTeacher()
    generate_records(specs(0, 8), teacher, INFO)
    assert teacher.batches == [4, 4, 4, 1, 1, 1, 1]  # code; chat turn 1 (q, a); turns 2-3 of index 3


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_generation_writes_numbered_shards(tmp_path):
    result = run_generation(tmp_path, [], 10, 4, specs, FakeTeacher(), INFO, RUN, deadline=float("inf"))
    timing = result.pop("seconds")  # how long the shards took: real time here, checked with a fake clock elsewhere
    assert result == {"copied": 0, "generated": 3, "stopped": "complete", "shards_present": 3} and timing >= 0
    assert [r["index"] for r in read(tmp_path / "raw" / shard_name(2))] == [8, 9]


def test_a_new_session_copies_the_partner_shards_and_continues(tmp_path):
    clock = itertools.count()
    first = run_generation(tmp_path / "a", [], 10, 4, specs, FakeTeacher(), INFO, RUN, deadline=1,
                           clock=lambda: next(clock))
    assert (first["generated"], first["stopped"]) == (1, "time_budget")
    teacher = FakeTeacher()
    second = run_generation(tmp_path / "b", [tmp_path / "a"], 10, 4, specs, teacher, INFO, RUN, deadline=float("inf"))
    assert (second["copied"], second["generated"], second["shards_present"]) == (1, 2, 3)
    assert read(tmp_path / "b" / "raw" / shard_name(0)) == read(tmp_path / "a" / "raw" / shard_name(0))


def test_a_finished_run_generates_nothing_more(tmp_path):
    run_generation(tmp_path, [], 4, 4, specs, FakeTeacher(), INFO, RUN, deadline=float("inf"))
    teacher = FakeTeacher()
    assert run_generation(tmp_path, [], 4, 4, specs, teacher, INFO, RUN, deadline=float("inf"))["generated"] == 0
    assert teacher.batches == []


@pytest.mark.parametrize(("total", "size"), [(0, 4), (4, 0)])
def test_sizes_must_be_positive(tmp_path, total, size):
    with pytest.raises(ValueError, match="positive"):
        run_generation(tmp_path, [], total, size, specs, FakeTeacher(), INFO, RUN, deadline=1.0)


def test_a_leftover_partial_shard_is_regenerated_not_used(tmp_path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "raw-00000.partial").write_text("half a shard", encoding="utf-8")
    result = run_generation(tmp_path, [], 4, 4, specs, FakeTeacher(), INFO, RUN, deadline=float("inf"))
    assert result["generated"] == 1 and not (tmp_path / "raw" / "raw-00000.partial").exists()
    assert [r["index"] for r in read(tmp_path / "raw" / shard_name(0))] == [0, 1, 2, 3]


def test_shards_from_a_different_run_are_refused(tmp_path):
    run_generation(tmp_path / "a", [], 4, 4, specs, FakeTeacher(), INFO, RUN, deadline=float("inf"))
    other = {**RUN, "revision": "def456"}
    with pytest.raises(ValueError, match="different run"):
        run_generation(tmp_path / "b", [tmp_path / "a"], 8, 4, specs, FakeTeacher(), INFO, other, deadline=float("inf"))
    with pytest.raises(ValueError, match="different run"):
        run_generation(tmp_path / "a", [], 8, 4, specs, FakeTeacher(), INFO, other, deadline=float("inf"))


def test_a_teacher_that_drops_answers_is_an_error():
    def lossy(conversations, max_tokens=None):
        return FakeTeacher()(conversations, max_tokens)[:-1]

    with pytest.raises(RuntimeError, match="3 answers for 4 requests"):
        generate_records(specs(0, 8), lossy, INFO)


def test_code_answers_get_more_room_than_chat_answers():
    teacher = FakeTeacher()
    generate_records(specs(0, 2), teacher, INFO)
    assert teacher.max_tokens == [INFO.code_max_tokens, INFO.chat_max_tokens, INFO.chat_max_tokens]
    assert INFO.code_max_tokens > INFO.chat_max_tokens


def test_truncated_answers_are_marked():
    records = generate_records(specs(0, 4), FakeTeacher(truncated=True), INFO)
    assert all(record["truncated"] for record in records)
    assert not any(record["truncated"] for record in generate_records(specs(0, 4), FakeTeacher(), INFO))


def test_partner_shards_without_a_run_identity_are_refused(tmp_path):
    (tmp_path / "a" / "raw").mkdir(parents=True)
    (tmp_path / "a" / "raw" / "raw-00000.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="meta.json"):
        run_generation(tmp_path / "b", [tmp_path / "a"], 8, 4, specs, FakeTeacher(), INFO, RUN, deadline=float("inf"))


def test_a_shard_is_not_started_when_it_would_overrun_the_deadline(tmp_path):
    clock = iter([0, 10, 10, 10, 10])  # the first shard takes 10; a second would end past the deadline of 20
    result = run_generation(tmp_path, [], 12, 4, specs, FakeTeacher(), INFO, RUN, deadline=20,
                            clock=lambda: next(clock))
    assert (result["generated"], result["stopped"]) == (1, "time_budget")


def test_the_vllm_teacher_caps_how_many_answers_it_writes_at_once(monkeypatch):
    # On a T4, Qwen 3.5's Mamba-style cache had 152 slots; vLLM's default of 256 sequences refused to start.
    import sys
    import types

    from llmdata.distill.generate import MAX_NUM_SEQS, VllmTeacher

    seen = {}
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = lambda **kwargs: seen.update(kwargs)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    VllmTeacher("Qwen/Qwen3.5-9B", "abc123", tensor_parallel=2)
    assert seen["max_num_seqs"] == MAX_NUM_SEQS <= 128


def test_the_teacher_writes_128_answers_at_once_as_the_speed_test_chose():
    # Speed test 2026-10-24: 128 at once ran on 3 GiB without crashing; 4 and 4.5 GiB ran out of memory.
    from llmdata.distill.generate import MAX_NUM_SEQS, TEXT_ONLY_KV_CACHE_BYTES

    assert (MAX_NUM_SEQS, TEXT_ONLY_KV_CACHE_BYTES) == (128, 3 * 1024**3)


def test_the_vllm_teacher_can_skip_the_image_part_of_a_vision_model(monkeypatch):
    # Qwen3.5 reserves about 1.9 GB per T4 for images we never send; text-only gives it to the KV cache.
    import sys
    import types

    from llmdata.distill.generate import VllmTeacher

    calls = []
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    VllmTeacher("Qwen/Qwen3.5-9B", "abc123", text_only=True)
    VllmTeacher("Qwen/Qwen3-8B", "def456")
    assert calls[0]["limit_mm_per_prompt"] == {"image": 0, "video": 0}
    assert "limit_mm_per_prompt" not in calls[1]  # text-only models reject the option


def test_text_only_pins_the_kv_cache_below_what_vllm_would_take(monkeypatch):
    # vLLM sized it from a profile that underestimated real long prompts: 3.6 GiB of KV cache left 163 MiB free
    # on each T4 and the confirmation run hit "memory allocation failed with OOM". 3 GiB leaves ~0.6 GiB more.
    import sys
    import types

    from llmdata.distill.generate import TEXT_ONLY_KV_CACHE_BYTES, VllmTeacher

    calls = []
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    VllmTeacher("Qwen/Qwen3.5-9B", "abc123", text_only=True)
    VllmTeacher("Qwen/Qwen3-8B", "def456")
    assert calls[0]["kv_cache_memory_bytes"] == TEXT_ONLY_KV_CACHE_BYTES <= 3 * 1024**3
    assert "kv_cache_memory_bytes" not in calls[1]  # with the image memory reserved, vLLM's own sizing had room


def test_the_kv_cache_size_and_answers_at_once_can_be_chosen(monkeypatch):
    import sys
    import types

    from llmdata.distill.generate import VllmTeacher

    calls = []
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    VllmTeacher("Qwen/Qwen3.5-9B", "abc123", text_only=True, kv_cache_bytes=4 * 1024**3, max_num_seqs=128)
    assert (calls[0]["kv_cache_memory_bytes"], calls[0]["max_num_seqs"]) == (4 * 1024**3, 128)


def test_a_session_reports_how_long_it_spent_writing(tmp_path):
    clock = iter([0, 7, 7, 12])  # shard 0 takes 7 seconds, shard 1 takes 5
    result = run_generation(tmp_path, [], 8, 4, specs, FakeTeacher(), INFO, RUN, deadline=float("inf"),
                            clock=lambda: next(clock))
    assert (result["generated"], result["seconds"]) == (2, 12)


class FakeTokenizer:
    def apply_chat_template(self, conversation, tokenize=False, **kwargs):
        return "".join(m["content"] for m in conversation)

    def encode(self, text, add_special_tokens=False):
        return [0] * len(text)


def test_answers_report_progress_every_few_minutes_not_only_per_shard(monkeypatch):
    # A shard takes ~33 minutes and printed nothing until it ended, so a working run looked frozen and was cancelled.
    import sys
    import types

    from llmdata.distill.generate import PROGRESS_SECONDS, VllmTeacher

    seen = {}

    class FakeLLM:
        def __init__(self, **kwargs):
            pass

        def get_tokenizer(self):
            return FakeTokenizer()

        def chat(self, conversations, params, **kwargs):
            seen.update(kwargs)
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="ok", finish_reason="stop")])
                    for _ in conversations]

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = FakeLLM
    fake_vllm.SamplingParams = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    VllmTeacher("m", "r")([[{"role": "user", "content": "hi"}]], max_tokens=10)
    bar = seen["use_tqdm"](total=3, desc="Processed prompts", dynamic_ncols=True, postfix="")  # as vLLM calls it
    try:
        assert bar.mininterval == PROGRESS_SECONDS and 60 <= PROGRESS_SECONDS <= 600
    finally:
        bar.close()


def test_a_prompt_too_long_for_the_teacher_is_skipped_instead_of_ending_the_session(monkeypatch):
    import sys
    import types

    from llmdata.distill.generate import VllmTeacher

    class FakeLLM:
        def __init__(self, **kwargs):
            self.calls = []

        def get_tokenizer(self):
            return FakeTokenizer()

        def chat(self, conversations, params, **kwargs):
            self.calls.append((conversations, params))
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="ok", finish_reason="stop")])
                    for _ in conversations]

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = FakeLLM
    fake_vllm.SamplingParams = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    teacher = VllmTeacher("m", "r", max_model_len=1_000)
    short, medium, huge = ([{"role": "user", "content": "x" * n}] for n in (100, 900, 2_000))
    out = teacher([short, huge, medium], max_tokens=500)
    assert [c.text for c in out] == ["ok", "", "ok"] and out[1].truncated and not out[0].truncated
    sent, params = teacher._llm.calls[0]
    assert len(sent) == 2 and [p["max_tokens"] for p in params] == [500, 100]  # the medium prompt gets less room
