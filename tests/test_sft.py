from __future__ import annotations

import json

import pytest

from llmdata.config import IM_START_ID, SftSourceSpec
from llmdata.sft import (
    SftContext,
    SftWriter,
    build_sft,
    identity_conversations,
    keep_row,
    read_sft,
    render_chat,
    to_messages,
)
from llmdata.textclean import benchmark_lines
from llmdata.tok import decode
from tests.fakes import BENCH_TEXT, FakeSource, factory_for


def _masked_text(tok, ids, mask):
    return decode(tok, [i for i, m in zip(ids, mask) if m])


def test_render_matches_chatml_text_exactly(tiny_tok):
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    ids, mask = render_chat(tiny_tok, messages)
    assert len(ids) == len(mask)
    assert decode(tiny_tok, ids) == (
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\nhello<|im_end|>\n"
    )


def test_mask_covers_only_assistant_content_and_its_end(tiny_tok):
    messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "A2"},
    ]
    ids, mask = render_chat(tiny_tok, messages)
    assert _masked_text(tiny_tok, ids, mask) == "A1<|im_end|>A2<|im_end|>"
    assert all(m == 0 for i, m in zip(ids, mask) if i == IM_START_ID)


@pytest.mark.parametrize(
    ("row", "fmt", "expected_roles"),
    [
        ({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}, "messages",
         ["user", "assistant"]),
        ({"input": "q", "output": "a"}, "input_output", ["user", "assistant"]),
        ({"instruction": "q", "output": "a"}, "instruction_output", ["user", "assistant"]),
    ],
)
def test_to_messages_supports_each_format(row, fmt, expected_roles):
    assert [m["role"] for m in to_messages(row, fmt)] == expected_roles


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user", "content": "only user"}],
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "  "}],
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": None}],
        [{"role": "tool", "content": "x"}, {"role": "assistant", "content": "a"}],
        [{"role": "user", "content": "q"}, {"role": "user", "content": "q"}],
        [{"role": "user", "content": "q"}, {"role": "system", "content": "s"},
         {"role": "assistant", "content": "a"}],
        [],
    ],
)
def test_invalid_conversations_are_rejected(messages):
    assert to_messages({"messages": messages}, "messages") is None


def test_unknown_format_is_an_error():
    with pytest.raises(ValueError):
        to_messages({}, "csv")


@pytest.mark.parametrize(("name", "creator"), [("", "Tester"), ("Nova", "  ")])
def test_identity_requires_both_names(name, creator):
    with pytest.raises(ValueError, match="model_name"):
        identity_conversations(name, creator)


def test_identity_has_200_conversations_naming_model_and_creator():
    conversations = identity_conversations("Nova", "Tester")
    assert len(conversations) == 200
    assert all("Nova" in c[1]["content"] and "Tester" in c[1]["content"] for c in conversations)


def test_keep_row_is_deterministic_and_close_to_rate():
    kept = [keep_row("src", i, 0.3) for i in range(10_000)]
    assert kept == [keep_row("src", i, 0.3) for i in range(10_000)]
    assert 2_700 < sum(kept) < 3_300
    assert all(keep_row("src", i, 1.0) for i in range(100))


def test_sft_writer_round_trips_and_validates(tmp_path):
    writer = SftWriter(tmp_path, "train")
    writer.add([5, 6, 7], [0, 1, 1])
    writer.add([8], [1])
    with pytest.raises(ValueError):
        writer.add([1, 2], [1])
    with pytest.raises(ValueError):
        writer.add([1], [2])
    assert writer.close() == 2
    assert read_sft(tmp_path, "train") == [([5, 6, 7], [0, 1, 1]), ([8], [1])]
    assert read_sft(tmp_path, "train", limit=1) == [([5, 6, 7], [0, 1, 1])]


CHAT = SftSourceSpec("chat", "fake/chat", "rev", ("c/*.parquet",), fmt="messages")
CODE = SftSourceSpec("code", "fake/code", "rev", ("k/*.parquet",), fmt="input_output", max_rows=2, min_test_score=1.0)
SKIP = SftSourceSpec("skip", "fake/skip", "rev", ("s/*.parquet",), fmt="instruction_output")
CHAT_ROWS = [
    {"messages": [{"role": "user", "content": "Hi there"}, {"role": "assistant", "content": "Hello!"}]},
    {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Q"},
                  {"role": "assistant", "content": "A"}]},
    {"messages": [{"role": "user", "content": "only user"}]},
    {"messages": [{"role": "user", "content": BENCH_TEXT}, {"role": "assistant", "content": "ok"}]},
    {"messages": [{"role": "user", "content": "long"}, {"role": "assistant", "content": "word " * 400}]},
]
CODE_ROWS = [{"input": "Write add", "output": "def add(a, b): return a + b", "average_test_score": 0.5}] + [
    {"input": f"Write f{i}", "output": f"def f{i}(): return {i}", "average_test_score": 1.0} for i in range(3)
]


@pytest.fixture()
def sft_ctx(tiny_tok):
    sources = {
        "fake/chat": FakeSource({"c/a.parquet": CHAT_ROWS}),
        "fake/code": FakeSource({"k/a.parquet": CODE_ROWS}),
        "fake/skip": FakeSource({"s/a.parquet": [{"instruction": "x", "output": "y"}]}),
    }
    return SftContext(
        tokenizer=tiny_tok, contamination=benchmark_lines([BENCH_TEXT]),
        source_factory=factory_for(sources), workers=2, max_tokens=400,
    )


def test_build_sft_end_to_end(sft_ctx, tmp_path):
    stats = build_sft((CHAT, CODE, SKIP), sft_ctx, tmp_path / "sft", "Nova", "Tester", exclude=frozenset({"skip"}))
    assert stats["sources"]["chat"] == {
        "rows_read": 5, "kept": 2, "tokens": stats["sources"]["chat"]["tokens"],
        "invalid": 1, "contaminated": 1, "too_long": 1,
    }
    assert stats["sources"]["code"]["low_test_score"] == 1
    assert stats["sources"]["code"]["kept"] == 2
    assert stats["sources"]["code"]["rows_read"] == 3
    assert "skip" not in stats["sources"]
    assert stats["sources"]["identity"]["kept"] == 200
    assert stats["train_conversations"] + stats["val_conversations"] == 204
    assert json.loads((tmp_path / "sft" / "stats.json").read_text(encoding="utf-8")) == stats
    for prefix in ("train", "val"):
        for ids, mask in read_sft(tmp_path / "sft", prefix):
            assert len(ids) == len(mask) <= 400 and sum(mask) > 0


def test_build_sft_scrubs_personal_data_from_conversations(tiny_tok, tmp_path):
    row = {"messages": [{"role": "user", "content": "Email me at jane@example.com"},
                        {"role": "assistant", "content": "Sure, I'll write to jane@example.com."}]}
    ctx = SftContext(tokenizer=tiny_tok, contamination=frozenset(),
                     source_factory=factory_for({"fake/chat": FakeSource({"c/a.parquet": [row]})}), workers=1)
    stats = build_sft((CHAT,), ctx, tmp_path / "sft", "Nova", "Tester")
    assert stats["sources"]["chat"]["pii_replaced"] == 2
    texts = [decode(tiny_tok, ids) for prefix in ("train", "val") for ids, _ in read_sft(tmp_path / "sft", prefix)]
    assert any("Email me at <EMAIL>" in text and "write to <EMAIL>." in text for text in texts)
    assert not any("jane@example.com" in text for text in texts)


def test_build_sft_rejects_unknown_exclusions(sft_ctx, tmp_path):
    with pytest.raises(ValueError, match="unknown"):
        build_sft((CHAT,), sft_ctx, tmp_path / "sft", "Nova", "Tester", exclude=frozenset({"typo"}))


def test_build_sft_fails_fast_without_names(sft_ctx, tmp_path):
    with pytest.raises(ValueError, match="model_name"):
        build_sft((CHAT,), sft_ctx, tmp_path / "sft", "", "Tester")
    assert not (tmp_path / "sft").exists()


def test_build_sft_can_skip_identity_for_a_second_dataset(tmp_path, tiny_tok):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from llmdata.config import QWEN_DISTILL
    from llmdata.sources import local_source_factory

    folder = tmp_path / "in" / "verified"
    folder.mkdir(parents=True)
    rows = [{"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]}
            for i in range(5)]
    pq.write_table(pa.Table.from_pylist(rows), folder / "verified-00000.parquet")
    ctx = SftContext(tokenizer=tiny_tok, contamination=frozenset(), source_factory=local_source_factory(tmp_path / "in"))
    stats = build_sft((QWEN_DISTILL,), ctx, tmp_path / "out", "", "", include_identity=False)
    assert stats["train_conversations"] + stats["val_conversations"] == 5
    assert "identity" not in stats["sources"] and stats["sources"]["qwen-distill"]["kept"] == 5
