from __future__ import annotations

import json

from llmdata.config import PRETRAIN_TARGETS
from llmdata.report import build_report
from llmdata.sft import SftWriter, render_chat
from llmdata.shards import ShardWriter
from llmdata.tok import encode_plain


def _make_chunk(tmp_path, tok, name="c1", sha="abc"):
    chunk_dir = tmp_path / name
    writer = ShardWriter(chunk_dir / "web", "train", 1000)
    for text in ("Hello world.", "Second ```fenced``` doc"):
        writer.add_document(encode_plain(tok, [text])[0])
    [shard] = writer.close()
    manifest = {
        "chunk": name,
        "tokenizer_sha256": sha,
        "parts": [{
            "source": "web",
            "train_tokens": shard.tokens,
            "target_tokens": 100,
            "shortfall_tokens": 100 - shard.tokens,
            "val_tokens": 0,
            "train_tokens_per_second": 5,
            "train_shards": [{"name": shard.name, "tokens": shard.tokens}],
            "train_stats": {
                "chars_kept": 35, "docs_kept": 2, "dropped_license": 0,
                "dropped_empty": 1, "dropped_contaminated": 0,
            },
        }],
    }
    (chunk_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return chunk_dir


def test_report_lists_parts_totals_and_samples(tiny_tok, tmp_path):
    report = build_report([_make_chunk(tmp_path, tiny_tok)], tiny_tok)
    assert report.startswith("# Data report")
    assert "Tokenizer SHA-256: `abc`" in report
    assert "| c1 | web |" in report
    assert "Hello world." in report
    assert "````" in report  # a sample containing ``` gets a longer fence
    for key in PRETRAIN_TARGETS:
        assert f"| {key} |" in report


def test_report_flags_tokenizer_mismatch(tiny_tok, tmp_path):
    chunks = [_make_chunk(tmp_path, tiny_tok, "c1", "abc"), _make_chunk(tmp_path, tiny_tok, "c2", "def")]
    assert "MISMATCH" in build_report(chunks, tiny_tok)


def test_report_includes_sft_section_with_learned_text_marked(tiny_tok, tmp_path):
    sft_dir = tmp_path / "sft"
    writer = SftWriter(sft_dir, "train")
    writer.add(*render_chat(tiny_tok, [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]))
    writer.close()
    stats = {
        "sources": {"chat": {"kept": 1, "tokens": 10, "rows_read": 1}},
        "excluded": [],
        "train_conversations": 1,
        "val_conversations": 0,
        "length_histogram": {"<=256": 1},
    }
    (sft_dir / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    report = build_report([_make_chunk(tmp_path, tiny_tok)], tiny_tok, sft_dir)
    assert "## Chat (SFT) data" in report
    assert "⟦hello<|im_end|>⟧" in report
    assert "| chat | 1 | 10 | rows_read=1 |" in report
