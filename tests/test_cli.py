from __future__ import annotations

import json

import pytest

from llmdata.cli import main
from llmdata.config import SOURCES
from llmdata.tok import file_sha256, load_tokenizer
from tests.fakes import generic_factory


@pytest.fixture()
def tok_path(tiny_tok, tmp_path):
    path = tmp_path / "tokenizer" / "tokenizer.json"
    path.parent.mkdir()
    tiny_tok.save(str(path))
    return path


def _smoke(tok_path, out):
    argv = ["build-chunk", "--chunk", "smoke", "--tokenizer", str(tok_path), "--out", str(out), "--workers", "2"]
    return main(argv, factory=generic_factory)


def test_train_tokenizer_writes_tokenizer_and_sample_stats(tmp_path):
    out = tmp_path / "tok"
    argv = ["train-tokenizer", "--out", str(out), "--sample-chars", "200000", "--vocab-size", "300", "--workers", "2"]
    assert main(argv, factory=generic_factory) == 0
    assert load_tokenizer(out / "tokenizer.json").get_vocab_size() == 300
    stats = json.loads((out / "sample_stats.json").read_text(encoding="utf-8"))
    assert set(stats["chars_per_source"]) == set(SOURCES)
    assert stats["sha256"] == file_sha256(out / "tokenizer.json")
    assert (out / "hf" / "tokenizer_config.json").exists()


def test_train_tokenizer_fails_when_sample_too_small(tmp_path, capsys):
    argv = ["train-tokenizer", "--out", str(tmp_path / "t"), "--sample-chars", "10", "--vocab-size", "5000"]
    assert main(argv, factory=generic_factory) == 1
    assert "too small" in capsys.readouterr().err


def test_build_chunk_smoke_end_to_end(tok_path, tmp_path):
    out = tmp_path / "smoke"
    assert _smoke(tok_path, out) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert [p["source"] for p in manifest["parts"]] == list(SOURCES)
    assert all(p["train_tokens"] > 0 and p["shortfall_tokens"] > 0 for p in manifest["parts"])
    assert manifest["tokenizer_sha256"] == file_sha256(tok_path)


def test_build_chunk_reports_non_empty_output_as_error(tok_path, tmp_path, capsys):
    out = tmp_path / "busy"
    out.mkdir()
    (out / "leftover.bin").write_bytes(b"x")
    assert _smoke(tok_path, out) == 2
    assert "not empty" in capsys.readouterr().err


def test_build_sft_end_to_end_with_exclusion(tok_path, tmp_path):
    out = tmp_path / "sft"
    argv = ["build-sft", "--tokenizer", str(tok_path), "--out", str(out), "--model-name", "Nova",
            "--creator-name", "Tester", "--exclude", "opencodeinstruct", "--workers", "2"]
    assert main(argv, factory=generic_factory) == 0
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert "opencodeinstruct" not in stats["sources"]
    assert stats["excluded"] == ["opencodeinstruct"]
    assert stats["sources"]["identity"]["kept"] == 200


def test_build_sft_rejects_blank_model_name_before_reading(tok_path, tmp_path, capsys):
    calls = []

    def counting_factory(*args):
        calls.append(args)
        return generic_factory(*args)

    argv = ["build-sft", "--tokenizer", str(tok_path), "--out", str(tmp_path / "sft"), "--model-name", " ",
            "--creator-name", "Tester"]
    assert main(argv, factory=counting_factory) == 2
    assert calls == []
    assert "model_name" in capsys.readouterr().err


def test_report_after_build(tok_path, tmp_path):
    out = tmp_path / "smoke"
    assert _smoke(tok_path, out) == 0
    report = tmp_path / "reports" / "report.md"
    argv = ["report", "--tokenizer", str(tok_path), "--chunks", str(out), "--out", str(report)]
    assert main(argv, factory=generic_factory) == 0
    assert report.read_text(encoding="utf-8").startswith("# Data report")


def test_unknown_chunk_is_rejected(tok_path, tmp_path):
    with pytest.raises(SystemExit):
        main(["build-chunk", "--chunk", "nope", "--tokenizer", str(tok_path), "--out", str(tmp_path / "x")])
