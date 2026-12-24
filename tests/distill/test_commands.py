from __future__ import annotations

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from llmdata.cli import main
from llmdata.distill import commands
from tests.distill.fake_teacher import FakeTeacher
from tests.distill.helpers import numbered_lines, write_code_chunk


def code_chunk(tmp_path, tok, languages=("python",)):
    return write_code_chunk(tmp_path / "chunk", tok, {lang: [numbered_lines(lang, 40)] for lang in languages})


def test_distill_generate_writes_raw_shards(tmp_path, tiny_tok, monkeypatch, capsys):
    monkeypatch.setattr(commands, "make_teacher", lambda args: FakeTeacher())
    tok_path = tmp_path / "tokenizer.json"
    tiny_tok.save(str(tok_path))
    from llmdata.config import CODE_TARGETS
    chunk = code_chunk(tmp_path, tiny_tok, tuple(CODE_TARGETS))
    def argv(out, *extra):
        return ["distill-generate", "--code-chunks", str(chunk), "--tokenizer", str(tok_path), "--out", str(out),
                "--teacher", "Qwen/Qwen3.5-9B", "--revision", "abc", *extra]

    assert main(argv(tmp_path / "out", "--total", "30", "--shard-size", "10")) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["generated"] == 3
    assert main(argv(tmp_path / "test", "--mode", "teacher-test")) == 0
    lines = (tmp_path / "test" / "raw" / "raw-00000.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 150 and all(json.loads(line)["task_type"] == "implement" for line in lines)


def test_generate_refuses_missing_languages_before_loading_the_teacher(tmp_path, tiny_tok, monkeypatch, capsys):
    def never(args):
        raise AssertionError("the teacher must not load")

    monkeypatch.setattr(commands, "make_teacher", never)
    tok_path = tmp_path / "tokenizer.json"
    tiny_tok.save(str(tok_path))
    chunk = code_chunk(tmp_path, tiny_tok, ("python",))
    assert main(["distill-generate", "--code-chunks", str(chunk), "--tokenizer", str(tok_path), "--out",
                 str(tmp_path / "out"), "--teacher", "Qwen/Qwen3.5-9B", "--revision", "abc"]) == 2
    assert "no code shards for" in capsys.readouterr().err


def test_distill_verify_and_build_sft_qwen(tmp_path, tiny_tok, capsys):
    tok_path = tmp_path / "tokenizer.json"
    tiny_tok.save(str(tok_path))
    record = {"index": 0, "kind": "chat", "language": "english", "task_type": "short-fact", "teacher": "T",
              "revision": "R", "conversation": [{"role": "user", "content": "What is rain?"},
                                                {"role": "assistant", "content": "Water from clouds."}]}
    (tmp_path / "gen" / "raw").mkdir(parents=True)
    (tmp_path / "gen" / "raw" / "raw-00000.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    (tmp_path / "gen" / "raw" / "meta.json").write_text(json.dumps({"teacher": "T"}), encoding="utf-8")
    assert main(["distill-verify", "--raw", str(tmp_path / "gen"), "--out", str(tmp_path / "checked")]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["stopped"] == "complete"
    assert main(["distill-finalize", "--raw", str(tmp_path / "gen"), "--checked", str(tmp_path / "checked"),
                 "--tokenizer", str(tok_path), "--out", str(tmp_path / "verified")]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["kept"] == 1
    assert main(["build-sft-qwen", "--verified", str(tmp_path / "verified"), "--tokenizer", str(tok_path),
                 "--out", str(tmp_path / "sft")], factory=_empty_benchmarks(tmp_path)) == 0
    stats = json.loads((tmp_path / "sft" / "stats.json").read_text(encoding="utf-8"))
    assert stats["train_conversations"] + stats["val_conversations"] == 1 and "identity" not in stats["sources"]


def _empty_benchmarks(tmp_path):
    """A source factory whose benchmark files hold one harmless row each."""
    from llmdata.sources import local_source_factory

    folder = tmp_path / "bench"
    folder.mkdir()
    table = pa.table({column: ["unrelated text"] for column in ("prompt", "canonical_solution", "text", "code")})
    for name in ("openai_humaneval", "full", "sanitized"):
        (folder / name).mkdir()
        pq.write_table(table, folder / name / "data.parquet")
    return local_source_factory(folder)


def test_distill_sandbox_test_exit_code(monkeypatch, capsys):
    assert main(["distill-sandbox-test", "--languages", "python", "sql"]) == 0
    assert "python: ok" in capsys.readouterr().out
    import llmdata.distill.sandbox as sandbox

    monkeypatch.setattr(sandbox, "sandbox_self_test",
                        lambda languages=None, run=None: {"python": "good program: missing_toolchain"})
    assert main(["distill-sandbox-test"]) == 1


def test_make_kaggle_distill(tmp_path, capsys):
    assert main(["make-kaggle-distill", "--username", "someone", "--out", str(tmp_path), "--candidate",
                 "Qwen/Qwen3.5-9B@aaa", "--teacher", "Qwen/Qwen3.5-9B@aaa", "--total", "1000"]) == 0
    script = (tmp_path / "kernels" / "llm-distill-gen-b" / "run.py").read_text(encoding="utf-8")
    assert "'--total', '1000'" in script
    assert main(["make-kaggle-distill", "--username", "someone", "--out", str(tmp_path / "x"),
                 "--candidate", "no-revision"]) == 2
    assert "MODEL@REVISION" in capsys.readouterr().err


def test_generation_records_sampling_in_the_run_identity(tmp_path, tiny_tok, monkeypatch):
    monkeypatch.setattr(commands, "make_teacher", lambda args: FakeTeacher())
    tok_path = tmp_path / "tokenizer.json"
    tiny_tok.save(str(tok_path))
    from llmdata.config import CODE_TARGETS
    chunk = code_chunk(tmp_path, tiny_tok, tuple(CODE_TARGETS))
    assert main(["distill-generate", "--code-chunks", str(chunk), "--tokenizer", str(tok_path), "--out",
                 str(tmp_path / "out"), "--teacher", "Q", "--revision", "r", "--total", "4", "--temperature", "0.6"]) == 0
    meta = json.loads((tmp_path / "out" / "raw" / "meta.json").read_text(encoding="utf-8"))
    assert meta["temperature"] == 0.6 and meta["shard_size"] == commands.SHARD_SIZE == 500
    # Shards written with different prompts must not be mixed in one run.
    from llmdata.distill.templates import PROMPT_VERSION

    assert meta["prompt_version"] == PROMPT_VERSION


def test_checking_first_self_tests_the_languages_it_will_run(tmp_path, monkeypatch):
    import llmdata.distill.sandbox as sandbox
    from llmdata.distill.verify import ToolchainError

    seen = []
    monkeypatch.setattr(sandbox, "sandbox_self_test",
                        lambda languages=None, run=None: seen.append(languages) or {"go": "good program: fail"})
    record = {"index": 0, "kind": "code", "language": "go", "task_type": "implement", "teacher": "T",
              "revision": "R", "output": "x"}
    (tmp_path / "gen" / "raw").mkdir(parents=True)
    (tmp_path / "gen" / "raw" / "raw-00000.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    (tmp_path / "gen" / "raw" / "meta.json").write_text(json.dumps({"teacher": "T"}), encoding="utf-8")
    with pytest.raises(ToolchainError, match="go"):
        main(["distill-verify", "--raw", str(tmp_path / "gen"), "--out", str(tmp_path / "checked")])
    assert seen == [["go"]]


def test_text_only_reaches_the_teacher_and_the_kaggle_jobs(tmp_path, tiny_tok, monkeypatch):
    seen = []
    monkeypatch.setattr(commands, "make_teacher", lambda args: seen.append(args.text_only) or FakeTeacher())
    tok_path = tmp_path / "tokenizer.json"
    tiny_tok.save(str(tok_path))
    from llmdata.config import CODE_TARGETS
    chunk = code_chunk(tmp_path, tiny_tok, tuple(CODE_TARGETS))
    assert main(["distill-generate", "--code-chunks", str(chunk), "--tokenizer", str(tok_path), "--out",
                 str(tmp_path / "out"), "--teacher", "Q", "--revision", "r", "--total", "4", "--text-only"]) == 0
    assert seen == [True]
    meta = json.loads((tmp_path / "out" / "raw" / "meta.json").read_text(encoding="utf-8"))
    assert "text_only" not in meta  # memory layout only; the trial's shards stay reusable
    assert main(["make-kaggle-distill", "--username", "someone", "--out", str(tmp_path / "k"), "--candidate",
                 "Qwen/Qwen3.5-9B@aaa", "--teacher", "Qwen/Qwen3.5-9B@aaa", "--text-only"]) == 0
    assert "'--text-only'" in (tmp_path / "k" / "kernels" / "llm-distill-gen-a" / "run.py").read_text(encoding="utf-8")
