from __future__ import annotations

import json
from dataclasses import asdict

import jax
import pytest

import nova.exam.engine as engine_module
from nova.cli import main
from nova.config import NOVA_TINY
from nova.exam.questions import ExamItem
from nova.export_hf import export_hf
from nova.kaggle import write_exam_bundle
from nova.model import init_params

QUESTIONS = [ExamItem("gsm8k/0", "gsm8k", "What is 2 + 3?", reference="5"),
             ExamItem("chat/self-who", "chat", "Who are you?", reference="Says it is Nova")]


@pytest.fixture(scope="module")
def frozen_tiny(tmp_path_factory, tiny_tok):
    """A tiny Nova version as the exam finds it in a frozen dataset: the converted folder plus session.json."""
    root = tmp_path_factory.mktemp("frozen")
    export_hf(init_params(NOVA_TINY, jax.random.PRNGKey(0)), NOVA_TINY, root / "v1")
    (root / "v1" / "session.json").write_text(json.dumps({"end_step": 7419, "best": {"step": 7419}}),
                                              encoding="utf-8")
    tiny_tok.save(str(root / "tokenizer.json"))
    questions = root / "questions.jsonl"
    questions.write_text("".join(json.dumps(asdict(q)) + "\n" for q in QUESTIONS), encoding="utf-8")
    return root


def exam_args(root, out, engines="reference"):
    return ["exam", "--version", f"nova-chat-v1={root / 'v1'}", "--tokenizer", str(root / "tokenizer.json"),
            "--out", str(out), "--engines", engines, "--questions", str(root / "questions.jsonl"), "--max-new", "4"]


def test_the_exam_command_grades_a_frozen_version(frozen_tiny, tmp_path):
    assert main(exam_args(frozen_tiny, tmp_path / "exam")) == 0
    report = json.loads((tmp_path / "exam" / "report.json").read_text(encoding="utf-8"))
    version = report["versions"]["nova-chat-v1"]
    assert report["scored"] is True and version["info"]["end_step"] == 7419
    assert version["info"]["best"] == {"step": 7419}
    assert version["scores"]["gsm8k"]["total"] == 1 and len(version["items"]) == 2
    assert (tmp_path / "exam" / "report.md").exists() and (tmp_path / "exam" / "chat-answers.jsonl").exists()


def test_no_agreeing_engine_means_an_unscored_report_and_a_failed_run(frozen_tiny, tmp_path, monkeypatch):
    def broken(model_dir):
        raise RuntimeError("no GPU here")

    monkeypatch.setitem(engine_module.ENGINES, "vllm", broken)
    assert main(exam_args(frozen_tiny, tmp_path / "exam", engines="vllm")) == 1
    report = json.loads((tmp_path / "exam" / "report.json").read_text(encoding="utf-8"))
    assert report["scored"] is False and "no GPU here" in report["reasons"][0]


def test_the_kaggle_exam_job_runs_on_the_gpu_with_the_frozen_versions(tmp_path):
    [job_dir] = write_exam_bundle("your-kaggle-name", tmp_path, ["nova-chat-v1"])
    meta = json.loads((job_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "your-kaggle-name/nova-exam" and meta["enable_gpu"] is True and meta["enable_tpu"] is False
    assert meta["dataset_sources"] == ["your-kaggle-name/llmdata-code", "your-kaggle-name/nova-chat-v1"]
    assert meta["kernel_sources"] == ["your-kaggle-name/llm-tokenizer"]
    script = (job_dir / "run.py").read_text(encoding="utf-8")
    assert "[nova,distill-gpu]" in script and "nova-chat-v1" in script and '"exam"' in script


def test_a_kaggle_exam_job_refuses_a_training_job_as_a_version(tmp_path):
    with pytest.raises(ValueError, match="frozen"):
        write_exam_bundle("your-kaggle-name", tmp_path, ["nova-chat-b"])


def test_the_report_says_which_engine_graded_each_version(frozen_tiny, tmp_path):
    assert main(exam_args(frozen_tiny, tmp_path / "exam")) == 0
    report = json.loads((tmp_path / "exam" / "report.json").read_text(encoding="utf-8"))
    info = report["versions"]["nova-chat-v1"]["info"]
    assert info["engine"] == "reference" and info["refused"] == [] and "numpy" in info["libraries"]
    assert report["trial"] is True  # --questions and --max-new make a trial, not exam v1


def test_a_refusal_names_the_version(frozen_tiny, tmp_path, monkeypatch):
    def broken(model_dir):
        raise RuntimeError("no GPU here")

    monkeypatch.setitem(engine_module.ENGINES, "vllm", broken)
    assert main(exam_args(frozen_tiny, tmp_path / "exam", engines="vllm")) == 1
    report = json.loads((tmp_path / "exam" / "report.json").read_text(encoding="utf-8"))
    assert report["reasons"][0].startswith("nova-chat-v1: vllm:")


def test_the_kaggle_exam_job_sets_up_the_sandbox_user_and_removes_torchaudio(tmp_path):
    from llmdata.distill.kaggle import GPU_SETUP, SANDBOX_SETUP

    [job_dir] = write_exam_bundle("your-kaggle-name", tmp_path, ["nova-chat-v1"])
    script = (job_dir / "run.py").read_text(encoding="utf-8")
    assert SANDBOX_SETUP in script and GPU_SETUP[0] in script and "shell=True" in script
    assert "--limit" not in script


def test_a_smoke_exam_job_asks_a_few_short_questions(tmp_path):
    [job_dir] = write_exam_bundle("your-kaggle-name", tmp_path, ["nova-chat-v1"], smoke=True)
    script = (job_dir / "run.py").read_text(encoding="utf-8")
    assert "['--limit', '3', '--max-new', '128']" in script
