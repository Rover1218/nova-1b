from __future__ import annotations

import json

from nova.cli import main

TINY = ["--model", "nova-tiny", "--preset", "debug"]


def test_train_then_eval_then_sample(corpus, tmp_path, tiny_tok, capsys):
    out = tmp_path / "out"
    code = main(["train", "--data", str(corpus), "--out", str(out), "--max-steps", "2",
                 "--total-steps", "40", "--anneal-start", "35", "--data-offset", "1", *TINY])
    assert code == 0
    session = json.loads((out / "session.json").read_text(encoding="utf-8"))
    assert (session["end_step"], session["stop_reason"], session["data_offset"]) == (2, "max_steps", 1)

    capsys.readouterr()
    assert main(["eval", "--params", str(out / "nova-params-bf16"), "--data", str(corpus),
                 "--total-steps", "40", "--anneal-start", "35", *TINY]) == 0
    losses = json.loads(capsys.readouterr().out)
    assert set(losses["groups"]) == {"code", "web", "textbooks", "math"}

    tokenizer = tmp_path / "tokenizer.json"
    tiny_tok.save(str(tokenizer))
    assert main(["sample", "--params", str(out / "nova-params-bf16"), "--tokenizer", str(tokenizer),
                 "--prompt", "def add(a, b):", "--max-new", "4", *TINY]) == 0
    assert "--- def add(a, b):" in capsys.readouterr().out


def test_bench_prints_json(corpus, capsys):
    assert main(["bench", "--data", str(corpus), "--phase", "main", "--steps", "1", *TINY]) == 0
    assert json.loads(capsys.readouterr().out)["seq_len"] == 128


def test_bench_runs_the_compute_layout_it_was_given(corpus, capsys):
    assert main(["bench", "--data", str(corpus), "--phase", "main", "--steps", "1", "--compute", "main=4096",
                 *TINY]) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["micro_batches"], result["micro_rows"]) == (1, 32)


def test_make_kaggle_train_bakes_the_overrides_into_every_job(tmp_path, capsys):
    assert main(["make-kaggle-train", "--username", "someone", "--out", str(tmp_path),
                 "--total-steps", "64000", "--anneal-start", "54500"]) == 0
    script = (tmp_path / "kernels" / "nova-train-a" / "run.py").read_text(encoding="utf-8")
    for expected in ("'--model', 'nova-1b'", "'--preset', 'full'", "'--total-steps', '64000'",
                     "'--anneal-start', '54500'"):
        assert expected in script


def test_invalid_overrides_fail_before_any_job_is_written(tmp_path, capsys):
    assert main(["make-kaggle-train", "--username", "someone", "--out", str(tmp_path / "jobs"),
                 "--anneal-start", "70000"]) == 2
    assert "error:" in capsys.readouterr().err
    assert not (tmp_path / "jobs").exists()


def test_resuming_without_a_checkpoint_exits_with_an_error(corpus, tmp_path, capsys):
    code = main(["train", "--data", str(corpus), "--out", str(tmp_path / "out"),
                 "--resume-from", str(tmp_path / "nothing"), *TINY])
    assert code == 2
    assert "no finished checkpoint" in capsys.readouterr().err


def test_make_kaggle_train_refuses_a_micro_batch_that_cannot_fill_8_tpu_chips(tmp_path, capsys):
    assert main(["make-kaggle-train", "--username", "someone", "--out", str(tmp_path / "jobs"),
                 "--micro-tokens", "16384"]) == 2
    assert "anneal-long" in capsys.readouterr().err
    assert not (tmp_path / "jobs").exists()


def test_make_kaggle_train_passes_a_data_offset_to_training(tmp_path):
    assert main(["make-kaggle-train", "--username", "someone", "--out", str(tmp_path), "--data-offset", "2"]) == 0
    script = (tmp_path / "kernels" / "nova-train-b" / "run.py").read_text(encoding="utf-8")
    assert "'--data-offset', '2'" in script


def test_make_kaggle_chat_writes_the_jobs_with_the_mix(tmp_path, capsys):
    assert main(["make-kaggle-chat", "--username", "someone", "--out", str(tmp_path), "--init-source",
                 "nova-train-a", "--mix", "sft=1"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 5
    script = (tmp_path / "kernels" / "nova-chat-a-start" / "run.py").read_text(encoding="utf-8")
    assert "'--mix', 'sft=1'" in script and "'--init-from', '/kaggle/input'" in script


def test_make_kaggle_chat_refuses_a_malformed_mix(tmp_path, capsys):
    assert main(["make-kaggle-chat", "--username", "someone", "--out", str(tmp_path), "--init-source",
                 "nova-train-a", "--mix", "sft"]) == 2
    assert "NAME=TIMES" in capsys.readouterr().err
