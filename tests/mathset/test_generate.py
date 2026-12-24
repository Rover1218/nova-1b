from __future__ import annotations

import json
import subprocess

import pytest

from llmdata.mathset.generate import Attempt, KaggleUploader, run_math_generation
from llmdata.mathset.problems import Problem

META = {"model": "m", "revision": "r", "temperature": 0.6, "top_p": 0.95, "max_tokens": 64, "seed": 7,
        "shard_size": 2, "instruction": "i"}


def problems(n, source="gsm8k", prefix="Q"):
    return [Problem(f"{source}-{i:05d}", source, f"{prefix}{i}", str(i)) for i in range(n)]


class Solver:
    """Right for even-numbered questions, wrong for odd ones; each call takes ``step`` seconds of fake time."""

    def __init__(self, clock=None, step=0.0):
        self.calls, self.clock, self.step = [], clock, step

    def __call__(self, questions, n, seed):
        self.calls.append((list(questions), n, seed))
        if self.clock is not None:
            self.clock.now += self.step
        out = []
        for q in questions:
            i = int(q.lstrip("QD"))
            answer = i if i % 2 == 0 else i + 1
            out.append([Attempt(f"<think>t</think>So it is {answer}.\n\\boxed{{{answer}}}", "stop", 10)] * n)
        return out


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def run(out, sets, solve=None, meta=META, deadline=1e9, **kwargs):
    logs = []
    result = run_math_generation(sets, out, solve or Solver(), meta, deadline=deadline, shard_size=meta["shard_size"],
                                 log=logs.append, **kwargs)
    return result, logs


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_every_attempt_is_written_in_numbered_shards(tmp_path):
    result, _ = run(tmp_path, {"gsm8k": problems(5)})
    first = sorted(p.name for p in tmp_path.glob("s1-p1-*.jsonl"))
    assert first == ["s1-p1-00000.jsonl", "s1-p1-00001.jsonl", "s1-p1-00002.jsonl"]
    record = lines(tmp_path / "s1-p1-00000.jsonl")[0]
    assert {k: record[k] for k in ("problem_id", "source", "pass", "attempt", "question", "reference", "model",
                                   "revision")} == {"problem_id": "gsm8k-00000", "source": "gsm8k", "pass": "s1-p1",
                                                    "attempt": 0, "question": "Q0", "reference": "0", "model": "m",
                                                    "revision": "r"}
    assert sum(len(lines(tmp_path / name)) for name in first) == 10  # 5 problems x 2 attempts
    assert result["stopped"] == "finished" and result["kept"] == 6  # problems 0, 2, 4, twice each


def test_a_second_run_resumes_without_redoing_finished_shards(tmp_path):
    run(tmp_path, {"gsm8k": problems(5)})
    again = Solver()
    result, _ = run(tmp_path, {"gsm8k": problems(5)}, again)
    assert again.calls == [] and result["shards_written"] == 0 and result["stopped"] == "finished"


def test_a_half_written_shard_left_by_a_disconnect_is_redone(tmp_path):
    (tmp_path / "s1-p1-00000.jsonl.partial").write_text("half a shard", encoding="utf-8")
    solve = Solver()
    run(tmp_path, {"gsm8k": problems(2)}, solve)
    assert not list(tmp_path.glob("*.partial")) and len(lines(tmp_path / "s1-p1-00000.jsonl")) == 4
    assert solve.calls[0][0] == ["Q0", "Q1"]


def test_the_topup_pass_retries_only_problems_without_a_correct_attempt(tmp_path):
    run(tmp_path, {"gsm8k": problems(5)})
    assert json.loads((tmp_path / "s1-p2-problems.json").read_text()) == ["gsm8k-00001", "gsm8k-00003"]
    topup = [r for name in sorted(tmp_path.glob("s1-p2-*.jsonl")) for r in lines(name)]
    assert [r["problem_id"] for r in topup] == ["gsm8k-00001"] * 2 + ["gsm8k-00003"] * 2
    for shard in tmp_path.glob("s1-p2-0*.jsonl"):
        shard.unlink()
    solve = Solver()
    run(tmp_path, {"gsm8k": problems(5)}, solve)  # the saved list is reused, not worked out again
    assert solve.calls[0][0] == ["Q1", "Q3"] and solve.calls[0][1] == 2


def test_stage_two_follows_stage_one_only_when_its_problems_exist(tmp_path):
    run(tmp_path / "with", {"gsm8k": problems(2), "deepmind": problems(3, "deepmind", "D")})
    assert sorted(p.name for p in (tmp_path / "with").glob("s2-*.jsonl")) == [
        "s2-p1-00000.jsonl", "s2-p1-00001.jsonl", "s2-p2-00000.jsonl"]
    assert lines(tmp_path / "with" / "s2-p1-00000.jsonl")[0]["attempt"] == 0
    assert len(lines(tmp_path / "with" / "s2-p1-00000.jsonl")) == 2  # one attempt each in stage 2
    run(tmp_path / "without", {"gsm8k": problems(2)})
    assert not list((tmp_path / "without").glob("s2-*"))


def test_the_time_guard_stops_before_a_shard_that_cannot_finish(tmp_path):
    clock = Clock()
    result, logs = run(tmp_path, {"gsm8k": problems(8)}, Solver(clock, step=10.0), deadline=25.0, clock=clock)
    assert result["stopped"] == "time_budget" and result["shards_written"] == 2
    assert not any("FINISHED" in line for line in logs)


def test_a_failed_upload_does_not_stop_generation(tmp_path):
    def upload(out):
        raise RuntimeError("network down")

    result, logs = run(tmp_path, {"gsm8k": problems(4)}, upload=upload)
    assert result["stopped"] == "finished" and len(list(tmp_path.glob("s1-p1-*.jsonl"))) == 2
    assert any("upload failed" in line and "network down" in line for line in logs)


def test_every_written_shard_is_uploaded(tmp_path):
    uploads = []
    result, _ = run(tmp_path, {"gsm8k": problems(4)}, upload=uploads.append)
    assert len(uploads) == result["shards_written"] == 3 and uploads[0] == tmp_path


def test_a_run_with_other_settings_is_refused(tmp_path):
    run(tmp_path, {"gsm8k": problems(2)})
    with pytest.raises(ValueError, match="different settings"):
        run(tmp_path, {"gsm8k": problems(2)}, meta={**META, "temperature": 0.7})


def test_finishing_prints_the_close_this_tab_line(tmp_path):
    _, logs = run(tmp_path, {"gsm8k": problems(2)})
    assert logs[-1] == "[math] FINISHED: every pass is done (2 kept). You can close this tab."
    assert any(line.startswith("[math] s1-p1 shard 1/1: 2/4 kept") for line in logs)


def test_the_uploader_creates_the_dataset_first_then_versions_it(tmp_path):
    out, staging = tmp_path / "out", tmp_path / "staging"
    run(out, {"gsm8k": problems(2)})
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        exists = any(c[2] == "create" for c in commands[:-1])
        code = 1 if cmd[2] == "files" and not exists else 0
        return subprocess.CompletedProcess(cmd, code, "", "")

    uploader = KaggleUploader("someone/llm-math-raw", staging, run=fake_run)
    uploader(out)
    uploader(out)
    assert [c[:3] for c in commands] == [["kaggle", "datasets", "files"], ["kaggle", "datasets", "create"],
                                         ["kaggle", "datasets", "version"]]
    meta = json.loads((staging / "dataset-metadata.json").read_text())
    assert meta["id"] == "someone/llm-math-raw" and (staging / "s1-p1-00000.jsonl").is_file()
    assert (staging / "meta.json").is_file()


def test_a_failed_kaggle_command_raises(tmp_path):
    run(tmp_path / "out", {"gsm8k": problems(2)})
    failing = KaggleUploader("someone/llm-math-raw", tmp_path / "staging",
                             run=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "quota"))
    with pytest.raises(RuntimeError, match="quota"):
        failing(tmp_path / "out")


def test_the_math_generate_command_has_colab_defaults():
    from llmdata.cli import _parser

    args = _parser().parse_args(["math-generate", "--problems", "p", "--out", "o", "--upload", "u/llm-math-raw"])
    assert (args.hours, args.shard_size, args.seed, args.max_num_seqs) == (11.0, 250, 20261102, 128)
    assert args.upload == "u/llm-math-raw"


def test_a_question_with_a_unicode_line_separator_is_written_and_resumed(tmp_path):
    sets = {"gsm8k": [Problem("gsm8k-00000", "gsm8k", "Q0", "0"), Problem("gsm8k-00001", "gsm8k", "Q1", "1")]}

    class SeparatorSolver(Solver):
        def __call__(self, questions, n, seed):
            return [[Attempt(a.text.replace("So it", "So it"), a.finish_reason, a.tokens) for a in row]
                    for row in super().__call__(questions, n, seed)]

    result, _ = run(tmp_path, sets, SeparatorSolver())
    assert result["attempts"] == 6 and result["kept"] == 2  # 4 in pass 1, 2 in the top-up of problem 1


class FlakyUpload:
    def __init__(self, fail):
        self.fail, self.calls = fail, 0

    def __call__(self, out):
        self.calls += 1
        if self.fail:
            raise RuntimeError("Kaggle is busy")


def test_finished_waits_for_a_successful_upload(tmp_path):
    _, logs = run(tmp_path, {"gsm8k": problems(2)}, upload=FlakyUpload(fail=True))
    assert not any("FINISHED" in line for line in logs)
    assert "upload to Kaggle failed" in logs[-1] and "run it again" in logs[-1]


def test_a_later_run_with_nothing_to_write_uploads_what_the_last_one_could_not(tmp_path):
    run(tmp_path, {"gsm8k": problems(2)}, upload=FlakyUpload(fail=True))
    again = FlakyUpload(fail=False)
    result, logs = run(tmp_path, {"gsm8k": problems(2)}, upload=again)
    assert result["shards_written"] == 0 and again.calls == 1 and "FINISHED" in logs[-1]


def test_the_uploader_treats_a_kaggle_error_message_as_a_failure(tmp_path):
    run(tmp_path / "out", {"gsm8k": problems(2)})

    def fake_run(cmd, **kwargs):
        text = "" if cmd[2] == "files" else "Dataset version creation error: still processing"
        return subprocess.CompletedProcess(cmd, 0, text, "")

    with pytest.raises(RuntimeError, match="still processing"):
        KaggleUploader("someone/llm-math-raw", tmp_path / "staging", run=fake_run)(tmp_path / "out")


def test_the_uploader_gives_each_kaggle_command_a_time_limit_and_checks_again_after_a_failure(tmp_path):
    run(tmp_path / "out", {"gsm8k": problems(2)})
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append((cmd[2], kwargs.get("timeout")))
        if cmd[2] == "files":
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        return subprocess.CompletedProcess(cmd, 0, "", "")

    uploader = KaggleUploader("someone/llm-math-raw", tmp_path / "staging", run=fake_run)
    with pytest.raises(subprocess.TimeoutExpired):
        uploader(tmp_path / "out")
    with pytest.raises(subprocess.TimeoutExpired):
        uploader(tmp_path / "out")  # it asks again whether the dataset exists instead of trusting a failed check
    assert seen == [("files", 1800), ("files", 1800)]


def test_the_topup_list_is_never_left_half_written(tmp_path, monkeypatch):
    from pathlib import Path

    real_replace = Path.replace

    def crash_on_the_list(self, target):
        if str(target).endswith("-problems.json"):
            raise OSError("Colab disconnected")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", crash_on_the_list)
    with pytest.raises(OSError):
        run(tmp_path, {"gsm8k": problems(5)})
    assert not (tmp_path / "s1-p2-problems.json").exists()  # no torn list: it is worked out again next time
    monkeypatch.setattr(Path, "replace", real_replace)
    run(tmp_path, {"gsm8k": problems(5)})
    assert json.loads((tmp_path / "s1-p2-problems.json").read_text()) == ["gsm8k-00001", "gsm8k-00003"]


def test_a_run_whose_problem_files_changed_is_refused_but_a_new_stage_is_welcome(tmp_path):
    run(tmp_path, {"gsm8k": problems(4)})
    changed = problems(4)
    changed[1] = Problem(changed[1].id, "gsm8k", "Q1", "99")  # another answer: shard 0 would mean something else
    with pytest.raises(ValueError, match="gsm8k problems changed"):
        run(tmp_path, {"gsm8k": changed})
    result, _ = run(tmp_path, {"gsm8k": problems(4), "deepmind": problems(2, "deepmind", "D")})
    assert result["stopped"] == "finished"
    assert set(json.loads((tmp_path / "problem-fingerprints.json").read_text())) == {"gsm8k", "deepmind"}


def test_the_time_guard_expects_a_first_topup_shard_to_take_longer(tmp_path):
    clock = Clock()
    result, _ = run(tmp_path, {"gsm8k": problems(4)}, Solver(clock, step=10.0), deadline=40.0, clock=clock)
    assert sorted(p.name for p in tmp_path.glob("s1-p1-*.jsonl")) == ["s1-p1-00000.jsonl", "s1-p1-00001.jsonl"]
    assert result["stopped"] == "time_budget" and not list(tmp_path.glob("s1-p2-0*.jsonl"))  # 20 s left < 2 x 10 x 1.25


def test_the_startup_check_stops_when_deepseek_never_finishes_thinking():
    from llmdata.mathset.generate import startup_check

    def endless(questions, n, seed):
        return [[Attempt("Let me think about this for ever", "length", 4096)] * n for _ in questions]

    with pytest.raises(RuntimeError, match="no batch was started"):
        startup_check(endless, problems(5), lambda line: None)


def test_the_startup_check_tries_three_problems_once_and_shows_a_sample():
    from llmdata.mathset.generate import startup_check

    solve, logs = Solver(), []
    startup_check(solve, problems(5), logs.append)
    assert solve.calls == [(["Q0", "Q1", "Q2"], 1, 0)]
    assert logs[0].startswith("[math] start-up check: 3 of 3 test answers finished thinking")
