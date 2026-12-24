from __future__ import annotations

import json

import pytest

from nova.kaggle import (CHAT_DATA_SLUGS, CHAT_TEST_SOURCE, DATA_SLUGS, TPU_MACHINE_SHAPE, plan_chat_jobs,
                         plan_train_jobs, render_train_script, write_chat_bundle, write_train_bundle)


def _jobs():
    return {job.folder: job for job in plan_train_jobs(["--total-steps", "64000"])}


def test_data_jobs_are_the_tokenizer_and_the_five_real_chunks():
    assert DATA_SLUGS == ("llm-tokenizer", "llm-chunk-code-a", "llm-chunk-code-b", "llm-chunk-web-a",
                          "llm-chunk-web-b", "llm-chunk-text-math")


def test_ping_pong_jobs_attach_each_other():
    jobs = _jobs()
    assert jobs["nova-train-a"].kernel_sources[-1] == "nova-train-b"
    assert jobs["nova-train-b"].kernel_sources[-1] == "nova-train-a"
    assert all("--resume-from" in jobs[name].commands[0] for name in ("nova-train-a", "nova-train-b"))


def test_first_session_starts_from_scratch_without_a_partner():
    start = _jobs()["nova-train-a-start"]
    assert start.slug == "nova-train-a" and start.kernel_sources == DATA_SLUGS
    assert "--resume-from" not in start.commands[0]


def test_pretraining_can_start_from_the_trials_checkpoint():
    # The trials ran the full config (same hash, same data stream), so their last checkpoint is session 1's start.
    jobs = _jobs()
    start = jobs["nova-train-b-from-trial"]
    assert start.slug == "nova-train-b" and start.kernel_sources == (*DATA_SLUGS, "nova-trial-b")
    assert start.commands == jobs["nova-train-b"].commands  # the same resuming session, another partner


def test_trial_benches_phase_two_then_trains_and_its_partner_resumes():
    jobs = _jobs()
    bench, train = jobs["nova-trial-a"].commands
    assert bench[:1] == ("bench",) and "anneal-long" in bench
    assert train[-2:] == ("--max-steps", "300")
    assert jobs["nova-trial-b"].kernel_sources[-1] == "nova-trial-a"
    assert "--resume-from" in jobs["nova-trial-b"].commands[0]
    assert jobs["nova-trial-b"].commands[0][-2:] == ("--time-budget-hours", "0.5")


def test_overrides_reach_every_command():
    for job in plan_train_jobs(["--total-steps", "64000"]):
        assert all("64000" in command for command in job.commands)


def test_bundle_writes_tpu_metadata_and_a_valid_script(tmp_path):
    folders = write_train_bundle("someone", tmp_path, ["--total-steps", "64000"])
    assert [f.name for f in folders] == ["nova-trial-a", "nova-trial-b", "nova-train-a-start",
                                         "nova-train-b-from-trial", "nova-train-a", "nova-train-b", "nova-speed-test"]
    meta = json.loads((tmp_path / "kernels" / "nova-train-b" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "someone/nova-train-b"
    assert (meta["enable_tpu"], meta["machine_shape"], meta["enable_gpu"]) == (True, TPU_MACHINE_SHAPE, False)
    assert meta["kernel_sources"][-1] == "someone/nova-train-a"
    assert meta["dataset_sources"] == ["someone/llmdata-code"]
    script = (tmp_path / "kernels" / "nova-train-b" / "run.py").read_text(encoding="utf-8")
    compile(script, "run.py", "exec")
    assert "[nova-tpu]" in script and "nova.cli" in script


def test_rendered_script_lists_the_commands_in_order():
    script = render_train_script(_jobs()["nova-trial-a"])
    assert script.index("'bench'") < script.index("'train'")


def test_bundle_needs_a_plain_username(tmp_path):
    with pytest.raises(ValueError, match="username"):
        write_train_bundle("a/b", tmp_path)


def test_train_args_reach_only_training_commands():
    jobs = {job.folder: job for job in plan_train_jobs(["--total-steps", "64000"], ["--data-offset", "2"])}
    bench, train = jobs["nova-trial-a"].commands
    assert "--data-offset" not in bench and "--data-offset" in train
    training = [job for name, job in jobs.items() if name != "nova-speed-test"]
    assert all("--data-offset" in job.commands[-1] for job in training)
    assert "--data-offset" not in jobs["nova-speed-test"].commands[0]  # the speed test trains nothing


def test_the_speed_test_job_uses_the_pretraining_data_and_no_checkpoint(tmp_path):
    job = _jobs()["nova-speed-test"]
    assert job.slug == "nova-speed-test" and job.kernel_sources == DATA_SLUGS
    [command] = job.commands
    assert command[0] == "speed-test" and "64000" in command
    write_train_bundle("someone", tmp_path)
    meta = json.loads((tmp_path / "kernels" / "nova-speed-test" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert (meta["enable_tpu"], meta["machine_shape"]) == (True, TPU_MACHINE_SHAPE)


def _chat_jobs(**kwargs):
    return {job.folder: job for job in plan_chat_jobs("nova-train-b", **kwargs)}


def _value(command, flag):
    return command[command.index(flag) + 1]


def test_chat_jobs_are_a_start_job_a_ping_pong_pair_and_a_tpu_test_pair():
    jobs = _chat_jobs()
    assert list(jobs) == ["nova-chat-a-start", "nova-chat-b", "nova-chat-a", "nova-chat-test-a", "nova-chat-test-b"]
    assert {j.slug for j in jobs.values()} == {"nova-chat-a", "nova-chat-b", "nova-chat-test-a", "nova-chat-test-b"}
    assert CHAT_DATA_SLUGS == ("llm-tokenizer", "llm-sft", "llm-sft-qwen", "llm-sft-math")
    assert all(j.kernel_sources[:4] == CHAT_DATA_SLUGS for j in jobs.values())
    assert all(_value(c, "--preset") == "chat" for j in jobs.values() for c in j.commands)


def test_only_the_first_session_starts_from_the_pretraining_checkpoint():
    jobs = _chat_jobs()
    start = jobs["nova-chat-a-start"]
    command = start.commands[0]
    assert start.kernel_sources[-1] == "nova-train-b"
    assert _value(command, "--init-from") == "/kaggle/input" and _value(command, "--init-mode") == "weights"
    assert "--resume-from" not in command
    for name, partner in (("nova-chat-b", "nova-chat-a"), ("nova-chat-a", "nova-chat-b")):
        assert jobs[name].kernel_sources[-1] == partner
        assert "--resume-from" in jobs[name].commands[0] and "--init-from" not in jobs[name].commands[0]


def test_the_tpu_test_runs_100_steps_on_llm_sft_from_the_trial_checkpoint_then_resumes():
    jobs = _chat_jobs(overrides=["--mix", "sft=1", "--mix", "sft-qwen=2"])
    first, second = jobs["nova-chat-test-a"], jobs["nova-chat-test-b"]
    assert first.kernel_sources[-1] == CHAT_TEST_SOURCE == "nova-trial-b"
    assert second.kernel_sources[-1] == "nova-chat-test-a"
    for job in (first, second):
        command = job.commands[0]
        assert _value(command, "--max-steps") == "100"
        assert [_value(command[i:], "--mix") for i, arg in enumerate(command) if arg == "--mix"] == ["sft=1"]
    assert "--init-from" in first.commands[0] and "--resume-from" in second.commands[0]


def test_chat_jobs_pass_the_mix_and_extra_data_jobs_through():
    jobs = _chat_jobs(overrides=["--mix", "sft=1"], attach=["llm-sft-skills"])
    assert all("--mix" in jobs[name].commands[0] for name in ("nova-chat-a-start", "nova-chat-b", "nova-chat-a"))
    assert all("llm-sft-skills" in j.kernel_sources for j in jobs.values())


def test_chat_jobs_attach_the_math_set():
    assert all("llm-sft-math" in j.kernel_sources for j in _chat_jobs().values())


def test_the_init_source_must_be_a_nova_job():
    with pytest.raises(ValueError, match="nova-"):
        plan_chat_jobs("llm-sft")


def test_write_chat_bundle_writes_tpu_jobs(tmp_path):
    paths = write_chat_bundle("someone", tmp_path, "nova-train-a")
    assert [p.name for p in paths] == ["nova-chat-a-start", "nova-chat-b", "nova-chat-a", "nova-chat-test-a",
                                       "nova-chat-test-b"]
    meta = json.loads((tmp_path / "kernels" / "nova-chat-b" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "someone/nova-chat-b" and meta["enable_tpu"] is True
    assert meta["machine_shape"] == TPU_MACHINE_SHAPE
    assert "'--preset', 'chat'" in (tmp_path / "kernels" / "nova-chat-b" / "run.py").read_text(encoding="utf-8")
