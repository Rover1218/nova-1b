from __future__ import annotations

import json

import pytest

from llmdata.distill.kaggle import (GPU_MACHINE_SHAPE, TOOLCHAINS, distill_kernel_metadata, parse_teacher,
                                    plan_distill_jobs, render_distill_script, write_distill_bundle)

CANDIDATES = ("Qwen/Qwen3.5-9B@aaa", "Qwen/Qwen3-8B@bbb")
TEST_JOBS = ["llm-distill-sandbox-test", "llm-distill-teacher-test-1", "llm-distill-teacher-test-2",
             "llm-distill-verify-test-1", "llm-distill-verify-test-2"]


def jobs(teacher=None):
    return {job.folder: job for job in plan_distill_jobs(CANDIDATES, teacher, ["--temperature", "0.6"])}


def test_parse_teacher():
    assert parse_teacher("Qwen/Qwen3.5-9B@abc") == ("Qwen/Qwen3.5-9B", "abc")


def test_qwen_jobs_run_without_the_token_when_it_is_not_attached():
    # Qwen3.5-9B is public; a job pushed from the command line often loses its secret, and a new job has none yet.
    by_folder = jobs("Qwen/Qwen3.5-9B@aaa")
    for folder in ("llm-distill-gen-a-start", "llm-distill-gen-a", "llm-distill-gen-b", "llm-sft-qwen"):
        script = render_distill_script(by_folder[folder])
        assert "ALLOW_ANONYMOUS = True" in script
        assert script.index('os.environ.setdefault("LLMDATA_ALLOW_ANONYMOUS", "1")') < script.index("if NEEDS_HF_TOKEN")
    assert "ALLOW_ANONYMOUS = False" in render_distill_script(by_folder["llm-distill-teacher-test-1"])


def test_without_a_token_a_qwen_job_carries_on_and_a_teacher_test_stops(monkeypatch, capsys):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("LLMDATA_ALLOW_ANONYMOUS", raising=False)
    by_folder = jobs("Qwen/Qwen3.5-9B@aaa")

    def run_prelude(folder):  # the script up to installing the wheel: the token check
        exec(render_distill_script(by_folder[folder]).split("wheels = find(")[0], {"__name__": "prelude"})

    run_prelude("llm-distill-gen-b")
    assert "running without HF_TOKEN" in capsys.readouterr().out
    monkeypatch.delenv("LLMDATA_ALLOW_ANONYMOUS", raising=False)
    with pytest.raises(SystemExit, match="HF_TOKEN is not available"):
        run_prelude("llm-distill-teacher-test-1")
    for bad in ("Qwen/Qwen3.5-9B", "@abc", "model@"):
        with pytest.raises(ValueError, match="MODEL@REVISION"):
            parse_teacher(bad)


def test_without_a_chosen_teacher_only_the_test_jobs_exist():
    assert list(jobs()) == TEST_JOBS
    with pytest.raises(ValueError, match="candidate"):
        plan_distill_jobs([])


def test_each_candidate_has_its_own_gpu_teacher_test():
    first, second = jobs()["llm-distill-teacher-test-1"], jobs()["llm-distill-teacher-test-2"]
    for job, model in ((first, "Qwen/Qwen3.5-9B"), (second, "Qwen/Qwen3-8B")):
        [command] = job.commands
        assert job.gpu and job.needs_hf_token and job.extras == "[distill-gpu]"
        assert command[command.index("--teacher") + 1] == model and "teacher-test" in command and "0.6" in command
        assert job.kernel_sources == ("llm-tokenizer", "llm-chunk-code-a", "llm-chunk-code-b")


def test_each_candidate_is_checked_by_its_own_job():
    for i in (1, 2):
        job = jobs()[f"llm-distill-verify-test-{i}"]
        assert [command[0] for command in job.commands] == ["distill-verify", "distill-finalize"]
        assert job.kernel_sources == ("llm-tokenizer", f"llm-distill-teacher-test-{i}")
        assert f"@DIR:teacher-{i}@" in job.commands[0]


def test_jobs_that_run_generated_code_install_toolchains_and_have_no_secrets():
    all_jobs = jobs("Qwen/Qwen3.5-9B@aaa")
    for name in ("llm-distill-sandbox-test", "llm-distill-verify-test-1", "llm-distill-verify-a-start",
                 "llm-distill-verify-a", "llm-distill-verify-b"):
        job = all_jobs[name]
        assert job.setup == TOOLCHAINS and not job.needs_hf_token and not job.gpu


def test_generation_and_checking_are_ping_pong_pairs_with_a_first_session():
    all_jobs = jobs("Qwen/Qwen3.5-9B@aaa")
    for prefix, resume_flag, partner_dirs in (("llm-distill-gen", "--partner", "@RAWDIRS@"),
                                               ("llm-distill-verify", "--previous", "@CHECKEDDIRS@")):
        start, a, b = all_jobs[f"{prefix}-a-start"], all_jobs[f"{prefix}-a"], all_jobs[f"{prefix}-b"]
        assert start.slug == a.slug == f"{prefix}-a" and resume_flag not in start.commands[0]
        assert a.commands[0][-2:] == (resume_flag, partner_dirs)
        assert a.kernel_sources[-1] == f"{prefix}-b" and b.kernel_sources[-1] == f"{prefix}-a"
    assert all(all_jobs[name].gpu for name in ("llm-distill-gen-a-start", "llm-distill-gen-a", "llm-distill-gen-b"))
    assert all_jobs["llm-distill-verify-a"].commands[0][-4:-2] == ("--hours", "10")


def test_sft_qwen_finalizes_everything_then_tokenizes():
    job = jobs("Qwen/Qwen3.5-9B@aaa")["llm-sft-qwen"]
    assert [command[0] for command in job.commands] == ["distill-finalize", "build-sft-qwen"]
    assert job.kernel_sources == ("llm-tokenizer", "llm-distill-gen-a", "llm-distill-gen-b", "llm-distill-verify-a",
                                  "llm-distill-verify-b")
    assert job.needs_hf_token and job.extras == "[distill]"


def test_gpu_jobs_ask_kaggle_for_two_t4s():
    gpu = distill_kernel_metadata("someone", jobs()["llm-distill-teacher-test-1"])
    assert (gpu["enable_gpu"], gpu["machine_shape"], gpu["enable_tpu"]) == (True, GPU_MACHINE_SHAPE, False)
    cpu = distill_kernel_metadata("someone", jobs()["llm-distill-sandbox-test"])
    assert cpu["enable_gpu"] is False and "machine_shape" not in cpu


def test_scripts_are_valid_python_and_carry_setup_and_commands():
    script = render_distill_script(jobs()["llm-distill-sandbox-test"])
    compile(script, "run.py", "exec")
    assert "NEEDS_HF_TOKEN = False" in script and "[distill]" in script and "apt-get update -qq" in script
    gpu_script = render_distill_script(jobs()["llm-distill-teacher-test-1"])
    assert "NEEDS_HF_TOKEN = True" in gpu_script and "'distill-generate'" in gpu_script


def test_the_speed_test_is_a_gpu_job_on_the_real_prompt_data_with_the_runs_options():
    jobs = {job.slug: job for job in plan_distill_jobs(CANDIDATES, "Qwen/Qwen3.5-9B@aaa", ["--total", "9", "--text-only"])}
    job = jobs["llm-distill-speed-test"]
    [command] = job.commands
    assert command[0] == "distill-speed-test" and job.gpu and job.allow_anonymous
    assert "--text-only" in command and "--total" not in command  # it writes a small sample, not the run
    assert command[command.index("--teacher") + 1] == "Qwen/Qwen3.5-9B" and "@CHUNKS@" in command


def test_the_math_job_attaches_both_math_datasets_and_writes_sft_math(tmp_path):
    jobs = {job.slug: job for job in plan_distill_jobs(CANDIDATES, "Qwen/Qwen3.5-9B@aaa", ["--total", "9"])}
    job = jobs["llm-sft-math"]
    [command] = job.commands
    assert command[0] == "math-build" and command[-1] == "/kaggle/working/sft-math" and not job.gpu
    assert "@DIR:llm-math-raw@" in command and "@DIR:llm-math-problems@" in command and "@TOKENIZER@" in command
    write_distill_bundle("someone", tmp_path, CANDIDATES, "Qwen/Qwen3.5-9B@aaa")
    meta = json.loads((tmp_path / "kernels" / "llm-sft-math" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["dataset_sources"] == ["someone/llmdata-code", "someone/llm-math-raw", "someone/llm-math-problems"]
    assert meta["kernel_sources"] == ["someone/llm-tokenizer"] and not meta.get("enable_gpu")


def test_bundle_writes_every_job(tmp_path):
    folders = write_distill_bundle("someone", tmp_path, CANDIDATES, "Qwen/Qwen3.5-9B@aaa")
    assert len(folders) == 14
    meta = json.loads((tmp_path / "kernels" / "llm-distill-gen-b" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "someone/llm-distill-gen-b" and meta["kernel_sources"][-1] == "someone/llm-distill-gen-a"
    with pytest.raises(ValueError, match="username"):
        write_distill_bundle("a/b", tmp_path, CANDIDATES)


def test_toolchains_create_an_unprivileged_sandbox_user_and_keep_rust_out_of_root_home():
    setup = " && ".join(TOOLCHAINS)
    assert "useradd" in setup and "sandbox" in setup
    assert "RUSTUP_HOME=/opt/rustup" in setup and "$HOME/.cargo" not in setup


def test_gpu_jobs_remove_the_torchaudio_that_vllm_leaves_behind():
    # vLLM upgrades torch and torchvision; Kaggle's torchaudio stays built for the old CUDA and fails on import.
    for job in jobs("Qwen/Qwen3.5-9B@aaa").values():
        removes = any("uninstall" in step and "torchaudio" in step for step in job.setup)
        assert removes == job.gpu, job.folder
        if job.gpu:
            script = render_distill_script(job)
            assert script.index("torchaudio") > script.index('"pip", "install"')
