from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from llmdata.cli import main
from llmdata.config import CHUNKS
from llmdata.kaggle_tools import kernel_metadata, plan_jobs, render_run_script, write_kaggle_bundle


def test_plan_without_names_has_no_sft_job():
    jobs = plan_jobs()
    slugs = [job.slug for job in jobs]
    assert slugs[0] == "llm-tokenizer"
    assert "llm-sft" not in slugs
    assert {f"llm-chunk-{name}" for name in CHUNKS} <= set(slugs)
    report = next(job for job in jobs if job.slug == "llm-report")
    assert "llm-chunk-smoke" not in report.kernel_sources
    assert "llm-sft" not in report.kernel_sources
    smoke_report = next(job for job in jobs if job.slug == "llm-report-smoke")
    assert smoke_report.kernel_sources == ("llm-tokenizer", "llm-chunk-smoke")


def test_plan_with_names_adds_sft_job_and_feeds_report():
    jobs = {job.slug: job for job in plan_jobs("Nova", "Tester")}
    assert jobs["llm-sft"].args[-4:] == ("--model-name", "Nova", "--creator-name", "Tester")
    assert "llm-sft" in jobs["llm-report"].kernel_sources
    assert "@SFT@" in jobs["llm-report"].args


def test_sft_job_limits_read_ahead_because_opencodeinstruct_row_groups_hold_100k_rows():
    sft = next(job for job in plan_jobs("Nova", "Tester") if job.slug == "llm-sft")
    assert sft.args[sft.args.index("--workers") + 1] == "4"


def test_kernel_metadata_runs_on_cpu_with_internet():
    job = next(job for job in plan_jobs() if job.slug == "llm-chunk-code-a")
    meta = kernel_metadata("someone", job)
    assert meta["id"] == "someone/llm-chunk-code-a"
    assert meta["title"] == "llm chunk code a"
    assert meta["enable_internet"] is True
    assert meta["enable_gpu"] is False and meta["enable_tpu"] is False
    assert meta["is_private"] is True
    assert meta["dataset_sources"] == ["someone/llmdata-code"]
    assert meta["kernel_sources"] == ["someone/llm-tokenizer"]
    assert (meta["code_file"], meta["kernel_type"], meta["language"]) == ("run.py", "script", "python")


def test_run_scripts_are_valid_python_with_job_arguments():
    for job in plan_jobs("Nova", "Tester"):
        script = render_run_script(job)
        compile(script, job.slug, "exec")
        assert repr(list(job.args)) in script
        assert "$" not in script


def _run_script(tmp_path, extra_env, slug="llm-tokenizer"):
    job = next(job for job in plan_jobs() if job.slug == slug)
    script = tmp_path / "run.py"
    script.write_text(render_run_script(job), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "LLMDATA_ALLOW_ANONYMOUS")}
    env.update(extra_env)
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env,
                            cwd=tmp_path, timeout=120)
    return result.returncode, result.stdout + result.stderr


def test_run_script_stops_before_installing_when_hf_token_secret_is_missing(tmp_path):
    code, output = _run_script(tmp_path, {})
    assert code != 0
    assert "HF_TOKEN" in output
    assert "llmdata wheel" not in output  # failed before looking for the wheel


@pytest.mark.parametrize("slug", ["llm-report-smoke", "llm-report"])
def test_report_jobs_run_without_hf_token_because_they_download_nothing(tmp_path, slug):
    code, output = _run_script(tmp_path, {}, slug=slug)
    assert code != 0  # no /kaggle/input on this machine, so it stops at the wheel check instead
    assert "expected exactly one llmdata wheel" in output


def test_only_jobs_that_read_hugging_face_need_the_token():
    needs = {job.slug: job.needs_hf_token for job in plan_jobs("Nova", "Tester")}
    assert needs.pop("llm-report") is False and needs.pop("llm-report-smoke") is False
    assert all(needs.values())


def test_run_script_can_opt_into_anonymous_downloads(tmp_path):
    code, output = _run_script(tmp_path, {"LLMDATA_ALLOW_ANONYMOUS": "1"})
    assert code != 0  # no /kaggle/input on this machine, so it stops at the wheel check instead
    assert "expected exactly one llmdata wheel" in output


def test_write_bundle_copies_wheel_and_writes_every_job(tmp_path):
    wheel = tmp_path / "llmdata-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    stale = tmp_path / "out" / "code-dataset" / "llmdata-0.0.9-py3-none-any.whl"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    written = write_kaggle_bundle("someone", wheel, tmp_path / "out")
    dataset = tmp_path / "out" / "code-dataset"
    assert sorted(p.name for p in dataset.glob("*.whl")) == [wheel.name]
    meta = json.loads((dataset / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "someone/llmdata-code" and meta["title"] == "llmdata code"
    for job in plan_jobs():
        job_dir = tmp_path / "out" / "kernels" / job.slug
        assert (job_dir / "run.py").exists()
        assert json.loads((job_dir / "kernel-metadata.json").read_text(encoding="utf-8"))["code_file"] == "run.py"
    assert len(written) == 1 + len(plan_jobs())


@pytest.mark.parametrize("username", ["", "a/b"])
def test_write_bundle_rejects_bad_username(tmp_path, username):
    wheel = tmp_path / "llmdata-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    with pytest.raises(ValueError):
        write_kaggle_bundle(username, wheel, tmp_path / "out")


def test_write_bundle_rejects_missing_wheel(tmp_path):
    with pytest.raises(FileNotFoundError):
        write_kaggle_bundle("someone", tmp_path / "missing.whl", tmp_path / "out")


def test_cli_make_kaggle(tmp_path):
    wheel = tmp_path / "llmdata-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    argv = ["make-kaggle", "--username", "someone", "--wheel", str(wheel), "--out", str(tmp_path / "k")]
    assert main(argv) == 0
    assert (tmp_path / "k" / "kernels" / "llm-tokenizer" / "run.py").exists()


def test_the_token_check_retries_when_the_secrets_service_is_unreachable(tmp_path):
    # Kaggle's secrets service sometimes refuses the first connection (teacher test, 2026-10-14).
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "kaggle_secrets.py").write_text(
        "import pathlib\n"
        "calls = pathlib.Path(__file__).with_name('calls')\n"
        "class UserSecretsClient:\n"
        "    def get_secret(self, name):\n"
        "        n = int(calls.read_text()) + 1 if calls.exists() else 1\n"
        "        calls.write_text(str(n))\n"
        "        if n < 3:\n"
        "            raise ConnectionError('Connection error trying to communicate with service.')\n"
        "        return 'hf_fake'\n", encoding="utf-8")
    code, output = _run_script(tmp_path, {"PYTHONPATH": str(fake)})
    assert "attempt 2 of 3" in output and "expected exactly one llmdata wheel" in output
