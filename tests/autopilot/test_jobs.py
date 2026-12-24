from __future__ import annotations

import json
from pathlib import Path

import pytest

from autopilot.config import load_settings
from autopilot.jobs import PARTNERS, RunOptions, accelerator, prepare, slug_of
from autopilot.state import Pending

SETTINGS = load_settings(Path(__file__).resolve().parents[2] / "autopilot.toml")


def test_normal_folders_match_what_the_manual_commands_generate(tmp_path):
    from llmdata.cli import main as llmdata_main
    from nova.cli import main as nova_main

    q = SETTINGS.qwen
    llmdata_main(["make-kaggle-distill", "--username", SETTINGS.username, "--out", str(tmp_path / "manual-d"),
                  *[arg for c in q.candidates for arg in ("--candidate", c)], "--teacher", q.teacher,
                  "--total", str(q.total), "--text-only"])
    nova_main(["make-kaggle-train", "--username", SETTINGS.username, "--out", str(tmp_path / "manual-n")])
    for folder, manual in (("llm-distill-gen-b", tmp_path / "manual-d" / "kernels" / "llm-distill-gen-b"),
                           ("nova-train-a", tmp_path / "manual-n" / "kernels" / "nova-train-a")):
        made = prepare(Pending(folder), SETTINGS, tmp_path / "auto")
        for name in ("run.py", "kernel-metadata.json"):
            assert (made / name).read_text(encoding="utf-8") == (manual / name).read_text(encoding="utf-8")


def test_probes_and_data_offsets_change_only_the_session_command(tmp_path):
    gen = (prepare(Pending("llm-distill-gen-a", "probe"), SETTINGS, tmp_path) / "run.py").read_text(encoding="utf-8")
    assert "'--hours', '0.05'" in gen
    nova = (prepare(Pending("nova-train-a", "probe"), SETTINGS, tmp_path) / "run.py").read_text(encoding="utf-8")
    assert "'--time-budget-hours', '1.0'" in nova
    offset = prepare(Pending("nova-train-b-from-trial", "normal", 2), SETTINGS, tmp_path)
    assert "'--data-offset', '2'" in (offset / "run.py").read_text(encoding="utf-8")
    assert slug_of(offset) == "nova-train-b"


def test_only_writing_and_training_use_accelerator_quota():
    assert (accelerator("nova-train-a"), accelerator("llm-distill-gen-b"), accelerator("llm-distill-verify-a"),
            accelerator("llm-sft-qwen")) == ("tpu", "gpu", None, None)


def test_a_fill_in_session_gets_exactly_the_hours_left(tmp_path):
    from autopilot.jobs import session_hours

    nova = Pending("nova-train-a", "fill", None, 3.6)
    assert "'--time-budget-hours', '3.6'" in (prepare(nova, SETTINGS, tmp_path) / "run.py").read_text(
        encoding="utf-8")
    qwen = Pending("llm-distill-gen-b", "fill", None, 3.0)
    assert "'--hours', '3.0'" in (prepare(qwen, SETTINGS, tmp_path) / "run.py").read_text(encoding="utf-8")
    assert session_hours(nova, SETTINGS) == 3.6 + SETTINGS.nova.fill_overhead_hours
    assert session_hours(qwen, SETTINGS) == 3.0 + SETTINGS.qwen.fill_overhead_hours


CHAT = RunOptions(init_source="nova-train-a")


def test_fine_tuning_folders_match_what_the_manual_command_generates(tmp_path):
    from nova.cli import main as nova_main

    nova_main(["make-kaggle-chat", "--username", SETTINGS.username, "--out", str(tmp_path / "manual"),
               "--init-source", "nova-train-a"])
    for folder in ("nova-chat-a-start", "nova-chat-b"):
        made = prepare(Pending(folder), SETTINGS, tmp_path / "auto", CHAT)
        for name in ("run.py", "kernel-metadata.json"):
            assert (made / name).read_text(encoding="utf-8") ==                 (tmp_path / "manual" / "kernels" / folder / name).read_text(encoding="utf-8")
    assert slug_of(prepare(Pending("nova-chat-a-start"), SETTINGS, tmp_path / "auto", CHAT)) == "nova-chat-a"


def test_fine_tuning_sessions_carry_the_mix_probe_fill_and_data_offset(tmp_path):
    options = RunOptions(init_source="nova-train-b", chat_mix=("sft=1",))
    run = (prepare(Pending("nova-chat-a", "probe"), SETTINGS, tmp_path, options) / "run.py").read_text(
        encoding="utf-8")
    assert "'--mix', 'sft=1'" in run and "'--time-budget-hours', '1.0'" in run
    fill = prepare(Pending("nova-chat-b", "fill", 2, 3.5), SETTINGS, tmp_path, options)
    script = (fill / "run.py").read_text(encoding="utf-8")
    assert "'--time-budget-hours', '3.5'" in script and "'--data-offset', '2'" in script
    start = prepare(Pending("nova-chat-a-start"), SETTINGS, tmp_path, options)
    assert json.loads((start / "kernel-metadata.json").read_text(encoding="utf-8"))["kernel_sources"][-1] ==         "your-kaggle-name/nova-train-b"
    assert accelerator("nova-chat-a-start") == "tpu" and PARTNERS["nova-chat-a"] == "nova-chat-b"


def test_fine_tuning_needs_the_pretraining_job_to_start_from(tmp_path):
    with pytest.raises(ValueError, match="pretraining job"):
        prepare(Pending("nova-chat-a-start"), SETTINGS, tmp_path)


def test_finish_early_gives_pretraining_its_shorter_config_and_the_full_state(tmp_path):
    finish = {"from_step": 20_000, "total_steps": 23_530, "anneal_start": 20_000, "config_hash": "abcd"}
    run = (prepare(Pending("nova-train-a"), SETTINGS, tmp_path, RunOptions(nova_finish=finish)) / "run.py").read_text(
        encoding="utf-8")
    assert "'--total-steps', '23530', '--anneal-start', '20000'" in run
    assert "'--init-from', '/kaggle/input', '--init-mode', 'full'" in run
    normal = (prepare(Pending("nova-train-a"), SETTINGS, tmp_path / "n") / "run.py").read_text(encoding="utf-8")
    assert "--init-from" not in normal and "--total-steps" not in normal
