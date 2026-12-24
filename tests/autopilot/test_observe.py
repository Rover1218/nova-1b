from __future__ import annotations

import re
from pathlib import Path

import pytest

from autopilot.kaggle_io import SMALL_CHAT_FILES
from autopilot.observe import (read_check_output, read_gen_output, read_kaggle_log, read_nova_output,
                               read_samples)
from tests.autopilot.fakes import check_output, gen_output

FIXTURES = Path(__file__).parent / "fixtures"


def write(folder: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(text, encoding="utf-8")
    return folder


def test_the_real_trial_session_reads_as_a_healthy_resume():
    s = read_nova_output(FIXTURES / "nova-trial-b")
    assert (s.start_step, s.end_step, s.steps, s.stop_reason, s.saved) == (300, 477, 177, "time_budget", True)
    assert s.config_hash == "71a029af02589d2b" and s.phases == ("main",)
    assert 4.5 < s.mean_loss < 5.5 and 3.5 < s.last_val < 5.5  # only this session's records, not trial-a's


def test_no_session_file_means_no_session(tmp_path):
    assert read_nova_output(tmp_path) is None


def test_a_writing_session_result_is_read_from_its_log(tmp_path):
    gen = read_gen_output(write(tmp_path, gen_output(present=16, generated=14, hours=8.3)))
    assert (gen.shards_present, gen.generated, gen.stopped) == (16, 14, "time_budget")
    assert gen.hours == pytest.approx(8.3)


def test_a_checking_report_has_rates_shares_and_weak_languages(tmp_path):
    rows = {"chat": [100, 100], "code:python": [40, 100], "code:swift": [0, 30], "code:go": [12, 30]}
    report = read_check_output(write(tmp_path, check_output(2, 14, 16, rows=rows, chars=(600, 400))))
    assert (report.checked_now, report.checked_total, report.raw_total) == (2, 14, 16)
    assert report.chat_kept == 1.0 and report.code_kept == pytest.approx(52 / 160)
    assert report.code_share == pytest.approx(0.6)
    assert report.languages_below(0.05, 10) == ["swift"]


def test_a_check_that_checked_nothing_new_has_no_rates(tmp_path):
    report = read_check_output(write(tmp_path, check_output(0, 14, 14, rows={"chat": [0, 0]})))
    assert report.checked_now == 0 and report.chat_kept is None and report.code_kept is None


def test_broken_logs_and_missing_files_give_nothing(tmp_path):
    (tmp_path / "x.log").write_text("not json", encoding="utf-8")
    assert read_kaggle_log(tmp_path / "x.log") == []
    assert read_gen_output(tmp_path) is None and read_check_output(tmp_path) is None
    assert read_samples(tmp_path) is None
    (tmp_path / "final").mkdir()
    (tmp_path / "final" / "samples.md").write_text("# 20 random", encoding="utf-8")
    assert read_samples(tmp_path) == "# 20 random"


def test_a_real_fine_tuning_session_reads_with_its_best_model_and_validation_curve():
    s = read_nova_output(FIXTURES / "nova-chat-tiny")
    assert (s.start_step, s.end_step, s.stop_reason, s.saved) == (6, 12, "max_steps", True)
    assert [step for step, _ in s.val_curve] == [4, 6, 8, 12]  # the whole run's history, copied forward
    assert s.best is not None and s.best["val_loss"] == min(loss for _, loss in s.val_curve)
    assert read_samples(FIXTURES / "nova-chat-tiny").startswith("# Nova chat samples at step 12")


def test_a_pretraining_session_has_no_best_model():
    s = read_nova_output(FIXTURES / "nova-trial-b")
    assert s.best is None and s.val_curve  # pretraining validation records still form a curve


def test_fine_tuning_downloads_skip_the_checkpoint_and_both_exports():
    pattern = re.compile(SMALL_CHAT_FILES)
    for wanted in ("session.json", "metrics.jsonl", "best.json", "samples.md", "nova-chat-a.log"):
        assert pattern.search(wanted)
    for big in ("ckpt/step_00000100/state/manifest.ocdbt", "ckpt/step_00000100/meta.json",
                "nova-chat-best/_METADATA", "nova-params-bf16/d/0123abcd"):
        assert not pattern.search(big)
