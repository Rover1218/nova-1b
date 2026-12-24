from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from autopilot.config import load_settings
from autopilot.deploy import WHEEL, build_and_upload, run_deploy
from autopilot.state import LoopState, Pending, State
from tests.autopilot.fakes import FakeKaggle, FakeNotifier

SETTINGS = replace(load_settings(Path(__file__).resolve().parents[2] / "autopilot.toml"), dry_run=False)
NOW = datetime(2026, 10, 15, 22, 0, tzinfo=timezone.utc)
IDENTITY = {"prompt_version": "2026-10-15.4", "nova_config_hash": "71a029af02589d2b"}
PAUSED = State(loops={"qwen_write": LoopState(stage="paused", reason="bad", resume=Pending("llm-distill-gen-b"),
                                              alert_issue=7),
                      "nova": LoopState(stage="waiting", job="nova-train-a")},
               identity=IDENTITY, code_commit="old")


class Runner:
    def __init__(self, repo: Path, tests_ok: bool = True, diff: str = "src/llmdata/distill/verify.py\n"):
        self.repo, self.tests_ok, self.diff, self.calls = repo, tests_ok, diff, []

    def __call__(self, args):
        self.calls.append(list(args))
        if "pytest" in args:
            return (0, "482 passed") if self.tests_ok else (1, "1 failed")
        if args[:2] == ["git", "rev-parse"]:
            return 0, "abcdef1234\n"
        if args[:2] == ["git", "diff"]:
            return 0, self.diff
        if "make-kaggle" in args:
            folder = self.repo / "out" / "kaggle" / "code-dataset"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / WHEEL).write_bytes(b"x" * 1234)
        return 0, ""


def kaggle_serving(new: bool) -> FakeKaggle:
    kaggle = FakeKaggle()
    kaggle.dataset_files = [(1000, "old")] + ([(1234, "new")] if new else [(1000, "old")] * 3)
    return kaggle


def build(tmp_path, runner, kaggle, identity=IDENTITY):
    return build_and_upload(PAUSED, SETTINGS, kaggle, runner, tmp_path, "python", identity=lambda: identity,
                            sleep=lambda s: None, timeout_seconds=3, clock=iter(range(100)).__next__)


def test_failing_tests_upload_nothing(tmp_path):
    kaggle = kaggle_serving(True)
    result = build(tmp_path, Runner(tmp_path, tests_ok=False), kaggle)
    assert not result.ok and "tests failed" in result.message and not kaggle.dataset_versions


CRASH = ("tests/nova/test_chat_best.py::test_a_best_is_exported PASSED  [ 71%]\n"
         "tests/nova/test_chat_best.py::test_best_is_kept \n"
         "Fatal Python error: Aborted\n\nThread 0x7f01 (most recent call first):\n"
         '  File "/usr/lib/python3.12/threading.py", line 355 in wait\n\n'
         "Current thread 0x7f00 (most recent call first):\n"
         '  File "/home/runner/work/Model/Model/src/nova/checkpoint.py", line 88 in save_checkpoint\n'
         '  File "/home/runner/work/Model/Model/tests/nova/test_chat_best.py", line 41 in test_best_is_kept\n'
         + '  File "/opt/hostedtoolcache/Python/3.12.15/x64/lib/python3.12/site-packages/pluggy/_hooks.py", '
           "line 513 in __call__\n" * 60
         + "\nExtension modules: numpy._core._multiarray_umath, pyarrow.lib (total: 87)\n")


def test_a_crash_report_names_the_test_that_crashed(tmp_path):
    result = build_and_upload(PAUSED, SETTINGS, kaggle_serving(True), lambda args: (134, CRASH), tmp_path, "python",
                              identity=lambda: IDENTITY)
    assert not result.ok and "crashed" in result.message
    assert "tests/nova/test_chat_best.py::test_best_is_kept" in result.message  # the last test that started
    assert "Fatal Python error: Aborted" in result.message
    assert "Thread 0x7f01 (most recent call first):" in result.message  # the dump itself, unfiltered
    assert "tests/nova/test_chat_best.py\", line 41 in test_best_is_kept" in result.message
    assert "src/nova/checkpoint.py\", line 88 in save_checkpoint" in result.message
    assert len(result.message) < 20_000


def test_the_tests_print_each_test_name_unbuffered_so_a_crash_shows_where_it_was(tmp_path):
    runner = Runner(tmp_path, tests_ok=False)
    build(tmp_path, runner, kaggle_serving(True))
    pytest_call = next(call for call in runner.calls if "pytest" in call)
    assert pytest_call[:2] == ["python", "-u"] and "-v" in pytest_call


def test_a_fix_that_changes_a_running_runs_settings_is_refused(tmp_path):
    kaggle = kaggle_serving(True)
    result = build(tmp_path, Runner(tmp_path), kaggle, {**IDENTITY, "prompt_version": "2026-10-20.5"})
    assert not result.ok and "prompt_version" in result.message and not kaggle.dataset_versions


def test_a_deploy_waits_until_kaggle_serves_the_new_package(tmp_path):
    result = build(tmp_path, Runner(tmp_path), kaggle_serving(True))
    assert result.ok and result.commit == "abcdef1234" and not result.nova_changed
    assert not build(tmp_path, Runner(tmp_path), kaggle_serving(False)).ok


def test_a_successful_deploy_resumes_the_loop_with_a_probe_and_closes_its_alert(tmp_path):
    notifier = FakeNotifier()
    state = run_deploy(PAUSED, "qwen", SETTINGS, kaggle_serving(True), notifier, NOW, repo=tmp_path,
                       python="python", run=Runner(tmp_path, diff="src/nova/train.py\n"), sleep=lambda s: None,
                       identity=lambda: IDENTITY, clock=iter(range(100)).__next__)
    write = state.loop("qwen_write")
    assert (write.stage, write.pending, write.probe, write.alert_issue) == ("ready", Pending("llm-distill-gen-b"),
                                                                            True, None)
    assert state.loop("nova").probe and state.code_commit == "abcdef1234" and notifier.closed[0][0] == 7


def test_a_failed_deploy_changes_nothing_and_alerts(tmp_path):
    notifier = FakeNotifier()
    state = run_deploy(PAUSED, "qwen", SETTINGS, kaggle_serving(True), notifier, NOW, repo=tmp_path,
                       python="python", run=Runner(tmp_path, tests_ok=False), sleep=lambda s: None,
                       identity=lambda: IDENTITY, clock=iter(range(100)).__next__)
    assert state.loops == PAUSED.loops and notifier.notices[0].level == "alert"


def _deploy(tmp_path, state, which="pretraining", notifier=None):
    return run_deploy(state, which, SETTINGS, kaggle_serving(True), notifier or FakeNotifier(), NOW, repo=tmp_path,
                      python="python", run=Runner(tmp_path, diff="src/nova/train.py\n"), sleep=lambda s: None,
                      identity=lambda: IDENTITY, clock=iter(range(100)).__next__)


def test_deploy_pretraining_leaves_fine_tuning_alone_until_it_has_started(tmp_path):
    for chat in (LoopState(), LoopState(stage="hold", reason="waiting for the Qwen data")):
        state = _deploy(tmp_path, replace(PAUSED, loops={**PAUSED.loops, "chat": chat}))
        assert state.loop("chat") == chat and state.loop("nova").probe


def test_deploy_pretraining_resumes_a_paused_fine_tuning_run_with_a_probe(tmp_path):
    notifier = FakeNotifier()
    chat = LoopState(stage="paused", job="nova-chat-a", folder="nova-chat-a-start", reason="x",
                     resume=Pending("nova-chat-b"), alert_issue=9)
    state = _deploy(tmp_path, replace(PAUSED, loops={**PAUSED.loops, "chat": chat}), notifier=notifier)
    resumed = state.loop("chat")
    assert (resumed.stage, resumed.pending, resumed.probe, resumed.alert_issue) == ("ready", Pending("nova-chat-b"),
                                                                                    True, None)
    assert (9, "Deployed abcdef1 (1,234 bytes).") in notifier.closed


def test_a_deploy_tells_a_held_fine_tuning_session_which_button_to_press(tmp_path):
    notifier = FakeNotifier()
    chat = LoopState(stage="paused", job="nova-chat-b", folder="nova-chat-b", reason="only 120 new steps",
                     resume=Pending("nova-chat-a"), candidate={"end_step": 3_520}, alert_issue=12)
    _deploy(tmp_path, replace(PAUSED, loops={**PAUSED.loops, "chat": chat}), notifier=notifier)
    [(issue, body)] = notifier.comments
    assert issue == 12 and "fine-tuning-continue" in body and "pretraining-" not in body
