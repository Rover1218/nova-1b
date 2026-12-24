"""Tests for the whole-branch review's findings (C1, I1-I8, M4); each failed before its fix."""
from __future__ import annotations

import subprocess
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from autopilot.buttons import press
from autopilot.cli import main
from autopilot.config import load_settings
from autopilot.decision import Notice
from autopilot.deploy import run_deploy
from autopilot.engine import Context, step
from autopilot.kaggle_io import KaggleCli, KaggleError, parse_pushed_version
from autopilot.notify import GitHubNotifier
from autopilot.observe import CheckReport
from autopilot.rules_qwen import decide_check, decide_write
from autopilot.state import LoopState, Pending, State, save_state
from tests.autopilot.fakes import FakeKaggle, FakeNotifier, gen_output, nova_output
from tests.autopilot.test_deploy import IDENTITY, Runner, kaggle_serving

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = replace(load_settings(ROOT / "autopilot.toml"), dry_run=False)
NOW = datetime(2026, 10, 15, 22, 0, tzinfo=timezone.utc)
NOVA_PAUSED = LoopState(stage="paused", job="nova-train-a", folder="nova-train-a", reason="training loss rose",
                        resume=Pending("nova-train-b"), candidate={"end_step": 6700}, last={"end_step": 3600},
                        alert_issue=55)
WRITE_PAUSED = LoopState(stage="paused", reason="bad", resume=Pending("llm-distill-gen-b"), alert_issue=7)
NOVA_WAIT = LoopState(stage="waiting", job="nova-train-b", folder="nova-train-b-from-trial", version=1,
                      pushed_at="2026-10-15T13:14+00:00",
                      last={"end_step": 477, "mean_loss": 5.0, "last_val": 4.9, "data_offset": 0, "phase": "main"})
WRITE_WAIT = LoopState(stage="waiting", job="llm-distill-gen-a", folder="llm-distill-gen-a-start", version=9)
REPORT = CheckReport(14, 28, 28, "complete", 0.5, {"chat": (60, 60), "code:python": (180, 440)}, {},
                     {"code": 650, "chat": 350})


def deploy(state, which, tmp_path, settings=SETTINGS, diff="src/llmdata/distill/verify.py\n", notifier=None,
           kaggle=None):
    return run_deploy(state, which, settings, kaggle or kaggle_serving(True), notifier or FakeNotifier(), NOW,
                      repo=tmp_path, python="python", run=Runner(tmp_path, diff=diff), sleep=lambda s: None,
                      identity=lambda: IDENTITY, clock=iter(range(100)).__next__)


def round_of(state, kaggle, tmp_path, notifier=None, settings=SETTINGS):
    return step(state, Context(settings, kaggle, notifier or FakeNotifier(), tmp_path / "jobs", NOW))


def test_c1_a_qwen_deploy_that_touches_nova_code_leaves_paused_pretraining_paused(tmp_path):
    notifier = FakeNotifier()
    state = State(loops={"qwen_write": WRITE_PAUSED, "nova": NOVA_PAUSED}, identity=IDENTITY, code_commit="old")
    after = deploy(state, "qwen", tmp_path, diff="src/nova/train.py\n", notifier=notifier)
    nova = after.loop("nova")
    assert (nova.stage, nova.candidate, nova.alert_issue, nova.probe) == ("paused", {"end_step": 6700}, 55, True)
    assert [issue for issue, _ in notifier.closed] == [7]


def test_i5_a_deploy_keeps_a_session_held_for_review_paused_and_says_what_to_press(tmp_path):
    notifier = FakeNotifier()
    after = deploy(State(loops={"nova": NOVA_PAUSED}, identity=IDENTITY, code_commit="old"), "pretraining",
                   tmp_path, notifier=notifier)
    nova = after.loop("nova")
    assert (nova.stage, nova.probe, nova.alert_issue) == ("paused", True, 55) and not notifier.closed
    assert notifier.comments and "pretraining-roll-back-one" in notifier.comments[0][1]


def test_i7_a_dry_run_deploy_tests_and_guards_but_uploads_nothing(tmp_path):
    kaggle = kaggle_serving(True)
    state = State(loops={"qwen_write": WRITE_PAUSED}, identity=IDENTITY, code_commit="old")
    after = deploy(state, "qwen", tmp_path, settings=replace(SETTINGS, dry_run=True), kaggle=kaggle)
    assert not kaggle.dataset_versions and after.loops == state.loops


def test_i1_a_bad_file_in_one_loop_does_not_stop_the_others_and_alerts_once(tmp_path):
    kaggle = FakeKaggle()
    kaggle.statuses.update({"nova-train-b": "complete", "llm-distill-gen-a": "complete"})
    kaggle.outputs["nova-train-b"] = {"session.json": '{"start_step": 477', "metrics.jsonl": ""}  # cut off
    kaggle.outputs["llm-distill-gen-a"] = gen_output(14, 14)
    notifier = FakeNotifier()
    after = round_of(State(loops={"nova": NOVA_WAIT, "qwen_write": WRITE_WAIT}), kaggle, tmp_path, notifier)
    assert "llm-distill-verify-a" in [slug for slug, _ in kaggle.pushed]
    assert after.loop("nova").stage == "waiting" and "error" in after.loop("nova").notes
    round_of(after, kaggle, tmp_path, notifier)
    assert len([n for n in notifier.notices if "autopilot error" in n.title]) == 1


class FailingNotifier(FakeNotifier):
    def notice(self, notice):
        raise RuntimeError("gh: body is too long")


def test_i1_a_failing_issue_does_not_stop_the_round(tmp_path):
    kaggle = FakeKaggle()
    kaggle.statuses.update({"nova-train-b": "complete", "llm-distill-gen-a": "complete"})
    kaggle.outputs["nova-train-b"] = nova_output(477, 3600, loss=5.6, val=4.5)  # loss rose: an alert
    kaggle.outputs["llm-distill-gen-a"] = gen_output(14, 14)
    after = round_of(State(loops={"nova": NOVA_WAIT, "qwen_write": WRITE_WAIT}), kaggle, tmp_path, FailingNotifier())
    assert after.loop("nova").stage == "paused" and "llm-distill-verify-a" in [slug for slug, _ in kaggle.pushed]


def test_i1_issue_bodies_are_cut_to_githubs_limit():
    bodies = []

    def gh(args):
        if "--body-file" in args:
            bodies.append(Path(args[args.index("--body-file") + 1]).read_text(encoding="utf-8"))
        return 0, "https://github.com/x/y/issues/3\n" if "create" in args else ""

    GitHubNotifier(gh).notice(Notice("milestone", "Qwen data ready", "x" * 100_000, "qwen-approve-data"))
    assert bodies and len(bodies[0]) <= 65_536 and "cut" in bodies[0]


@pytest.mark.parametrize(("running", "adopted"), [("nova-train-a", "nova-train-a"), ("nova-train-b", "nova-train-b")])
def test_i2_a_job_already_running_is_followed_not_pushed_again(tmp_path, running, adopted):
    kaggle = FakeKaggle()
    kaggle.statuses[running] = "running"
    ready = LoopState(stage="ready", job="nova-train-b", folder="nova-train-b", pending=Pending("nova-train-a"))
    notifier = FakeNotifier()
    after = round_of(State(loops={"nova": ready}), kaggle, tmp_path, notifier)
    assert not kaggle.pushed and (after.loop("nova").stage, after.loop("nova").job) == ("waiting", adopted)
    assert notifier.notices[0].level == "warning"


def test_i2_a_push_without_a_version_number_and_a_hung_command_are_handled():
    assert parse_pushed_version("Kernel version successfully pushed.  Please check progress at …") is None

    def hung(args):
        raise subprocess.TimeoutExpired(args, 3600)

    with pytest.raises(KaggleError, match="timed out"):
        KaggleCli("u", run=hung).status("j")


def test_i3_a_cancelled_job_that_never_ran_is_not_charged_its_queue_time(tmp_path):
    kaggle = FakeKaggle()
    kaggle.statuses["nova-train-b"] = "cancelled"
    waiting = replace(NOVA_WAIT, pushed_at=(NOW - timedelta(hours=14)).isoformat(timespec="minutes"))
    after = round_of(State(loops={"nova": waiting}), kaggle, tmp_path)
    assert sum(c.hours for c in after.charges) == 0 and kaggle.pushed


def test_i4_stop_and_finish_holds_even_when_the_last_session_errors():
    running = LoopState(stage="waiting", job="llm-distill-gen-b", folder="llm-distill-gen-b", stop_after="finish")
    assert decide_write(running, "error", None, SETTINGS.qwen).loop.stage == "finished"
    paused = decide_write(replace(running, stop_after="the checked answers look wrong"), "error", None,
                          SETTINGS.qwen).loop
    assert paused.stage == "paused" and paused.resume == Pending("llm-distill-gen-b")


def test_i6_recheck_waits_for_the_running_check():
    running = LoopState(stage="waiting", job="llm-distill-verify-b", folder="llm-distill-verify-b")
    pressed = press(State(loops={"qwen_check": running}), "qwen-recheck").loop("qwen_check")
    assert (pressed.stage, pressed.job, pressed.stop_after) == ("waiting", "llm-distill-verify-b", "recheck")
    done = decide_check(pressed, "complete", REPORT, LoopState(), SETTINGS.qwen).check.loop
    assert (done.stage, done.pending, done.job, done.last) == ("ready", Pending("llm-distill-verify-a-start"), None,
                                                               None)


def test_i8_a_laptop_step_pushes_only_with_live(tmp_path):
    settings_path = tmp_path / "autopilot.toml"
    settings_path.write_text((ROOT / "autopilot.toml").read_text(encoding="utf-8")
                             .replace("dry_run = true", "dry_run = false"), encoding="utf-8")
    state_path = tmp_path / "state.json"
    save_state(state_path, State(loops={"nova": LoopState(stage="ready", job="nova-train-b",
                                                          pending=Pending("nova-train-a"))}))
    common = ["--settings", str(settings_path), "--state", str(state_path), "--jobs-root", str(tmp_path / "jobs")]
    kaggle = FakeKaggle()
    assert main([*common, "step"], kaggle=kaggle, notifier=FakeNotifier()) == 0
    assert not kaggle.pushed
    assert main([*common, "--live", "step"], kaggle=kaggle, notifier=FakeNotifier()) == 0
    assert [slug for slug, _ in kaggle.pushed] == ["nova-train-a"]


def test_m4_a_failing_pin_keeps_the_status_issue():
    def gh(args):
        if args[1:3] == ["issue", "pin"]:
            return 1, "pinning is not allowed"
        return 0, "https://github.com/x/y/issues/9\n" if "create" in args else ""

    assert GitHubNotifier(gh).status("body", None) == 9


class FirstPushKaggle(FakeKaggle):
    """Kaggle as it really answers for a partner job that was never pushed."""

    def status(self, slug):
        if slug == "nova-train-b" and "nova-train-b" not in self.versions:
            return "missing"
        return super().status(slug)


def test_a_partner_that_was_never_pushed_does_not_block_the_first_push(tmp_path):
    kaggle = FirstPushKaggle()
    ready = LoopState(stage="ready", job="nova-train-a", folder="nova-train-a", pending=Pending("nova-train-a"))
    after = round_of(State(loops={"nova": ready}), kaggle, tmp_path)
    assert [slug for slug, _ in kaggle.pushed] == ["nova-train-a"] and after.loop("nova").stage == "waiting"
