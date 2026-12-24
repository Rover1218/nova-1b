from __future__ import annotations

import shutil
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from autopilot.cli import _press, main
from autopilot.state import LoopState, Pending, State, load_state
from tests.autopilot.fakes import FakeKaggle, FakeNotifier

ROOT = Path(__file__).resolve().parents[2]
TRIAL = Path(__file__).parent / "fixtures" / "nova-trial-b"


def settings_copy(tmp_path: Path) -> Path:
    path = tmp_path / "autopilot.toml"
    shutil.copyfile(ROOT / "autopilot.toml", path)
    return path


def test_init_then_status_then_quota_then_a_button(tmp_path, capsys):
    common = ["--settings", str(settings_copy(tmp_path)), "--state", str(tmp_path / "state.json"),
              "--jobs-root", str(tmp_path / "jobs")]
    assert main([*common, "init", "--nova-version", "1", "--nova-previous", str(TRIAL), "--qwen-version", "9",
                 "--code-commit", "592fabf", "--gpu-used", "9.4", "--tpu-used", "1.5"]) == 0
    state = load_state(tmp_path / "state.json")
    assert state.loop("nova").folder == "nova-train-b-from-trial" and state.loop("nova").last["end_step"] == 477
    assert state.loop("qwen_write").folder == "llm-distill-gen-a-start" and state.identity["prompt_version"]
    assert main([*common, "status"]) == 0 and "Pretraining" in capsys.readouterr().out
    assert main([*common, "quota-used", "2", "gpu"]) == 0
    assert len(load_state(tmp_path / "state.json").charges) == 3
    kaggle, notifier = FakeKaggle(), FakeNotifier()
    kaggle.statuses.update({"nova-train-b": "running", "llm-distill-gen-a": "running"})
    assert main([*common, "button", "qwen-approve-data"], kaggle=kaggle, notifier=notifier) == 0
    assert not load_state(tmp_path / "state.json").approved_qwen and notifier.bodies  # no Qwen data built yet
    assert notifier.notices[0].title == "qwen-approve-data: nothing was changed"


def test_init_refuses_to_overwrite_a_state(tmp_path):
    common = ["--settings", str(settings_copy(tmp_path)), "--state", str(tmp_path / "state.json")]
    args = ["init", "--nova-version", "1", "--nova-previous", str(TRIAL), "--qwen-version", "9", "--code-commit", "x"]
    assert main([*common, *args]) == 0
    assert main([*common, *args]) == 1


def test_a_refused_button_changes_nothing_and_says_why():
    notifier = FakeNotifier()
    state = State(loops={"nova": LoopState(stage="paused", job="nova-train-a", folder="nova-train-a",
                                           resume=Pending("nova-train-b"), last={"end_step": 60_000})})
    after = _press(state, "pretraining-finish-early", notifier, datetime(2026, 12, 1, tzinfo=timezone.utc))
    assert after.loops == state.loops and after.nova_finish is None
    assert notifier.notices[0].level == "warning" and "nothing to finish early" in notifier.notices[0].body


FINISH_FROM = LoopState(stage="paused", job="nova-train-a", folder="nova-train-a", resume=Pending("nova-train-b"),
                        last={"end_step": 20_000})


def test_finish_early_says_what_it_did_and_refuses_a_second_press():
    notifier, now = FakeNotifier(), datetime(2026, 11, 1, tzinfo=timezone.utc)
    after = _press(State(loops={"nova": FINISH_FROM}), "pretraining-finish-early", notifier, now)
    notice = notifier.notices[-1]
    assert after.nova_finish["total_steps"] == 23_530
    assert notice.title == "Pretraining will finish early" and "step 20,000" in notice.body and "23,530" in notice.body
    again = _press(after, "pretraining-finish-early", notifier, now)
    assert again.nova_finish == after.nova_finish
    assert notifier.notices[-1].title == "pretraining-finish-early: nothing was changed"


def test_finish_early_asked_during_a_session_says_when_it_will_apply():
    notifier = FakeNotifier()
    running = LoopState(stage="waiting", job="nova-train-b", folder="nova-train-b", last={"end_step": 20_000})
    after = _press(State(loops={"nova": running}), "pretraining-finish-early", notifier,
                   datetime(2026, 11, 1, tzinfo=timezone.utc))
    notice = notifier.notices[-1]
    assert after.loop("nova").stop_after == "finish-early" and after.nova_finish is None
    assert notice.title == "Pretraining will finish early" and "`nova-train-b`" in notice.body
    assert "23,530" in notice.body  # the estimate from the last accepted step


def test_a_refusal_that_cannot_be_emailed_does_not_stop_the_run():
    class Broken(FakeNotifier):
        def notice(self, notice):
            raise RuntimeError("gh failed")

    state = State(loops={"nova": replace(FINISH_FROM, last={"end_step": 60_000})})
    after = _press(state, "pretraining-finish-early", Broken(), datetime(2026, 12, 1, tzinfo=timezone.utc))
    assert after.loops == state.loops and "refused" in after.history[-1]["text"]
