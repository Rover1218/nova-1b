from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from autopilot.config import load_settings
from autopilot.decision import continue_loop
from autopilot.observe import NovaSession
from autopilot.rules_nova import decide_nova
from autopilot.state import LoopState, Pending

CFG = load_settings(Path(__file__).resolve().parents[2] / "autopilot.toml").nova
FIRST = LoopState(stage="waiting", job="nova-train-b", folder="nova-train-b-from-trial", version=1,
                  last={"end_step": 477, "mean_loss": 5.0, "last_val": 4.9, "data_offset": 0, "phase": "main",
                        "val_rises": 0})


def session(start=477, end=3600, reason="time_budget", saved=True, loss=4.6, val=4.5, offset=0,
            config_hash="71a029af02589d2b", phases=("main",)) -> NovaSession:
    return NovaSession(start, end, reason, saved, config_hash, offset, 8.2, loss, val, phases)


def test_a_good_session_hands_over_to_its_partner_not_to_the_first_session_folder():
    d = decide_nova(FIRST, "complete", session(), CFG)
    assert (d.loop.stage, d.loop.pending) == ("ready", Pending("nova-train-a"))
    assert d.loop.last["end_step"] == 3600 and d.loop.before_last["end_step"] == 477 and not d.notices


def test_a_kaggle_failure_retries_the_same_folder_once_then_pauses():
    first = decide_nova(FIRST, "error", None, CFG)
    assert (first.loop.stage, first.loop.pending) == ("ready", Pending("nova-train-b-from-trial"))
    second = decide_nova(replace(first.loop, stage="waiting"), "error", None, CFG)
    assert second.loop.stage == "paused" and second.notices[0].level == "alert"
    assert second.loop.resume == Pending("nova-train-b-from-trial")


def test_a_spike_retries_from_the_last_good_checkpoint_with_new_data_then_pauses():
    first = decide_nova(FIRST, "error", session(end=2000, reason="spike", saved=False), CFG)
    assert first.loop.pending == Pending("nova-train-b-from-trial", "normal", 1)
    assert first.notices[0].level == "warning"
    second = decide_nova(replace(first.loop, stage="waiting"), "error",
                         session(end=2100, reason="spike", saved=False, offset=1), CFG)
    assert second.loop.stage == "paused" and second.notices[0].button == "pretraining-retry-new-data"


@pytest.mark.parametrize(("kwargs", "reason"), [
    ({"config_hash": "ffff"}, "fingerprint"),
    ({"start": 300}, "started at step"),
    ({"reason": "max_steps"}, "unexpected stop reason"),
    ({"end": 700}, "only 223 new steps"),
    ({"loss": 5.2}, "training loss rose"),
    ({"val": 5.0}, "validation loss rose"),
])
def test_suspicious_sessions_pause_for_the_owner(kwargs, reason):
    d = decide_nova(FIRST, "complete", session(**kwargs), CFG)
    assert d.loop.stage == "paused" and reason in d.loop.reason and d.notices[0].level == "alert"


def test_continuing_after_a_review_pause_accepts_the_session():
    paused = decide_nova(FIRST, "complete", session(loss=5.2), CFG).loop
    resumed = continue_loop(paused)
    assert resumed.pending == Pending("nova-train-a") and resumed.last["end_step"] == 3600


def test_loss_is_not_compared_across_a_phase_change():
    d = decide_nova(FIRST, "complete", session(loss=5.2, phases=("main", "anneal-long")), CFG)
    assert d.loop.stage == "ready"


def test_validation_rising_two_sessions_in_a_row_pauses():
    once = decide_nova(FIRST, "complete", session(val=4.92), CFG)
    assert once.loop.stage == "ready" and once.loop.last["val_rises"] == 1
    twice = decide_nova(replace(once.loop, stage="waiting", job="nova-train-a", folder="nova-train-a"), "complete",
                        session(start=3600, end=6700, val=4.94), CFG)
    assert twice.loop.stage == "paused" and "two sessions" in twice.loop.reason


def test_a_short_session_continues_with_a_warning_and_a_probe_needs_only_a_few_steps():
    short = decide_nova(FIRST, "complete", session(end=1500), CFG)
    assert short.loop.stage == "ready" and short.notices[0].level == "warning"
    probe = decide_nova(replace(FIRST, variant="probe", probe=True), "complete", session(end=650), CFG)
    assert probe.loop.stage == "ready" and not probe.notices and not probe.loop.probe


def test_the_last_session_finishes_the_loop_with_a_milestone():
    d = decide_nova(FIRST, "complete", session(end=65_000, reason="finished"), CFG)
    assert d.loop.stage == "finished" and d.notices[0].level == "milestone"


def test_a_fill_in_session_is_short_on_purpose_so_it_raises_no_warning():
    d = decide_nova(replace(FIRST, variant="fill"), "complete", session(end=1400), CFG)
    assert d.loop.stage == "ready" and not d.notices
