from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from autopilot.decision import continue_loop
from autopilot.quota import Charge
from autopilot.state import (HISTORY_LIMIT, LOOPS, LoopState, Pending, State, load_state, save_state, state_from_json,
                             state_to_json)

NOW = datetime(2026, 10, 15, 15, 0, tzinfo=timezone.utc)


def sample_state() -> State:
    nova = LoopState(stage="waiting", job="nova-train-b", folder="nova-train-b-from-trial", version=1,
                     pushed_at="2026-10-15T13:14+00:00", last={"end_step": 477, "mean_loss": 5.0},
                     resume=Pending("nova-train-a"), notes=("lang:swift",))
    return State(loops={"nova": nova, "qwen_write": LoopState(pending=Pending("llm-distill-gen-b", "probe", None))},
                 charges=(Charge("gpu", NOW, 8.5),), identity={"prompt_version": "2026-10-15.4"}, code_commit="abc")


def test_state_survives_a_round_trip_through_json(tmp_path):
    state = sample_state()
    assert state_from_json(state_to_json(state)) == state
    save_state(tmp_path / "s" / "state.json", state)
    assert load_state(tmp_path / "s" / "state.json") == state


def test_a_missing_state_file_says_how_to_start(tmp_path):
    with pytest.raises(FileNotFoundError, match="autopilot init"):
        load_state(tmp_path / "state.json")


def test_unknown_loops_are_idle_and_history_is_bounded():
    state = State(loops={})
    assert state.loop("qwen_final") == LoopState()
    for i in range(HISTORY_LIMIT + 5):
        state = state.with_history(NOW, "nova", f"entry {i}")
    assert len(state.history) == HISTORY_LIMIT and state.history[-1]["text"] == f"entry {HISTORY_LIMIT + 4}"


def test_continue_accepts_a_session_held_for_review_and_pushes_what_was_held_back():
    paused = LoopState(stage="paused", reason="loss rose", resume=Pending("nova-train-a"),
                       last={"end_step": 3600}, candidate={"end_step": 6700}, failures=1)
    resumed = continue_loop(paused)
    assert (resumed.stage, resumed.pending, resumed.last, resumed.before_last) == (
        "ready", Pending("nova-train-a"), {"end_step": 6700}, {"end_step": 3600})
    assert resumed.candidate is None and resumed.failures == 0 and resumed.reason is None
    assert continue_loop(replace(paused, stage="waiting")) == replace(paused, stage="waiting")


def test_the_owners_fine_tuning_choices_survive_a_round_trip():
    state = replace(sample_state(), chat_mix=("sft=1",),
                    nova_finish={"from_step": 20_000, "total_steps": 23_530, "anneal_start": 20_000,
                                 "config_hash": "abcd"})
    assert state_from_json(state_to_json(state)) == state
    assert LOOPS[-1] == "chat"


def test_a_state_written_before_the_fine_tuning_loop_still_loads():
    data = json.loads(state_to_json(sample_state()))
    for key in ("chat_mix", "nova_finish"):
        data.pop(key, None)
    old = state_from_json(json.dumps(data))
    assert old == sample_state() and old.chat_mix == () and old.nova_finish is None
    assert old.loop("chat") == LoopState()
