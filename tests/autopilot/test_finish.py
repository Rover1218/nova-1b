from __future__ import annotations

from dataclasses import replace

import pytest

from autopilot.finish import FINISH, plan_finish, request_finish_early
from autopilot.state import LoopState, Pending, State

HELD = LoopState(stage="paused", job="nova-train-a", folder="nova-train-a", reason="loss rose",
                 resume=Pending("nova-train-b"), last={"end_step": 20_000}, candidate={"end_step": 23_600})


def test_the_plan_cools_down_from_the_last_accepted_step():
    plan = plan_finish(20_000)
    assert (plan["from_step"], plan["total_steps"], plan["anneal_start"]) == (20_000, 23_530, 20_000)
    assert plan["config_hash"] != "71a029af02589d2b"


def test_finish_early_redoes_a_held_session_from_the_checkpoint_before_it():
    state = request_finish_early(State(loops={"nova": HELD}))
    nova = state.loop("nova")
    assert (nova.stage, nova.pending, nova.candidate, nova.resume) == ("ready", Pending("nova-train-a"), None, None)
    assert state.nova_finish["from_step"] == 20_000


def test_finish_early_from_a_pause_or_a_wait_for_quota_pushes_what_was_next():
    paused = request_finish_early(State(loops={"nova": replace(HELD, candidate=None)}))
    assert paused.loop("nova").pending == Pending("nova-train-b")
    ready = LoopState(stage="ready", job="nova-train-a", folder="nova-train-a", pending=Pending("nova-train-b"),
                      last={"end_step": 20_000}, reason="waiting for TPU quota")
    assert request_finish_early(State(loops={"nova": ready})).loop("nova").pending == Pending("nova-train-b")


def test_finish_early_while_a_session_runs_waits_for_it():
    running = LoopState(stage="waiting", job="nova-train-b", folder="nova-train-b", last={"end_step": 20_000})
    state = request_finish_early(State(loops={"nova": running}))
    assert state.loop("nova").stop_after == FINISH and state.nova_finish is None


def test_finish_early_when_finished_or_already_finishing_is_refused_with_the_reason():
    done = State(loops={"nova": LoopState(stage="finished", last={"end_step": 65_000})})
    with pytest.raises(ValueError, match="already finished"):
        request_finish_early(done)
    finishing = request_finish_early(State(loops={"nova": replace(HELD, candidate=None)}))
    with pytest.raises(ValueError, match="already finishing early: it ends at step 23,530"):
        request_finish_early(finishing)
    asked = request_finish_early(State(loops={"nova": LoopState(stage="waiting", job="nova-train-b",
                                                               last={"end_step": 20_000})}))
    with pytest.raises(ValueError, match="already asked"):
        request_finish_early(asked)


def test_finish_early_near_the_planned_end_is_refused():
    with pytest.raises(ValueError, match="nothing to finish early"):
        request_finish_early(State(loops={"nova": replace(HELD, last={"end_step": 60_000})}))
