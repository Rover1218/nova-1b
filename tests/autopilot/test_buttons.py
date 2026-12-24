from __future__ import annotations

import pytest

from autopilot.buttons import BUTTONS, press
from autopilot.state import LoopState, Pending, State

PAUSED_NOVA = LoopState(stage="paused", job="nova-train-a", folder="nova-train-a", reason="loss rose",
                        resume=Pending("nova-train-b"), last={"end_step": 3600, "data_offset": 0},
                        candidate={"end_step": 6700, "data_offset": 0})


def test_retry_with_new_data_trains_the_suspect_session_again_on_a_new_stream():
    nova = press(State(loops={"nova": PAUSED_NOVA}), "pretraining-retry-new-data").loop("nova")
    assert (nova.stage, nova.pending, nova.last, nova.candidate) == (
        "ready", Pending("nova-train-a", "normal", 1), {"end_step": 3600, "data_offset": 0}, None)


def test_roll_back_one_trains_it_again_on_the_same_stream():
    assert press(State(loops={"nova": PAUSED_NOVA}), "pretraining-roll-back-one").loop("nova").pending == \
        Pending("nova-train-a")


def test_continue_accepts_and_moves_on_and_buttons_leave_running_loops_alone():
    assert press(State(loops={"nova": PAUSED_NOVA}), "pretraining-continue").loop("nova").pending == \
        Pending("nova-train-b")
    running = LoopState(stage="waiting", job="nova-train-a", folder="nova-train-a")
    assert press(State(loops={"nova": running}), "pretraining-retry-new-data").loop("nova") == running


def test_recheck_starts_a_fresh_check_and_stop_finishes_writing():
    state = State(loops={"qwen_check": LoopState(job="llm-distill-verify-b", last={"checked_total": 40},
                                                 notes=("lang:swift",)),
                         "qwen_write": LoopState(stage="waiting", job="llm-distill-gen-a")})
    check = press(state, "qwen-recheck").loop("qwen_check")
    assert (check.stage, check.pending, check.last, check.notes, check.job) == (
        "ready", Pending("llm-distill-verify-a-start"), None, (), None)
    assert press(state, "qwen-stop-and-finish").loop("qwen_write").stop_after == "finish"
    assert press(State(loops={}), "qwen-stop-and-finish").loop("qwen_write").stage == "finished"


def test_approving_the_data_is_recorded_and_unknown_buttons_are_refused():
    built = State(loops={"qwen_final": LoopState(stage="finished", job="llm-sft-qwen")})
    assert press(built, "qwen-approve-data").approved_qwen
    assert len(BUTTONS) == 10
    with pytest.raises(ValueError, match="unknown button"):
        press(State(loops={}), "launch-rockets")


def test_fine_tuning_continue_resumes_a_paused_run():
    paused = LoopState(stage="paused", job="nova-chat-a", folder="nova-chat-a-start", reason="x",
                       resume=Pending("nova-chat-b"))
    assert press(State(loops={"chat": paused}), "fine-tuning-continue").loop("chat").pending == Pending("nova-chat-b")


def test_fine_tuning_without_qwen_keeps_the_math_set_optional():
    from nova.config import parse_mix

    mix = parse_mix(press(State(loops={}), "fine-tuning-without-qwen").chat_mix)
    assert [(d.name, d.times, d.required) for d in mix] == [("sft", 1, True), ("sft-math", 2, False)]


def test_fine_tuning_without_qwen_sets_the_mix_only_before_fine_tuning_starts():
    assert press(State(loops={}), "fine-tuning-without-qwen").chat_mix == ("sft=1", "sft-math=2:optional")
    held = State(loops={"chat": LoopState(stage="hold", reason="waiting for the Qwen data")})
    assert press(held, "fine-tuning-without-qwen").chat_mix == ("sft=1", "sft-math=2:optional")
    for stage in ("waiting", "ready", "paused", "finished"):
        started = State(loops={"chat": LoopState(stage=stage, job="nova-chat-a")})
        with pytest.raises(ValueError, match="already started"):  # its data is part of the run: it cannot change
            press(started, "fine-tuning-without-qwen")


@pytest.mark.parametrize("final", [LoopState(), LoopState(stage="waiting", job="llm-sft-qwen"),
                                   LoopState(stage="paused", job="llm-sft-qwen")])
def test_approving_the_qwen_data_before_it_is_built_is_refused(final):
    with pytest.raises(ValueError, match="not built yet"):
        press(State(loops={"qwen_final": final}), "qwen-approve-data")
