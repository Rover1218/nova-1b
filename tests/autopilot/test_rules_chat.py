from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from autopilot.config import load_settings
from autopilot.decision import continue_loop
from autopilot.observe import NovaSession
from autopilot.rules_chat import START, WAITING, decide_chat, next_chat
from autopilot.state import LoopState, Pending

CFG = load_settings(Path(__file__).resolve().parents[2] / "autopilot.toml").nova
HASH = "c4a7c4a7c4a7c4a7"
FINISHED_NOVA = LoopState(stage="finished", job="nova-train-a", last={"end_step": 65_000})
BUILT = LoopState(stage="finished", job="llm-sft-qwen")
FIRST = LoopState(stage="waiting", job="nova-chat-a", folder=START, version=1)


def session(start=0, end=3_400, reason="time_budget", saved=True, offset=0, config_hash=HASH, best=(3_000, 1.9),
            curve=((500, 2.4), (3_000, 1.9))) -> NovaSession:
    return NovaSession(start, end, reason, saved, config_hash, offset, 8.2, 1.8, curve[-1][1] if curve else None,
                       ("chat",), None if best is None else {"step": best[0], "val_loss": best[1]}, curve)


def test_fine_tuning_waits_for_pretraining():
    for nova in (LoopState(stage="waiting", job="nova-train-b"), LoopState(stage="paused", job="nova-train-b")):
        d = next_chat(LoopState(), nova, BUILT, approved=True, custom_mix=False)
        assert d.loop == LoopState() and not d.notices


def test_without_the_qwen_data_it_holds_and_says_so_once():
    writing = LoopState(stage="waiting", job="llm-distill-gen-a")
    d = next_chat(LoopState(), FINISHED_NOVA, LoopState(), approved=False, custom_mix=False)
    assert (d.loop.stage, d.loop.reason, d.loop.pending) == ("hold", WAITING, None)
    [notice] = d.notices
    assert notice.button is None and "fine-tuning-without-qwen" in notice.body
    again = next_chat(d.loop, FINISHED_NOVA, writing, approved=False, custom_mix=False)
    assert again.loop == d.loop and not again.notices


def test_built_but_not_approved_asks_for_the_approval():
    d = next_chat(LoopState(), FINISHED_NOVA, BUILT, approved=False, custom_mix=False)
    assert d.loop.stage == "hold" and d.notices[0].button == "qwen-approve-data"


def test_an_approval_given_before_the_data_is_built_still_waits_for_the_build():
    building = LoopState(stage="ready", pending=Pending("llm-sft-qwen"))
    assert next_chat(LoopState(), FINISHED_NOVA, building, approved=True, custom_mix=False).loop.stage == "hold"


def test_approved_data_or_the_owners_own_mix_starts_fine_tuning():
    held = LoopState(stage="hold", reason=WAITING)
    for loop, final, approved, custom in ((LoopState(), BUILT, True, False), (held, BUILT, True, False),
                                          (held, LoopState(), False, True)):
        d = next_chat(loop, FINISHED_NOVA, final, approved=approved, custom_mix=custom)
        assert (d.loop.stage, d.loop.pending, d.loop.reason) == ("ready", Pending(START), None)


def test_a_good_session_hands_over_to_its_partner_and_remembers_the_runs_fingerprint():
    d = decide_chat(FIRST, "complete", session(), "samples", CFG, "someone")
    assert (d.loop.stage, d.loop.pending) == ("ready", Pending("nova-chat-b")) and not d.notices
    assert d.loop.last["config_hash"] == HASH and d.loop.last["end_step"] == 3_400
    later = replace(d.loop, stage="waiting", job="nova-chat-b", folder="nova-chat-b", pending=None)
    after = decide_chat(later, "complete", session(3_400, 6_800), None, CFG, "someone")
    assert after.loop.pending == Pending("nova-chat-a")


def test_a_session_of_another_run_or_from_the_wrong_checkpoint_pauses():
    run = replace(FIRST, job="nova-chat-b", folder="nova-chat-b", last={"end_step": 3_400, "config_hash": HASH})
    other = decide_chat(run, "complete", session(3_400, 6_800, config_hash="ffffffffffffffff"), None, CFG, "u")
    assert other.loop.stage == "paused" and "fingerprint" in other.loop.reason
    jumped = decide_chat(run, "complete", session(0, 3_400), None, CFG, "u")
    assert jumped.loop.stage == "paused" and "started at step 0" in jumped.loop.reason


def test_finishing_or_overfitting_ends_the_run_with_the_chat_model_milestone():
    for reason in ("finished", "overfit"):
        d = decide_chat(FIRST, "complete", session(0, 6_900, reason=reason), "# Nova chat samples at step 6,500",
                        CFG, "someone")
        assert d.loop.stage == "finished" and d.loop.pending is None
        [notice] = d.notices
        assert notice.level == "milestone" and notice.title == "Nova chat model ready"
        assert "step 3,000" in notice.body and "1.900" in notice.body and "500: 2.400" in notice.body
        assert "someone/nova-chat-a" in notice.body and "# Nova chat samples" in notice.body


def test_the_milestone_survives_missing_samples_and_best():
    d = decide_chat(FIRST, "complete", session(0, 6_900, reason="finished", best=None, curve=()), None, CFG, "u")
    assert d.loop.stage == "finished" and "(samples.md was not found" in d.notices[0].body


def test_kaggle_failures_retry_once_then_pause():
    first = decide_chat(FIRST, "error", None, None, CFG, "u")
    assert (first.loop.stage, first.loop.pending) == ("ready", Pending(START))
    second = decide_chat(replace(first.loop, stage="waiting"), "error", None, None, CFG, "u")
    assert second.loop.stage == "paused" and second.notices[0].button == "fine-tuning-continue"


def test_an_unstable_session_retries_on_a_new_data_stream_then_pauses():
    first = decide_chat(FIRST, "error", session(0, 900, reason="nan", saved=False), None, CFG, "u")
    assert (first.loop.stage, first.loop.pending) == ("ready", Pending(START, "normal", 1))
    second = decide_chat(replace(first.loop, stage="waiting"), "error",
                         session(0, 800, reason="spike", saved=False, offset=1), None, CFG, "u")
    assert second.loop.stage == "paused" and second.loop.resume == Pending(START, "normal", 2)


def test_a_session_that_barely_trained_is_held_and_continue_accepts_it():
    d = decide_chat(FIRST, "complete", session(0, 120), None, CFG, "u")
    assert d.loop.stage == "paused" and d.loop.candidate["end_step"] == 120
    resumed = continue_loop(d.loop)
    assert (resumed.stage, resumed.pending, resumed.last["end_step"]) == ("ready", Pending("nova-chat-b"), 120)
