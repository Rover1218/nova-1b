"""The actions in the Run-workflow drop-down (deploys are in deploy.py)."""
from __future__ import annotations

from dataclasses import replace

from autopilot.decision import continue_loop
from autopilot.finish import request_finish_early
from autopilot.rules_chat import CONTINUE as CHAT_CONTINUE, WITHOUT_QWEN
from autopilot.rules_qwen import VERIFY_START
from autopilot.state import LoopState, Pending, State

BUTTONS = ("pretraining-continue", "pretraining-retry-new-data", "pretraining-roll-back-one",
           "pretraining-finish-early", "qwen-continue", "qwen-recheck", "qwen-stop-and-finish", "qwen-approve-data",
           CHAT_CONTINUE, WITHOUT_QWEN)
WITHOUT_QWEN_MIX = ("sft=1", "sft-math=2:optional")  # fine-tune on llm-sft, plus the math set when it exists


def press(state: State, name: str) -> State:
    nova, write, check, final = (state.loop(n) for n in ("nova", "qwen_write", "qwen_check", "qwen_final"))
    if name == "pretraining-continue":
        return state.with_loop("nova", continue_loop(nova))
    if name == "pretraining-retry-new-data":
        return state.with_loop("nova", _retry(nova, new_data=True))
    if name == "pretraining-roll-back-one":
        return state.with_loop("nova", _retry(nova, new_data=False))
    if name == "pretraining-finish-early":
        return request_finish_early(state)
    if name == "qwen-continue":
        return (state.with_loop("qwen_write", continue_loop(write)).with_loop("qwen_check", continue_loop(check))
                .with_loop("qwen_final", continue_loop(final)))
    if name == "qwen-recheck":
        if check.stage == "waiting":  # never abandon a running check: re-check when it ends
            return state.with_loop("qwen_check", replace(check, stop_after="recheck"))
        return state.with_loop("qwen_check", replace(check, stage="ready", pending=Pending(VERIFY_START), job=None,
                                                     last=None, notes=(), failures=0, reason=None, resume=None))
    if name == "qwen-stop-and-finish":
        return state.with_loop("qwen_write", request_finish(write))
    if name == "qwen-approve-data":
        if final.stage != "finished":  # an early approval would let fine-tuning use data nobody has read
            raise ValueError("the Qwen data is not built yet, so there is nothing to approve. Press "
                             "qwen-approve-data after the email \"Qwen data ready: please read 20 answers\".")
        return replace(state, approved_qwen=True)
    if name == CHAT_CONTINUE:
        return state.with_loop("chat", continue_loop(state.loop("chat")))
    if name == WITHOUT_QWEN:
        if state.loop("chat").stage not in ("idle", "hold"):  # a running run keeps its data: its fingerprint holds it
            raise ValueError("fine-tuning has already started with its data, which is part of the run's "
                             "fingerprint; the mix can only be changed before fine-tuning starts.")
        return replace(state, chat_mix=WITHOUT_QWEN_MIX)
    raise ValueError(f"unknown button {name!r}; choose from {', '.join(BUTTONS)}")


def _retry(nova: LoopState, new_data: bool) -> LoopState:
    """Train the suspect session's job again: it attaches its partner, whose checkpoint is the one before."""
    if nova.stage != "paused" or not nova.folder:
        return nova
    offset = None
    if new_data:
        used = [(nova.last or {}).get("data_offset", 0), (nova.candidate or {}).get("data_offset", 0),
                nova.resume.data_offset if nova.resume and nova.resume.data_offset is not None else 0]
        offset = max(used) + 1
    return replace(nova, stage="ready", pending=Pending(nova.folder, "normal", offset), resume=None, candidate=None,
                   reason=None, failures=0, unhealthy=0)


def request_finish(write: LoopState) -> LoopState:
    if write.stage == "waiting":
        return replace(write, stop_after="finish")
    if write.stage == "finished":
        return write
    return replace(write, stage="finished", pending=None, resume=None, reason="stopped by the owner")
