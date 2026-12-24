"""Pretraining → Finish early: cool down from the last accepted checkpoint under a new, shorter config."""
from __future__ import annotations

from dataclasses import replace

from autopilot.decision import Notice
from autopilot.state import LoopState, Pending, State
from nova.config import MODELS, TRAIN_PRESETS, config_hash, finish_early

FINISH = "finish-early"  # LoopState.stop_after: apply when the running session ends
TITLE = "Pretraining will finish early"
NO_UNDO = ("\n\nThere is no button to undo this. If it was a mistake, ask for help before the next session ends "
           "(paste this issue into an AI assistant together with README.md).")


def plan_finish(step: int) -> dict:
    """The shorter run's settings and fingerprint, from the last accepted step (ValueError if nothing changes)."""
    cfg = finish_early(TRAIN_PRESETS["full"], step)
    return {"from_step": step, "total_steps": cfg.total_steps, "anneal_start": cfg.phases[-1].start_step,
            "config_hash": config_hash(MODELS["nova-1b"], cfg)}


def request_finish_early(state: State) -> State:
    """The button: apply now, or when the running session ends (it was started under the old settings).
    A press that cannot change anything raises ValueError, so the owner gets an email saying why."""
    nova = state.loop("nova")
    if state.nova_finish is not None:
        raise ValueError(f"pretraining is already finishing early: it ends at step "
                         f"{state.nova_finish['total_steps']:,}")
    if nova.stage == "finished":
        raise ValueError("pretraining has already finished")
    if nova.stop_after == FINISH:
        raise ValueError("Finish early was already asked for; it applies when the running session ends")
    if nova.stage == "waiting":
        plan_finish((nova.last or {}).get("end_step", 0))  # refuse now if it could never apply
        return state.with_loop("nova", replace(nova, stop_after=FINISH))
    return apply_finish(state)


def _target(nova: LoopState) -> Pending | None:
    """The session that continues from the last accepted checkpoint."""
    if nova.candidate is not None:  # a session held for review is not accepted: redo it from the one before
        return Pending(nova.folder or "")
    if nova.stage == "paused":
        return nova.resume
    return nova.pending if nova.stage == "ready" else None


def apply_finish(state: State) -> State:
    nova = state.loop("nova")
    target, step = _target(nova), (nova.last or {}).get("end_step")
    if target is None or step is None:
        return state
    plan = plan_finish(step)
    nova = replace(nova, stage="ready", pending=target, resume=None, candidate=None, reason=None, failures=0,
                   unhealthy=0, stop_after=None)
    return replace(state, nova_finish=plan).with_loop("nova", nova)


def finish_notice(before: State, after: State) -> Notice | None:
    """The owner's email about what Finish early just did (None if this change was not Finish early)."""
    plan, nova = after.nova_finish, after.loop("nova")
    if plan is not None and before.nova_finish is None:
        folder = nova.pending.folder if nova.pending else nova.folder
        return Notice("milestone", TITLE,
                      f"Pretraining now cools down from step {plan['from_step']:,}, its last accepted checkpoint: "
                      f"the long-context, learning-rate-to-zero phase starts at step {plan['anneal_start']:,} and "
                      f"the run ends at step **{plan['total_steps']:,}** instead of 65,000. The next session "
                      f"(`{folder}`) starts from that checkpoint." + NO_UNDO)
    if nova.stop_after == FINISH and before.loop("nova").stop_after != FINISH:
        estimate = plan_finish((nova.last or {}).get("end_step", 0))["total_steps"]
        return Notice("milestone", TITLE,
                      f"`{nova.job}` is still running under the old settings, so Finish early applies when it "
                      f"ends and has been checked. The run will then end at about step **{estimate:,}** (a little "
                      "later, since that session adds steps) instead of 65,000. Another email confirms it."
                      + NO_UNDO)
    return None
