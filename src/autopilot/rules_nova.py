"""Pretraining rules: what to do after a session of nova-train-a or nova-train-b ends."""
from __future__ import annotations

from dataclasses import replace

from autopilot.config import NovaSettings
from autopilot.decision import Decision, Notice
from autopilot.observe import NovaSession
from autopilot.state import LoopState, Pending

PARTNER = {"nova-train-a": "nova-train-b", "nova-train-b": "nova-train-a"}
UNHEALTHY = ("nan", "spike")
CONTINUE, NEW_DATA, ROLL_BACK = "pretraining-continue", "pretraining-retry-new-data", "pretraining-roll-back-one"
LOSS_HELP = ("A rising loss usually means the last session learned something harmful. Options: **Roll back one** "
             "(train this session again from the checkpoint before it), **Retry with new data**, or **Continue** if "
             "the numbers look like noise.\n\n")


def summary(s: NovaSession, val_rises: int = 0) -> dict:
    return {"end_step": s.end_step, "mean_loss": s.mean_loss, "last_val": s.last_val, "data_offset": s.data_offset,
            "phase": s.phases[-1] if s.phases else None, "val_rises": val_rises}


def facts(s: NovaSession) -> str:
    def num(x: float | None) -> str:
        return "n/a" if x is None else f"{x:.3f}"

    return (f"- steps {s.start_step:,} → {s.end_step:,} ({s.steps:,} new), stop reason `{s.stop_reason}`, "
            f"saved {s.saved}\n- mean training loss {num(s.mean_loss)}, last validation loss {num(s.last_val)}\n"
            f"- settings fingerprint `{s.config_hash}`, data offset {s.data_offset}, {s.hours:.2f} h")


def decide_nova(loop: LoopState, status: str, session: NovaSession | None, cfg: NovaSettings) -> Decision:
    """``loop`` waited on ``loop.job``; Kaggle now reports ``status`` (complete, error or cancelled)."""
    if session is not None and not session.saved and session.stop_reason in UNHEALTHY:
        return _unhealthy(loop, session)
    if status != "complete":
        return _kaggle_failed(loop, status)
    if session is None:
        return _pause(loop, "the session left no session.json", Pending(loop.folder or ""), CONTINUE,
                      "The job finished but wrote no session summary. Open its log on Kaggle.")
    return _check(loop, session, cfg)


def _check(loop: LoopState, s: NovaSession, cfg: NovaSettings) -> Decision:
    last, retry = loop.last or {}, Pending(loop.folder or "")
    if s.config_hash != cfg.config_hash:
        return _pause(loop, f"settings fingerprint {s.config_hash} is not {cfg.config_hash}", retry, CONTINUE,
                      "The session trained with different settings, so it is not part of this run. Find the change "
                      "(usually code or job settings), undo it, deploy, then continue.\n\n" + facts(s))
    if last.get("end_step") is not None and s.start_step != last["end_step"]:
        return _pause(loop, f"it started at step {s.start_step:,}, not {last['end_step']:,}", retry, CONTINUE,
                      "The session did not continue the last good checkpoint; check which job outputs are "
                      "attached.\n\n" + facts(s))
    if s.stop_reason == "finished":
        done = replace(loop, stage="finished", failures=0, unhealthy=0, probe=False, reason=None,
                       before_last=last or None, last=summary(s))
        return Decision(done, (Notice("milestone", f"Pretraining finished at step {s.end_step:,}",
                                      "Nova's pretraining is complete. Chat fine-tuning comes next.\n\n" + facts(s)),),
                        f"pretraining finished at step {s.end_step:,}")
    partner = Pending(PARTNER[loop.job or ""])
    if s.stop_reason != "time_budget":
        return _pause(loop, f"unexpected stop reason {s.stop_reason}", partner, CONTINUE, facts(s), s)
    short = loop.variant in ("probe", "fill")  # short on purpose: fewer steps are expected, not a warning
    minimum = cfg.min_steps_probe if short else cfg.min_steps_pause
    if s.steps < minimum:
        return _pause(loop, f"only {s.steps} new steps", partner, CONTINUE,
                      "The session barely trained; look at its log for a slow or stuck machine.\n\n" + facts(s), s)
    same_phase = last.get("phase") is None or s.phases == (last["phase"],)
    if (same_phase and last.get("mean_loss") is not None and s.mean_loss is not None
            and s.mean_loss > last["mean_loss"] + cfg.loss_rise):
        return _pause(loop, f"training loss rose from {last['mean_loss']:.3f} to {s.mean_loss:.3f}", partner,
                      ROLL_BACK, LOSS_HELP + facts(s), s)
    val_rises = 0
    if last.get("last_val") is not None and s.last_val is not None:
        if s.last_val > last["last_val"] + cfg.val_rise:
            return _pause(loop, f"validation loss rose from {last['last_val']:.3f} to {s.last_val:.3f}", partner,
                          ROLL_BACK, LOSS_HELP + facts(s), s)
        val_rises = last.get("val_rises", 0) + 1 if s.last_val > last["last_val"] else 0
        if val_rises >= 2:
            return _pause(loop, "validation loss rose two sessions in a row", partner, ROLL_BACK,
                          LOSS_HELP + facts(s), s, val_rises)
    notices: tuple[Notice, ...] = ()
    if not short and s.steps < cfg.min_steps_warn:
        notices = (Notice("warning", f"Pretraining session trained only {s.steps:,} steps",
                          "It saved normally and the run continues; a slow machine or slow data loading is the usual "
                          "cause. If this repeats, the run will take longer than planned.\n\n" + facts(s)),)
    nxt = replace(loop, stage="ready", pending=partner, failures=0, unhealthy=0, probe=False, reason=None,
                  before_last=last or None, last=summary(s, val_rises), candidate=None)
    return Decision(nxt, notices, f"{loop.job}: steps {s.start_step:,} → {s.end_step:,}, checks passed")


def _pause(loop: LoopState, reason: str, resume: Pending, button: str, body: str,
           session: NovaSession | None = None, val_rises: int = 0) -> Decision:
    paused = replace(loop, stage="paused", reason=reason, resume=resume, pending=None,
                     candidate=None if session is None else summary(session, val_rises))
    return Decision(paused, (Notice("alert", f"Pretraining paused: {reason}", body, button),), f"paused: {reason}")


def _kaggle_failed(loop: LoopState, status: str) -> Decision:
    failures, retry = loop.failures + 1, Pending(loop.folder or "", loop.variant)
    if failures == 1:
        return Decision(replace(loop, stage="ready", pending=retry, failures=failures),
                        note=f"{loop.job} ended with {status}; pushing it again once")
    return _pause(replace(loop, failures=failures), f"{loop.job} ended with {status} twice in a row", retry, CONTINUE,
                  "Kaggle stopped the session twice. This is usually Kaggle-side (machine lost, quota, outage); the "
                  "last good checkpoint is safe. Wait a few hours, then continue.")


def _unhealthy(loop: LoopState, s: NovaSession) -> Decision:
    count, offset = loop.unhealthy + 1, s.data_offset + 1
    retry = Pending(loop.folder or "", "normal", offset)
    if count == 1:
        notice = Notice("warning", f"Pretraining: {s.stop_reason} at step {s.end_step:,}; retrying with new data",
                        "The session stopped without saving, so the last good checkpoint is untouched. Autopilot "
                        f"restarts from it with data stream {offset}.\n\n" + facts(s))
        return Decision(replace(loop, stage="ready", pending=retry, unhealthy=count, failures=0), (notice,),
                        f"{loop.job}: {s.stop_reason} at step {s.end_step:,}; retrying with data offset {offset}")
    return _pause(replace(loop, unhealthy=count), f"{s.stop_reason} again at step {s.end_step:,}", retry, NEW_DATA,
                  "Training became unstable twice. Try **Retry with new data** once more, or ask for help (a lower "
                  "learning rate needs a code change and a new run).\n\n" + facts(s))
