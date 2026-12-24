"""Fine-tuning rules: when chat fine-tuning starts, and what to do after a session of nova-chat-a or nova-chat-b."""
from __future__ import annotations

from dataclasses import replace

from autopilot.config import NovaSettings
from autopilot.decision import Decision, Notice
from autopilot.observe import NovaSession
from autopilot.state import LoopState, Pending

START = "nova-chat-a-start"
PARTNER = {"nova-chat-a": "nova-chat-b", "nova-chat-b": "nova-chat-a"}
DONE = ("finished", "overfit")
UNHEALTHY = ("nan", "spike")
CONTINUE, WITHOUT_QWEN = "fine-tuning-continue", "fine-tuning-without-qwen"
WAITING = "waiting for the Qwen data"
WAIT_BUILT = ("Pretraining is finished. Chat fine-tuning starts by itself as soon as you approve the Qwen data: read "
              "the 20 answers in the issue \"Qwen data ready\" and choose **qwen-approve-data**.")
WAIT_WRITING = ("Pretraining is finished, but the Qwen data is not built yet (its progress is on the status page). "
                "Chat fine-tuning starts by itself once the data is built and you approve it.")
WITHOUT_HELP = ("\n\nTo fine-tune now without the Qwen data (the 682k conversations of llm-sft, plus the math set "
                f"if it is ready), choose **{WITHOUT_QWEN}**.")
KAGGLE_TWICE = ("Kaggle stopped the session twice. This is usually Kaggle-side (machine lost, quota, outage); the "
                "last good checkpoint is safe. Wait a few hours, then continue.")


def summary(s: NovaSession) -> dict:
    return {"end_step": s.end_step, "config_hash": s.config_hash, "data_offset": s.data_offset, "best": s.best,
            "last_val": s.last_val}


def _num(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def facts(s: NovaSession) -> str:
    best = s.best or {}
    return (f"- steps {s.start_step:,} → {s.end_step:,} ({s.steps:,} new), stop reason `{s.stop_reason}`, saved "
            f"{s.saved}\n- last validation loss {_num(s.last_val)}; best so far: step {best.get('step', 'n/a')} "
            f"({_num(best.get('val_loss'))})\n- settings fingerprint `{s.config_hash}`, data offset "
            f"{s.data_offset}, {s.hours:.2f} h")


def next_chat(chat: LoopState, nova: LoopState, final: LoopState, approved: bool, custom_mix: bool) -> Decision:
    """Start fine-tuning once pretraining has finished and its data is ready; until then hold and say why, once."""
    if chat.stage not in ("idle", "hold") or nova.stage != "finished":
        return Decision(chat)
    if custom_mix or (approved and final.stage == "finished"):
        what = "with the owner's own mix" if custom_mix else "with the approved Qwen data"
        return Decision(replace(chat, stage="ready", pending=Pending(START), reason=None),
                        note=f"pretraining finished; starting chat fine-tuning {what}")
    if chat.stage == "hold":
        return Decision(chat)
    built = final.stage == "finished"
    notice = Notice("milestone" if built else "warning", "Pretraining finished: fine-tuning waits for the Qwen data",
                    (WAIT_BUILT if built else WAIT_WRITING) + WITHOUT_HELP, "qwen-approve-data" if built else None)
    return Decision(replace(chat, stage="hold", reason=WAITING), (notice,), "fine-tuning waits for the Qwen data")


def decide_chat(loop: LoopState, status: str, session: NovaSession | None, samples: str | None, cfg: NovaSettings,
                username: str) -> Decision:
    """``loop`` waited on ``loop.job``; Kaggle now reports ``status`` (complete, error or cancelled)."""
    if session is not None and not session.saved and session.stop_reason in UNHEALTHY:
        return _unhealthy(loop, session)
    if status != "complete":
        return _kaggle_failed(loop, status)
    if session is None:
        return _pause(loop, "the session left no session.json", Pending(loop.folder or ""),
                      "The job finished but wrote no session summary. Open its log on Kaggle.")
    return _check(loop, session, samples, cfg, username)


def _check(loop: LoopState, s: NovaSession, samples: str | None, cfg: NovaSettings, username: str) -> Decision:
    last, retry = loop.last or {}, Pending(loop.folder or "")
    if last.get("config_hash") not in (None, s.config_hash):
        return _pause(loop, f"settings fingerprint {s.config_hash} is not the run's {last['config_hash']}", retry,
                      "The session trained with other settings or other data, so it is not part of this fine-tuning "
                      "run. Find the change (code, job settings or a rebuilt dataset), undo it, deploy, then "
                      "continue.\n\n" + facts(s))
    if last.get("end_step") is not None and s.start_step != last["end_step"]:
        return _pause(loop, f"it started at step {s.start_step:,}, not {last['end_step']:,}", retry,
                      "The session did not continue the last good checkpoint; check which job outputs are "
                      "attached.\n\n" + facts(s))
    accepted = replace(loop, failures=0, unhealthy=0, probe=False, reason=None, candidate=None, last=summary(s),
                       before_last=last or None)
    if s.stop_reason in DONE:
        return Decision(replace(accepted, stage="finished", pending=None),
                        (_milestone(loop.job or "", s, samples, username),),
                        f"fine-tuning ended ({s.stop_reason}) at step {s.end_step:,}")
    partner = Pending(PARTNER[loop.job or ""])
    if s.stop_reason != "time_budget":
        return _pause(loop, f"unexpected stop reason {s.stop_reason}", partner, facts(s), s)
    minimum = cfg.min_steps_probe if loop.variant in ("probe", "fill") else cfg.min_steps_pause
    if s.steps < minimum:
        return _pause(loop, f"only {s.steps} new steps", partner,
                      "The session barely trained; look at its log for a slow or stuck machine.\n\n" + facts(s), s)
    return Decision(replace(accepted, stage="ready", pending=partner),
                    note=f"{loop.job}: steps {s.start_step:,} → {s.end_step:,}, checks passed")


def _milestone(job: str, s: NovaSession, samples: str | None, username: str) -> Notice:
    best = s.best or {}
    step = f"{best['step']:,}" if best.get("step") is not None else "n/a"
    curve = " · ".join(f"{at:,}: {loss:.3f}" for at, loss in s.val_curve) or "(none recorded)"
    ending = ("validation loss rose at 3 evaluations in a row, so it stopped before memorizing"
              if s.stop_reason == "overfit" else "it trained to the end of its 2 epochs")
    download = (f"```powershell\n.venv\\Scripts\\kaggle kernels output {username}/{job} -p out\\results\\nova-chat "
                f"--force --file-pattern \"nova-chat-best/\"\n.venv\\Scripts\\python -m nova.cli chat --params "
                "out\\results\\nova-chat\\nova-chat-best --tokenizer <tokenizer.json>\n```")
    body = (f"Nova's chat fine-tuning is complete: {ending}.\n\n- **Best model:** step {step}, validation loss "
            f"{_num(best.get('val_loss'))}, saved as `nova-chat-best` in the output of `{job}`\n"
            f"- **Validation loss by step:** {curve}\n\n**Chat with it on the laptop** (about 2 GB to "
            f"download, slow on the CPU):\n\n{download}\n\n## Sample chats (latest evaluation)\n\n"
            f"{samples or '(samples.md was not found in the output)'}")
    return Notice("milestone", "Nova chat model ready", body)


def _pause(loop: LoopState, reason: str, resume: Pending, body: str, session: NovaSession | None = None) -> Decision:
    paused = replace(loop, stage="paused", reason=reason, resume=resume, pending=None,
                     candidate=None if session is None else summary(session))
    return Decision(paused, (Notice("alert", f"Fine-tuning paused: {reason}", body, CONTINUE),), f"paused: {reason}")


def _kaggle_failed(loop: LoopState, status: str) -> Decision:
    failures, retry = loop.failures + 1, Pending(loop.folder or "", loop.variant)
    if failures == 1:
        return Decision(replace(loop, stage="ready", pending=retry, failures=failures),
                        note=f"{loop.job} ended with {status}; pushing it again once")
    return _pause(replace(loop, failures=failures), f"{loop.job} ended with {status} twice in a row", retry,
                  KAGGLE_TWICE)


def _unhealthy(loop: LoopState, s: NovaSession) -> Decision:
    count, offset = loop.unhealthy + 1, s.data_offset + 1
    retry = Pending(loop.folder or "", "normal", offset)
    if count == 1:
        notice = Notice("warning", f"Fine-tuning: {s.stop_reason} at step {s.end_step:,}; retrying with new data",
                        "The session stopped without saving, so the last good checkpoint is untouched. Autopilot "
                        f"starts it again with data stream {offset}.\n\n" + facts(s))
        return Decision(replace(loop, stage="ready", pending=retry, unhealthy=count, failures=0), (notice,),
                        f"{loop.job}: {s.stop_reason} at step {s.end_step:,}; retrying with data offset {offset}")
    return _pause(replace(loop, unhealthy=count), f"{s.stop_reason} again at step {s.end_step:,}", retry,
                  "Fine-tuning became unstable twice. **fine-tuning-continue** tries once more on another data "
                  "stream; if it fails again, ask for help (a lower learning rate needs a code change).\n\n" + facts(s))
